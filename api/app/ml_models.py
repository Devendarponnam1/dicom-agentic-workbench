from __future__ import annotations

import json
import math
import random
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import ModelEvaluation, get_data_dir

TREE_COUNT = 17
MODEL_SPECS = {
    "quality-rf-v1": {
        "task": "Image-quality workflow screening",
        "algorithm": f"Random forest · {TREE_COUNT} CART trees · Gini impurity",
        "dataset_label": "Generated synthetic calibration-phantom QC cohort v1",
        "features": ["signal_to_noise", "clipped_pixel_fraction", "resolution_px", "missing_metadata_fields"],
        "classes": ["review", "pass"],
        "seed": 2026,
        "generator": "quality",
    },
    "priority-rf-v1": {
        "task": "Synthetic worklist prioritization",
        "algorithm": f"Random forest · {TREE_COUNT} CART trees · Gini impurity",
        "dataset_label": "Generated synthetic worklist cohort v1",
        "features": ["queue_age_minutes", "missing_metadata_fields", "quality_rule_flags"],
        "classes": ["routine", "expedited"],
        "seed": 2027,
        "generator": "priority",
    },
}


def _quality_data(seed: int, count: int = 1200) -> tuple[list[list[float]], list[int]]:
    rng = random.Random(seed)
    features: list[list[float]] = []
    labels: list[int] = []
    for _ in range(count):
        signal_to_noise = min(70, max(4, rng.gauss(30, 12)))
        clipped_fraction = rng.betavariate(1.7, 22) * 0.18
        resolution = float(rng.choice([64, 96, 128, 192, 256, 384, 512]))
        missing_fields = float(min(4, _poisson(rng, 0.55)))
        quality_pass = int(
            signal_to_noise >= 19
            and clipped_fraction < 0.045
            and resolution >= 128
            and missing_fields == 0
        )
        if rng.random() < 0.06:
            quality_pass = 1 - quality_pass
        features.append([signal_to_noise, clipped_fraction, resolution, missing_fields])
        labels.append(quality_pass)
    return features, labels


def _priority_data(seed: int, count: int = 1200) -> tuple[list[list[float]], list[int]]:
    rng = random.Random(seed)
    features: list[list[float]] = []
    labels: list[int] = []
    for _ in range(count):
        age_minutes = float(rng.randint(1, 240))
        missing_fields = float(min(4, _poisson(rng, 0.6)))
        quality_flags = float(min(5, _poisson(rng, 0.8)))
        expedited = int(
            age_minutes >= 75
            or (missing_fields >= 2 and age_minutes >= 25)
            or quality_flags >= 4
        )
        if rng.random() < 0.04:
            expedited = 1 - expedited
        features.append([age_minutes, missing_fields, quality_flags])
        labels.append(expedited)
    return features, labels


def _poisson(rng: random.Random, mean: float) -> int:
    limit = math.exp(-mean)
    product = 1.0
    count = 0
    while product > limit:
        count += 1
        product *= rng.random()
    return count - 1


def _training_data(spec: dict) -> tuple[list[list[float]], list[int]]:
    if spec["generator"] == "quality":
        return _quality_data(spec["seed"])
    return _priority_data(spec["seed"])


def _gini(counts: list[int]) -> float:
    total = sum(counts)
    if total == 0:
        return 0.0
    return 1.0 - sum((count / total) ** 2 for count in counts)


def _fit_tree(
    rows: list[list[float]],
    labels: list[int],
    feature_count: int,
    max_depth: int,
    min_leaf: int,
    rng: random.Random,
    importance: list[float],
    depth: int = 0,
) -> dict:
    counts = [labels.count(0), labels.count(1)]
    leaf = {"counts": counts}
    if depth >= max_depth or min(counts) == 0 or len(rows) < min_leaf * 2:
        return leaf

    parent_gini = _gini(counts)
    feature_indexes = rng.sample(range(feature_count), max(1, math.isqrt(feature_count)))
    best_gain = 0.0
    best_split: tuple[int, float, list[int], list[int]] | None = None
    for feature_index in feature_indexes:
        ordered = sorted(
            ((row[feature_index], index, labels[index]) for index, row in enumerate(rows)),
            key=lambda item: item[0],
        )
        left_counts = [0, 0]
        right_counts = counts.copy()
        for split_index in range(1, len(ordered)):
            previous_value, _, previous_label = ordered[split_index - 1]
            left_counts[previous_label] += 1
            right_counts[previous_label] -= 1
            if split_index < min_leaf or len(ordered) - split_index < min_leaf:
                continue
            current_value = ordered[split_index][0]
            if current_value == previous_value:
                continue
            weighted_gini = (
                split_index * _gini(left_counts)
                + (len(ordered) - split_index) * _gini(right_counts)
            ) / len(ordered)
            gain = parent_gini - weighted_gini
            if gain > best_gain:
                threshold = (previous_value + current_value) / 2
                left_indexes = [item[1] for item in ordered[:split_index]]
                right_indexes = [item[1] for item in ordered[split_index:]]
                best_gain = gain
                best_split = (feature_index, threshold, left_indexes, right_indexes)
    if best_split is None:
        return leaf

    feature_index, threshold, left_indexes, right_indexes = best_split
    importance[feature_index] += best_gain * len(rows)
    return {
        "feature": feature_index,
        "threshold": threshold,
        "left": _fit_tree(
            [rows[index] for index in left_indexes],
            [labels[index] for index in left_indexes],
            feature_count,
            max_depth,
            min_leaf,
            rng,
            importance,
            depth + 1,
        ),
        "right": _fit_tree(
            [rows[index] for index in right_indexes],
            [labels[index] for index in right_indexes],
            feature_count,
            max_depth,
            min_leaf,
            rng,
            importance,
            depth + 1,
        ),
    }


def _predict_tree(tree: dict, row: list[float]) -> list[int]:
    node = tree
    while "feature" in node:
        node = node["left"] if row[node["feature"]] <= node["threshold"] else node["right"]
    return node["counts"]


def _predict_forest(trees: list[dict], row: list[float]) -> tuple[int, list[float]]:
    votes = [0.0, 0.0]
    for tree in trees:
        counts = _predict_tree(tree, row)
        total = max(1, sum(counts))
        votes[0] += counts[0] / total
        votes[1] += counts[1] / total
    probabilities = [vote / len(trees) for vote in votes]
    return int(probabilities[1] >= probabilities[0]), probabilities


def _stratified_split(labels: list[int], seed: int) -> tuple[list[int], list[int]]:
    rng = random.Random(seed)
    training: list[int] = []
    testing: list[int] = []
    for class_label in (0, 1):
        indexes = [index for index, label in enumerate(labels) if label == class_label]
        rng.shuffle(indexes)
        test_size = max(1, round(len(indexes) * 0.25))
        testing.extend(indexes[:test_size])
        training.extend(indexes[test_size:])
    rng.shuffle(training)
    rng.shuffle(testing)
    return training, testing


def _metrics(expected: list[int], predicted: list[int]) -> tuple[dict, list[list[int]]]:
    confusion = [[0, 0], [0, 0]]
    for actual, guess in zip(expected, predicted):
        confusion[actual][guess] += 1
    accuracy = sum(confusion[index][index] for index in range(2)) / max(1, len(expected))
    precisions = []
    recalls = []
    f1s = []
    for label in range(2):
        true_positive = confusion[label][label]
        false_positive = confusion[1 - label][label]
        false_negative = confusion[label][1 - label]
        precision = true_positive / max(1, true_positive + false_positive)
        recall = true_positive / max(1, true_positive + false_negative)
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(2 * precision * recall / max(1e-12, precision + recall))
    return (
        {
            "accuracy": round(accuracy, 4),
            "precision_macro": round(sum(precisions) / 2, 4),
            "recall_macro": round(sum(recalls) / 2, 4),
            "f1_macro": round(sum(f1s) / 2, 4),
            "split": "75% train / 25% held-out test; fixed seed",
        },
        confusion,
    )


def train_and_persist(session: Session, model_dir: Path | None = None) -> list[ModelEvaluation]:
    directory = model_dir or get_data_dir() / "models"
    directory.mkdir(parents=True, exist_ok=True)
    records: list[ModelEvaluation] = []
    for version, spec in MODEL_SPECS.items():
        artifact = directory / f"{version}.json"
        existing = session.get(ModelEvaluation, version)
        if existing and artifact.exists():
            records.append(existing)
            continue
        features, labels = _training_data(spec)
        training, testing = _stratified_split(labels, spec["seed"])
        importance_by_feature = [0.0] * len(spec["features"])
        trees = []
        for tree_index in range(TREE_COUNT):
            tree_rng = random.Random(spec["seed"] + tree_index * 7919)
            bootstrap = [tree_rng.randrange(len(training)) for _ in training]
            rows = [features[training[index]] for index in bootstrap]
            targets = [labels[training[index]] for index in bootstrap]
            trees.append(
                _fit_tree(
                    rows,
                    targets,
                    len(spec["features"]),
                    max_depth=7,
                    min_leaf=12,
                    rng=tree_rng,
                    importance=importance_by_feature,
                )
            )
        expected = [labels[index] for index in testing]
        predicted = [_predict_forest(trees, features[index])[0] for index in testing]
        metrics, confusion = _metrics(expected, predicted)
        importance_total = max(1e-12, sum(importance_by_feature))
        importance = [
            {"feature": feature, "importance": round(value / importance_total, 4)}
            for feature, value in sorted(
                zip(spec["features"], importance_by_feature),
                key=lambda pair: pair[1],
                reverse=True,
            )
        ]
        artifact.write_text(
            json.dumps(
                {
                    "version": version,
                    "algorithm": spec["algorithm"],
                    "features": spec["features"],
                    "classes": spec["classes"],
                    "trees": trees,
                },
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )
        record = ModelEvaluation(
            version=version,
            task=spec["task"],
            algorithm=spec["algorithm"],
            dataset_label=spec["dataset_label"],
            sample_count=len(labels),
            train_count=len(training),
            test_count=len(testing),
            metrics={**metrics, "class_labels": spec["classes"]},
            feature_importance=importance,
            confusion_matrix=confusion,
            artifact_available=artifact.exists(),
        )
        session.merge(record)
        records.append(record)
    session.commit()
    return records


def evaluations(session: Session) -> list[ModelEvaluation]:
    return session.scalars(select(ModelEvaluation).order_by(ModelEvaluation.version)).all()


def predict(version: str, features: list[float], model_dir: Path | None = None) -> dict:
    if version not in MODEL_SPECS:
        raise ValueError("Unknown synthetic demo model.")
    spec = MODEL_SPECS[version]
    if len(features) != len(spec["features"]):
        raise ValueError("Feature vector does not match model input schema.")
    if any(not math.isfinite(value) for value in features):
        raise ValueError("Model inputs must be finite numbers.")
    artifact = (model_dir or get_data_dir() / "models") / f"{version}.json"
    bundle = json.loads(artifact.read_text(encoding="utf-8"))
    predicted, probabilities = _predict_forest(bundle["trees"], features)
    return {
        "version": version,
        "task": spec["task"],
        "class": spec["classes"][predicted],
        "probabilities": {
            label: round(probability, 4)
            for label, probability in zip(spec["classes"], probabilities)
        },
        "synthetic_demo_only": True,
        "clinical_use": False,
    }
