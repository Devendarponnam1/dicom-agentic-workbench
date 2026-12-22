import json

import pytest
from fastapi.testclient import TestClient

from app import ai_summary, database
from app.main import app

DEMO_EMAIL = "demo@arcwell.local"
DEMO_PASSWORD = "Demo-Study-2026!"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("APP_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DEMO_ACCOUNT_EMAIL", DEMO_EMAIL)
    monkeypatch.setenv("DEMO_ACCOUNT_PASSWORD", DEMO_PASSWORD)
    monkeypatch.setenv("APP_SECRET_KEY", "a-test-only-secret-key-with-at-least-32-characters")
    monkeypatch.setenv("AI_SUMMARY_ENABLED", "false")
    monkeypatch.delenv("AI_SUMMARY_API_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    database.configure_database(f"sqlite:///{(tmp_path / 'workbench.sqlite3').as_posix()}")
    with TestClient(app) as test_client:
        login = test_client.post("/api/auth/login", json={"email": DEMO_EMAIL, "password": DEMO_PASSWORD})
        assert login.status_code == 200
        yield test_client


def test_health_is_public_and_identifies_nonclinical_demo(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "mode": "synthetic-demo",
        "dicom_parser": "pydicom",
        "clinical_use": False,
    }


def test_signup_hashes_password_and_sets_http_only_session(client):
    response = client.post(
        "/api/auth/signup",
        json={"full_name": "Avery Example", "email": "Avery@example.test", "password": "Synthetic-Pass-42"},
    )
    assert response.status_code == 201
    assert response.json()["email"] == "avery@example.test"
    assert response.headers["set-cookie"].lower().find("httponly") >= 0
    assert response.json().get("password") is None
    current = client.get("/api/auth/me")
    assert current.json()["full_name"] == "Avery Example"

    with database.SessionLocal() as db:
        user = db.query(database.User).filter_by(email="avery@example.test").one()
        assert user.password_hash != "Synthetic-Pass-42"
        assert user.password_hash.startswith("$argon2")


def test_signup_rejects_duplicate_email_and_short_password(client):
    duplicate = client.post(
        "/api/auth/signup",
        json={"full_name": "Another Example", "email": DEMO_EMAIL, "password": "Synthetic-Pass-42"},
    )
    short = client.post(
        "/api/auth/signup",
        json={"full_name": "Another Example", "email": "short@example.test", "password": "short"},
    )
    assert duplicate.status_code == 409
    assert short.status_code == 422


def test_login_rejects_wrong_credentials_and_protected_apis_require_auth(client):
    wrong = client.post("/api/auth/login", json={"email": DEMO_EMAIL, "password": "not-the-password"})
    assert wrong.status_code == 401
    client.post("/api/auth/logout")
    assert client.get("/api/studies").status_code == 401
    assert client.get("/api/ml/evaluations").status_code == 401
    login = client.post("/api/auth/login", json={"email": DEMO_EMAIL, "password": DEMO_PASSWORD})
    assert login.status_code == 200


def test_synthetic_study_metadata_is_pydicom_backed_and_user_scoped(client):
    studies = client.get("/api/studies")
    assert studies.status_code == 200
    assert len(studies.json()) == 3
    assert studies.json()[0]["patient_id"] == "SYN-PHANTOM-0001"
    assert studies.json()[0]["workflow_status"] == "Needs review"

    detail = client.get("/api/studies/phantom-01")
    assert detail.status_code == 200
    assert detail.json()["slice_count"] == 12
    assert detail.json()["rows"] == 128
    assert detail.json()["bits_allocated"] == 16


def test_slice_endpoint_renders_png_and_bounds_navigation(client):
    response = client.get("/api/studies/phantom-01/slices/3.png?window=32000&level=30000")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.content.startswith(b"\x89PNG\r\n\x1a\n")
    assert client.get("/api/studies/phantom-01/slices/12.png").status_code == 404


def test_review_state_is_persisted_per_account(client):
    response = client.post("/api/studies/phantom-03/review", json={"reviewed": True})
    assert response.status_code == 200
    assert response.json()["workflow_status"] == "Reviewed"
    studies = {study["study_id"]: study for study in client.get("/api/studies").json()}
    assert studies["phantom-03"]["workflow_status"] == "Reviewed"


def test_agent_run_persists_provenance_and_is_non_diagnostic(client):
    response = client.post("/api/studies/phantom-02/workflow")
    assert response.status_code == 200
    workflow = response.json()
    assert workflow["human_review_required"] is True
    assert workflow["diagnostic_output"] is False
    assert [event["step_id"] for event in workflow["events"]] == [
        "intake",
        "privacy",
        "quality",
        "priority",
        "summary",
    ]
    assert all(event["provenance"] for event in workflow["events"])
    assert workflow["events"][2]["provenance"].startswith("quality-rf-v1")
    assert workflow["events"][3]["provenance"].startswith("priority-rf-v1")
    history = client.get("/api/studies/phantom-02/activity")
    assert history.status_code == 200
    assert history.json()[0]["run_id"] == workflow["run_id"]
    assert len(history.json()[0]["events"]) == 5


def test_websocket_streams_live_agent_steps(client):
    with client.websocket_connect("/api/ws/agents") as websocket:
        response = client.post("/api/studies/phantom-01/workflow")
        assert response.status_code == 200
        messages = [websocket.receive_json() for _ in range(7)]

    assert messages[0]["type"] == "run_started"
    step_messages = [message for message in messages if message["type"] == "agent_step"]
    assert [message["event"]["step_id"] for message in step_messages] == [
        "intake",
        "privacy",
        "quality",
        "priority",
        "summary",
    ]
    assert messages[-1]["type"] == "run_completed"


def test_openai_compatible_summary_sends_allowlisted_strict_schema(client, monkeypatch):
    monkeypatch.setenv("AI_SUMMARY_ENABLED", "true")
    monkeypatch.setenv("AI_SUMMARY_API_KEY", "synthetic-test-secret")
    monkeypatch.setenv("AI_SUMMARY_MODEL", "test-model")
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return json.dumps(
                {"choices": [{"message": {"content": '{"summary":"Synthetic image metadata and workflow checks are ready for a human reviewer."}'}}]}
            ).encode()

    def fake_urlopen(request, timeout):
        captured["request"] = request
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr(ai_summary, "urlopen", fake_urlopen)
    response = client.post("/api/studies/phantom-01/workflow")

    assert response.status_code == 200
    result = response.json()
    assert result["summary_mode"] == "provider"
    assert result["summary_model"] == "test-model"
    assert result["diagnostic_output"] is False
    assert result["human_review_required"] is True
    assert result["events"][-1]["summary"] == "Synthetic image metadata and workflow checks are ready for a human reviewer."
    assert "strict structured output" in result["events"][-1]["provenance"]

    request = captured["request"]
    body = json.loads(request.data)
    context = json.loads(body["messages"][1]["content"])
    assert request.full_url == "https://api.openai.com/v1/chat/completions"
    assert request.get_header("Authorization") == "Bearer synthetic-test-secret"
    assert captured["timeout"] == 12
    assert body["response_format"]["json_schema"]["strict"] is True
    assert body["response_format"]["json_schema"]["schema"]["additionalProperties"] is False
    assert set(context) == {
        "modality",
        "image_dimensions",
        "slice_count",
        "pixel_format",
        "synthetic_quality_checks",
        "synthetic_worklist_suggestion",
    }
    assert "SYN-PHANTOM-0001" not in request.data.decode()
    assert "SYNTHETIC^PHANTOM" not in request.data.decode()
    assert "StudyInstanceUID" not in request.data.decode()
    assert "untrusted data" in body["messages"][0]["content"].lower()


def test_provider_failure_is_visible_and_uses_safe_fallback(client, monkeypatch):
    monkeypatch.setenv("AI_SUMMARY_ENABLED", "true")
    monkeypatch.setenv("AI_SUMMARY_API_KEY", "synthetic-test-secret")

    def unavailable(*_args, **_kwargs):
        raise OSError("test failure")

    monkeypatch.setattr(ai_summary, "urlopen", unavailable)
    response = client.post("/api/studies/phantom-01/workflow")

    assert response.status_code == 200
    result = response.json()
    assert result["summary_mode"] == "provider-error"
    assert result["summary_error"] == "The configured AI provider could not be reached before the timeout."
    assert result["events"][-1]["status"] == "flag"
    assert "deterministic fallback shown" in result["events"][-1]["summary"]
    assert "test failure" not in result["summary_error"]


def test_provider_summary_rejects_clinical_content(client, monkeypatch):
    monkeypatch.setenv("AI_SUMMARY_ENABLED", "true")
    monkeypatch.setenv("AI_SUMMARY_API_KEY", "synthetic-test-secret")

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return json.dumps(
                {"choices": [{"message": {"content": '{"summary":"Diagnosis: disease found; treatment is needed now."}'}}]}
            ).encode()

    monkeypatch.setattr(ai_summary, "urlopen", lambda *_args, **_kwargs: FakeResponse())
    response = client.post("/api/studies/phantom-01/workflow")
    result = response.json()

    assert response.status_code == 200
    assert result["summary_mode"] == "provider-error"
    assert "outside the non-clinical summary scope" in result["summary_error"]
    assert result["events"][-1]["status"] == "flag"


def test_invalid_provider_safety_and_timeout_configs_are_visible(client, monkeypatch):
    monkeypatch.setenv("AI_SUMMARY_ENABLED", "true")
    monkeypatch.setenv("AI_SUMMARY_API_KEY", "synthetic-test-secret")
    monkeypatch.setenv("AI_SUMMARY_SAFETY_MODE", "off")
    unsafe = client.get("/api/ai/status")
    assert unsafe.json()["mode"] == "provider-error"
    assert unsafe.json()["error"] == "AI summary is disabled because strict safety mode is required."
    assert "api_key" not in unsafe.text

    monkeypatch.setenv("AI_SUMMARY_SAFETY_MODE", "strict")
    monkeypatch.setenv("AI_SUMMARY_TIMEOUT_SECONDS", "not-a-number")
    invalid_timeout = client.get("/api/ai/status")
    assert invalid_timeout.json()["mode"] == "provider-error"
    assert invalid_timeout.json()["error"] == "AI summary timeout must be a number between 1 and 60 seconds."


def test_remote_provider_requires_tls(client, monkeypatch):
    monkeypatch.setenv("AI_SUMMARY_ENABLED", "true")
    monkeypatch.setenv("AI_SUMMARY_API_KEY", "synthetic-test-secret")
    monkeypatch.setenv("AI_SUMMARY_BASE_URL", "http://ai.example.test/v1")
    status = client.get("/api/ai/status")
    assert status.json()["mode"] == "provider-error"
    assert "HTTPS is required" in status.json()["error"]


def test_summary_context_rejects_fields_outside_the_synthetic_allowlist():
    with pytest.raises(ValueError):
        ai_summary.SummaryContext(
            modality="OT",
            image_dimensions="128 × 128",
            slice_count=12,
            pixel_format="16-bit monochrome",
            synthetic_quality_checks="payload present",
            synthetic_worklist_suggestion="routine synthetic review",
            patient_name="must never be included",
        )


def test_random_forest_evaluations_and_artifacts_are_persisted(client, tmp_path):
    response = client.get("/api/ml/evaluations")
    assert response.status_code == 200
    data = response.json()
    assert data["cohort_label"] == "SYNTHETIC GENERATED COHORTS"
    assert len(data["evaluations"]) == 2
    for model in data["evaluations"]:
        assert model["algorithm"].startswith("Random forest")
        assert model["sample_count"] == model["train_count"] + model["test_count"]
        assert model["artifact_available"] is True
        assert model["confusion_matrix"][0][0] + model["confusion_matrix"][1][1] > 0
        assert 0 <= model["metrics"]["accuracy"] <= 1
        assert model["feature_importance"]
        assert "Synthetic labels" in model["caveat"]
    assert (tmp_path / "models" / "quality-rf-v1.json").exists()
    assert (tmp_path / "models" / "priority-rf-v1.json").exists()


def test_random_forest_predict_endpoint_uses_persisted_model(client):
    quality = client.post("/api/ml/predict/quality-rf-v1", json={"features": [42, 0.008, 128, 0]})
    assert quality.status_code == 200
    assert quality.json()["version"] == "quality-rf-v1"
    assert quality.json()["synthetic_demo_only"] is True
    assert quality.json()["clinical_use"] is False
    assert client.post("/api/ml/predict/quality-rf-v1", json={"features": [42, 0.008]}).status_code == 422
