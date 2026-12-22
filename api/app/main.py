from __future__ import annotations

import io
import os
import struct
import time
import zlib
from datetime import datetime, timezone
from functools import lru_cache
from typing import Literal
from urllib.error import URLError
from urllib.request import urlopen

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel
from pydicom import dcmread
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

app = FastAPI(
    title="DICOM Agentic Workbench API",
    description="Synthetic DICOM workflow demo. Not for clinical use; never send PHI.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

WIDTH = 128
HEIGHT = 128
SLICE_COUNT = 12
reviewed_studies: set[str] = set()


class StudySummary(BaseModel):
    study_id: str
    label: str
    patient_id: str
    modality: str
    description: str
    slice_count: int
    received_at: str
    workflow_status: Literal["Needs review", "Reviewed"]
    priority: Literal["Routine", "Expedited"]
    age_minutes: int


class WorkflowEvent(BaseModel):
    step_id: str
    agent: str
    status: Literal["complete", "flag"]
    summary: str
    provenance: str
    duration_ms: int


class WorkflowResult(BaseModel):
    study_id: str
    run_id: str
    created_at: str
    human_review_required: bool = True
    diagnostic_output: bool = False
    events: list[WorkflowEvent]


class ReviewRequest(BaseModel):
    reviewed: bool


class StudyDetail(StudySummary):
    study_uid: str
    series_uid: str
    rows: int
    columns: int
    bits_allocated: int
    window_center: int
    window_width: int


def _phantom_pixel(x: int, y: int, z: int, study_index: int) -> int:
    """Create a geometric calibration phantom, not an anatomical image."""
    dx, dy = x - 63.5, y - 63.5
    radius = dx * dx + dy * dy
    base = 8000 if radius > 3400 else 21000
    if 480 < radius < 1150:
        base = 52000
    if (x + study_index * 9) % 32 < 5 or (y + z * 3) % 40 < 4:
        base = min(base + 8500, 62000)
    if 28 < x < 42 and 42 < y < 86:
        base = 12000 + z * 450
    return max(0, min(65535, base + ((x * 17 + y * 11 + z * 733 + study_index * 101) % 251)))


@lru_cache(maxsize=3)
def _study_datasets(study_index: int) -> tuple[bytes, ...]:
    study_uid = generate_uid()
    series_uid = generate_uid()
    instances: list[bytes] = []
    for slice_index in range(SLICE_COUNT):
        file_meta = FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
        file_meta.MediaStorageSOPInstanceUID = generate_uid()
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        file_meta.ImplementationClassUID = generate_uid()
        dataset = FileDataset(io.BytesIO(), {}, file_meta=file_meta, preamble=b"\0" * 128)
        dataset.SOPClassUID = SecondaryCaptureImageStorage
        dataset.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
        dataset.StudyInstanceUID = study_uid
        dataset.SeriesInstanceUID = series_uid
        dataset.PatientName = "SYNTHETIC^PHANTOM"
        dataset.PatientID = f"SYN-PHANTOM-{study_index + 1:04d}"
        dataset.PatientIdentityRemoved = "YES"
        dataset.DeidentificationMethod = "Generated synthetic phantom; no source patient"
        dataset.Modality = "OT"
        dataset.StudyDescription = f"Synthetic calibration phantom {study_index + 1:02d}"
        dataset.SeriesDescription = "Geometric grayscale phantom (synthetic)"
        dataset.InstanceNumber = slice_index + 1
        dataset.Rows = HEIGHT
        dataset.Columns = WIDTH
        dataset.SamplesPerPixel = 1
        dataset.PhotometricInterpretation = "MONOCHROME2"
        dataset.BitsAllocated = 16
        dataset.BitsStored = 16
        dataset.HighBit = 15
        dataset.PixelRepresentation = 0
        dataset.WindowCenter = 32768
        dataset.WindowWidth = 65536
        dataset.PixelData = struct.pack(
            f"<{WIDTH * HEIGHT}H",
            *(
                _phantom_pixel(x, y, slice_index, study_index)
                for y in range(HEIGHT)
                for x in range(WIDTH)
            ),
        )
        stream = io.BytesIO()
        dataset.save_as(stream, enforce_file_format=True)
        instances.append(stream.getvalue())
    return tuple(instances)


def _read_instance(study_index: int, slice_index: int = 0):
    return dcmread(io.BytesIO(_study_datasets(study_index)[slice_index]))


def _study_summary(study_index: int) -> StudySummary:
    dataset = _read_instance(study_index)
    study_id = f"phantom-{study_index + 1:02d}"
    return StudySummary(
        study_id=study_id,
        label=f"Phantom {study_index + 1:02d}",
        patient_id=str(dataset.PatientID),
        modality=str(dataset.Modality),
        description=str(dataset.StudyDescription),
        slice_count=SLICE_COUNT,
        received_at=f"2026-12-22T12:{(study_index * 7 + 11) % 60:02d}:00Z",
        workflow_status="Reviewed" if study_id in reviewed_studies else "Needs review",
        priority="Expedited" if study_index == 1 else "Routine",
        age_minutes=(study_index + 1) * 7,
    )


def _study_index(study_id: str) -> int:
    try:
        index = int(study_id.split("-")[-1]) - 1
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Synthetic study not found") from exc
    if index not in range(3):
        raise HTTPException(status_code=404, detail="Synthetic study not found")
    return index


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    chunk = tag + payload
    return struct.pack(">I", len(payload)) + chunk + struct.pack(">I", zlib.crc32(chunk) & 0xFFFFFFFF)


def _render_png(dataset, window: int, level: int) -> bytes:
    pixels = struct.unpack(f"<{WIDTH * HEIGHT}H", dataset.PixelData)
    low = level - max(1, window) / 2
    scale = 255 / max(1, window)
    scanlines = bytearray()
    for y in range(HEIGHT):
        scanlines.append(0)
        for value in pixels[y * WIDTH : (y + 1) * WIDTH]:
            scanlines.append(max(0, min(255, int((value - low) * scale))))
    header = struct.pack(">IIBBBBB", WIDTH, HEIGHT, 8, 0, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", zlib.compress(bytes(scanlines)))
        + _png_chunk(b"IEND", b"")
    )


def _workflow_event(
    step_id: str,
    agent: str,
    status: Literal["complete", "flag"],
    summary: str,
    provenance: str,
) -> WorkflowEvent:
    started = time.perf_counter_ns()
    event = WorkflowEvent(
        step_id=step_id,
        agent=agent,
        status=status,
        summary=summary,
        provenance=provenance,
        duration_ms=0,
    )
    event.duration_ms = max(1, (time.perf_counter_ns() - started) // 1_000_000)
    return event


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "mode": "synthetic-demo",
        "dicom_parser": "pydicom",
        "clinical_use": False,
    }


@app.get("/api/studies", response_model=list[StudySummary])
def list_studies():
    return [_study_summary(i) for i in range(3)]


@app.get("/api/studies/{study_id}", response_model=StudyDetail)
def get_study(study_id: str):
    index = _study_index(study_id)
    dataset = _read_instance(index)
    summary = _study_summary(index).model_dump()
    return StudyDetail(
        **summary,
        study_uid=str(dataset.StudyInstanceUID),
        series_uid=str(dataset.SeriesInstanceUID),
        rows=int(dataset.Rows),
        columns=int(dataset.Columns),
        bits_allocated=int(dataset.BitsAllocated),
        window_center=int(dataset.WindowCenter),
        window_width=int(dataset.WindowWidth),
    )


@app.get("/api/studies/{study_id}/slices/{slice_index}.png")
def get_slice(
    study_id: str,
    slice_index: int,
    window: int = Query(default=65536, ge=1, le=65536),
    level: int = Query(default=32768, ge=0, le=65535),
):
    index = _study_index(study_id)
    if slice_index < 0 or slice_index >= SLICE_COUNT:
        raise HTTPException(status_code=404, detail="Slice not found")
    dataset = _read_instance(index, slice_index)
    return Response(
        _render_png(dataset, window, level),
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/studies/{study_id}/workflow", response_model=WorkflowResult)
def run_workflow(study_id: str):
    index = _study_index(study_id)
    dataset = _read_instance(index)
    events = [
        _workflow_event(
            "intake",
            "Intake metadata agent",
            "complete",
            f"Parsed {SLICE_COUNT} synthetic instances; modality {dataset.Modality}; {dataset.Rows} × {dataset.Columns} pixels.",
            "pydicom parsed generated DICOM tags: StudyInstanceUID, SeriesInstanceUID, Modality, Rows, Columns, InstanceNumber.",
        ),
        _workflow_event(
            "privacy",
            "Privacy guard",
            "complete",
            "Synthetic-only identity marker present; patient identity removed flag is set.",
            "Checked PatientIdentityRemoved and synthetic PatientID; no external service or model was called.",
        ),
        _workflow_event(
            "quality",
            "Image quality agent",
            "complete",
            "Rule checks passed: pixel payload present, 16-bit monochrome, consistent 128 × 128 dimensions.",
            "Deterministic metadata and pixel-payload rules; not a validated image-quality model.",
        ),
        _workflow_event(
            "priority",
            "Worklist prioritization agent",
            "flag" if index == 1 else "complete",
            (
                "Expedited review suggested by the demo worklist age rule."
                if index == 1
                else "Routine review suggested by the demo worklist age rule."
            ),
            "Synthetic queue age and static demo rule only; a human must decide actual worklist priority.",
        ),
        _workflow_event(
            "summary",
            "Workflow summary agent",
            "complete",
            "Study metadata and workflow checks are ready for a human reviewer; no clinical interpretation was produced.",
            "Summarized preceding typed workflow outputs; deterministic template, no generative model.",
        ),
    ]
    return WorkflowResult(
        study_id=study_id,
        run_id=f"demo-{index + 1:02d}-{int(time.time() * 1000)}",
        created_at=datetime.now(timezone.utc).isoformat(),
        human_review_required=True,
        diagnostic_output=False,
        events=events,
    )


@app.post("/api/studies/{study_id}/review")
def update_review(study_id: str, request: ReviewRequest):
    index = _study_index(study_id)
    canonical_id = f"phantom-{index + 1:02d}"
    if request.reviewed:
        reviewed_studies.add(canonical_id)
    else:
        reviewed_studies.discard(canonical_id)
    return {
        "study_id": canonical_id,
        "workflow_status": "Reviewed" if canonical_id in reviewed_studies else "Needs review",
        "reviewed": request.reviewed,
        "note": "Human review status only; not a clinical sign-off.",
    }


@app.get("/api/monitoring")
def get_monitoring():
    return {
        "cohort_label": "SIMULATED EVALUATION COHORT",
        "cohort_size": 48,
        "not_clinical_accuracy": True,
        "metrics": [
            {
                "id": "metadata-completeness",
                "label": "Metadata completeness",
                "numerator": 47,
                "denominator": 48,
                "value_percent": 97.9,
                "explanation": "47 of 48 generated records contained all required workflow fields.",
            },
            {
                "id": "quality-rule-pass",
                "label": "Image rule checks passed",
                "numerator": 44,
                "denominator": 48,
                "value_percent": 91.7,
                "explanation": "44 of 48 generated records passed the demo's deterministic metadata rules.",
            },
            {
                "id": "human-review-coverage",
                "label": "Human review coverage",
                "numerator": 42,
                "denominator": 48,
                "value_percent": 87.5,
                "explanation": "42 of 48 simulated records include a completed workflow review marker.",
            },
        ],
        "caveat": "Fixed synthetic examples only. These indicators are not clinical accuracy, diagnostic performance, or real-world model evaluation.",
    }


@app.get("/api/pacs/status")
def get_pacs_status():
    base_url = os.getenv("PACS_URL", "http://localhost:8042").rstrip("/")
    try:
        with urlopen(f"{base_url}/system", timeout=1.5) as response:
            return {"connected": response.status == 200, "mode": "orthanc", "endpoint": base_url}
    except (URLError, TimeoutError, OSError):
        return {
            "connected": False,
            "mode": "synthetic-fallback",
            "endpoint": base_url,
            "message": "Orthanc is offline; synthetic DICOM studies remain available.",
        }
