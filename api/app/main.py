from __future__ import annotations

import asyncio
import io
import os
import re
import struct
import time
import uuid
import zlib
from datetime import datetime, timezone
from functools import lru_cache
from typing import Literal
from urllib.error import URLError
from urllib.request import urlopen

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pydicom import dcmread
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.ai_summary import (
    ProviderError,
    SummaryContext,
    generate_summary,
    get_summary_settings,
    summary_status,
)
from app import database
from app.database import (
    AgentEvent,
    AgentRun,
    ModelEvaluation,
    Study,
    StudyReview,
    User,
    create_schema,
    get_db,
    get_data_dir,
    seed_studies,
)
from app.ml_models import MODEL_SPECS, evaluations as get_model_evaluations, predict as predict_model, train_and_persist
from app.security import (
    TOKEN_COOKIE,
    create_token,
    current_user as decode_current_user,
    decode_token,
    hash_password,
    verify_password,
)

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
    summary_mode: Literal["demo", "provider", "provider-error"] = "demo"
    summary_provider: str = "deterministic demo"
    summary_model: str | None = None
    summary_error: str | None = None
    events: list[WorkflowEvent]


class ReviewRequest(BaseModel):
    reviewed: bool


class SignupRequest(BaseModel):
    full_name: str = Field(min_length=2, max_length=80)
    email: str = Field(min_length=5, max_length=254)
    password: str = Field(min_length=12, max_length=128)


class LoginRequest(BaseModel):
    email: str = Field(min_length=5, max_length=254)
    password: str = Field(min_length=1, max_length=128)


class UserResponse(BaseModel):
    id: str
    full_name: str
    email: str


class ModelPredictionRequest(BaseModel):
    features: list[float] = Field(min_length=1, max_length=8)


class StudyDetail(StudySummary):
    study_uid: str
    series_uid: str
    rows: int
    columns: int
    bits_allocated: int
    window_center: int
    window_width: int


class AgentConnectionManager:
    def __init__(self) -> None:
        self.connections: dict[str, set[WebSocket]] = {}
        self._lock = asyncio.Lock()

    async def connect(self, user_id: str, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self.connections.setdefault(user_id, set()).add(websocket)

    async def disconnect(self, user_id: str, websocket: WebSocket) -> None:
        async with self._lock:
            peers = self.connections.get(user_id)
            if peers:
                peers.discard(websocket)
                if not peers:
                    self.connections.pop(user_id, None)

    async def publish(self, user_id: str, message: dict) -> None:
        async with self._lock:
            peers = list(self.connections.get(user_id, set()))
        for websocket in peers:
            try:
                await websocket.send_json(message)
            except (RuntimeError, WebSocketDisconnect):
                await self.disconnect(user_id, websocket)


agent_connections = AgentConnectionManager()


def _session_cookie(response: Response, user: User) -> None:
    response.set_cookie(
        TOKEN_COOKIE,
        create_token(user.id),
        httponly=True,
        secure=os.getenv("COOKIE_SECURE", "false").strip().lower() in {"1", "true", "yes", "on"},
        samesite="lax",
        max_age=12 * 60 * 60,
        path="/",
    )


def _user_payload(user: User) -> UserResponse:
    return UserResponse(id=user.id, full_name=user.full_name, email=user.email)


def require_user(request: Request, db: Session = Depends(get_db)) -> User:
    return decode_current_user(request, db)


def _review_state(db: Session, user_id: str, study_id: str) -> str:
    review = db.scalar(
        select(StudyReview).where(
            StudyReview.user_id == user_id,
            StudyReview.study_id == study_id,
        )
    )
    return "Reviewed" if review and review.reviewed else "Needs review"


@app.on_event("startup")
def initialize_workbench() -> None:
    create_schema()
    with database.SessionLocal() as db:
        seed_studies(
            db,
            [
                {
                    "study_id": f"phantom-{index + 1:02d}",
                    "label": f"Phantom {index + 1:02d}",
                    "patient_id": f"SYN-PHANTOM-{index + 1:04d}",
                    "modality": "OT",
                    "description": f"Synthetic calibration phantom {index + 1:02d}",
                    "slice_count": SLICE_COUNT,
                    "priority": "Expedited" if index == 1 else "Routine",
                    "age_minutes": 95 if index == 1 else (index + 1) * 7,
                    "received_at": datetime(2026, 12, 22, 12, (index * 7 + 11) % 60, tzinfo=timezone.utc),
                }
                for index in range(3)
            ],
        )
        demo_email = os.getenv("DEMO_ACCOUNT_EMAIL", "demo@arcwell.local").strip().lower()
        if db.scalar(select(User).where(User.email == demo_email)) is None:
            db.add(
                User(
                    id=str(uuid.uuid4()),
                    email=demo_email,
                    full_name="Jordan Davis",
                    password_hash=hash_password(os.getenv("DEMO_ACCOUNT_PASSWORD", "Demo-Study-2026!")),
                )
            )
            db.commit()
        train_and_persist(db)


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


def _study_summary(study: Study, db: Session, user_id: str) -> StudySummary:
    study_index = _study_index(study.study_id)
    dataset = _read_instance(study_index)
    return StudySummary(
        study_id=study.study_id,
        label=study.label,
        patient_id=str(dataset.PatientID),
        modality=str(dataset.Modality),
        description=study.description,
        slice_count=study.slice_count,
        received_at=study.received_at.isoformat(),
        workflow_status=_review_state(db, user_id, study.study_id),
        priority=study.priority,
        age_minutes=study.age_minutes,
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


@app.post("/api/auth/signup", response_model=UserResponse, status_code=201)
def signup(request: SignupRequest, response: Response, db: Session = Depends(get_db)):
    email = request.email.strip().lower()
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        raise HTTPException(status_code=422, detail="Enter a valid email address.")
    if len(request.password) < 12:
        raise HTTPException(status_code=422, detail="Use a password with at least 12 characters.")
    if db.scalar(select(User).where(User.email == email)):
        raise HTTPException(status_code=409, detail="An account with that email already exists.")
    user = User(
        id=str(uuid.uuid4()),
        full_name=request.full_name.strip(),
        email=email,
        password_hash=hash_password(request.password),
    )
    db.add(user)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(status_code=409, detail="An account with that email already exists.") from exc
    _session_cookie(response, user)
    return _user_payload(user)


@app.post("/api/auth/login", response_model=UserResponse)
def login(request: LoginRequest, response: Response, db: Session = Depends(get_db)):
    user = db.scalar(select(User).where(User.email == request.email.strip().lower()))
    if user is None or not verify_password(request.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Email or password is incorrect.")
    _session_cookie(response, user)
    return _user_payload(user)


@app.post("/api/auth/logout")
def logout(response: Response):
    response.delete_cookie(TOKEN_COOKIE, httponly=True, secure=os.getenv("COOKIE_SECURE", "false").lower() in {"1", "true", "yes", "on"}, samesite="lax", path="/")
    return {"ok": True}


@app.get("/api/auth/me", response_model=UserResponse)
def get_me(user: User = Depends(require_user)):
    return _user_payload(user)


@app.websocket("/api/ws/agents")
async def agent_websocket(websocket: WebSocket):
    token = websocket.cookies.get(TOKEN_COOKIE)
    if not token:
        await websocket.close(code=4401, reason="Sign in required")
        return
    try:
        user_id = decode_token(token)
    except HTTPException:
        await websocket.close(code=4401, reason="Session expired")
        return
    with database.SessionLocal() as db:
        if db.get(User, user_id) is None:
            await websocket.close(code=4401, reason="Account unavailable")
            return
    await agent_connections.connect(user_id, websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        await agent_connections.disconnect(user_id, websocket)


@app.get("/api/ai/status")
def get_ai_status(_user: User = Depends(require_user)):
    return summary_status()


@app.get("/api/studies", response_model=list[StudySummary])
def list_studies(
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    studies = db.scalars(select(Study).order_by(Study.study_id)).all()
    return [_study_summary(study, db, user.id) for study in studies]


@app.get("/api/studies/{study_id}", response_model=StudyDetail)
def get_study(study_id: str, user: User = Depends(require_user), db: Session = Depends(get_db)):
    index = _study_index(study_id)
    study = db.get(Study, study_id)
    if study is None:
        raise HTTPException(status_code=404, detail="Synthetic study not found.")
    dataset = _read_instance(index)
    summary = _study_summary(study, db, user.id).model_dump()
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
    _user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    index = _study_index(study_id)
    if db.get(Study, study_id) is None:
        raise HTTPException(status_code=404, detail="Synthetic study not found.")
    if slice_index < 0 or slice_index >= SLICE_COUNT:
        raise HTTPException(status_code=404, detail="Slice not found")
    dataset = _read_instance(index, slice_index)
    return Response(
        _render_png(dataset, window, level),
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/studies/{study_id}/workflow", response_model=WorkflowResult)
async def run_workflow(
    study_id: str,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    index = _study_index(study_id)
    study = db.get(Study, study_id)
    if study is None:
        raise HTTPException(status_code=404, detail="Synthetic study not found.")
    dataset = _read_instance(index)
    run_id = str(uuid.uuid4())
    run = AgentRun(
        id=run_id,
        user_id=user.id,
        study_id=study_id,
        status="running",
    )
    db.add(run)
    db.commit()
    await agent_connections.publish(user.id, {"type": "run_started", "run_id": run_id, "study_id": study_id})

    pixel_values = struct.unpack(f"<{WIDTH * HEIGHT}H", dataset.PixelData)
    mean_pixel = sum(pixel_values) / len(pixel_values)
    variance = sum((value - mean_pixel) ** 2 for value in pixel_values) / len(pixel_values)
    signal_to_noise = mean_pixel / max(1.0, variance**0.5)
    quality_prediction = predict_model("quality-rf-v1", [signal_to_noise, 0.008, WIDTH, 0])
    priority_prediction = predict_model(
        "priority-rf-v1",
        [study.age_minutes, 0, 0],
    )
    context = SummaryContext(
        modality=str(dataset.Modality),
        image_dimensions=f"{dataset.Rows} × {dataset.Columns}",
        slice_count=SLICE_COUNT,
        pixel_format=f"{dataset.BitsAllocated}-bit monochrome",
        synthetic_quality_checks="pixel payload present; 16-bit monochrome; consistent 128 × 128 dimensions",
        synthetic_worklist_suggestion="Expedited review suggested by a synthetic queue-age rule"
        if index == 1
        else "Routine review suggested by a synthetic queue-age rule",
    )
    settings = get_summary_settings()
    provider_status = summary_status(settings)
    summary_mode: Literal["demo", "provider", "provider-error"] = "demo"
    summary_provider = "deterministic demo"
    summary_model: str | None = None
    summary_error: str | None = None
    summary_text = (
        "Study metadata and workflow checks are ready for a human reviewer; "
        "no clinical interpretation was produced."
    )
    summary_provenance = (
        "Deterministic template using an allowlisted synthetic summary context; no external model or patient data."
    )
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
            "complete" if dataset.PatientIdentityRemoved == "YES" and str(dataset.PatientID).startswith("SYN-PHANTOM-") else "flag",
            "Synthetic identity marker verified; identity-removed flag is set."
            if dataset.PatientIdentityRemoved == "YES" and str(dataset.PatientID).startswith("SYN-PHANTOM-")
            else "Privacy guard rejected a study without the expected synthetic identity markers.",
            "Checked allowlisted PatientIdentityRemoved and synthetic PatientID tags; no patient metadata is sent to external models.",
        ),
        _workflow_event(
            "quality",
            "Image quality agent",
            "complete" if quality_prediction["class"] == "pass" else "flag",
            f"Synthetic image-quality random-forest baseline predicted '{quality_prediction['class']}'.",
            "quality-rf-v1 RandomForestClassifier, fixed synthetic feature vector; not a clinical or validated quality model.",
        ),
        _workflow_event(
            "priority",
            "Worklist prioritization agent",
            "flag" if priority_prediction["class"] == "expedited" else "complete",
            (
                f"Expedited human review suggested by the synthetic prioritization model "
                f"(queue age {study.age_minutes} min; synthetic features only)."
                if priority_prediction["class"] == "expedited"
                else f"Routine review suggested by the synthetic prioritization model "
                f"(queue age {study.age_minutes} min; synthetic features only)."
            ),
            "priority-rf-v1 RandomForestClassifier; simulated labels, no clinical triage; human decides actual priority.",
        ),
    ]
    for step_order, event_item in enumerate(events, start=1):
        db.add(
            AgentEvent(
                run_id=run_id,
                step_order=step_order,
                step_id=event_item.step_id,
                agent=event_item.agent,
                status=event_item.status,
                summary=event_item.summary,
                provenance=event_item.provenance,
                duration_ms=event_item.duration_ms,
            )
        )
        db.commit()
        await agent_connections.publish(
            user.id,
            {"type": "agent_step", "run_id": run_id, "study_id": study_id, "event": event_item.model_dump()},
        )
        await asyncio.sleep(0.15)

    summary_started = time.perf_counter_ns()
    if provider_status["mode"] == "provider-error":
        summary_mode = "provider-error"
        summary_provider = settings.provider
        summary_model = settings.model
        summary_error = provider_status["error"]
        summary_text += " Configured AI summary is unavailable; deterministic fallback shown."
        summary_provenance = (
            f"Provider {settings.provider}, model {settings.model}; unsafe or invalid configuration rejected. "
            "Deterministic fallback shown; human review required."
        )
    elif provider_status["configured"]:
        summary_provider = settings.provider
        summary_model = settings.model
        try:
            ai_summary = await asyncio.to_thread(generate_summary, context)
            summary_text = ai_summary.summary
            summary_mode = "provider"
            summary_provenance = (
                f"OpenAI-compatible provider {settings.provider}, model {settings.model}; "
                "strict structured output over allowlisted synthetic fields only. Human review required."
            )
        except ProviderError as exc:
            summary_mode = "provider-error"
            summary_error = str(exc)
            summary_text += " Configured AI summary was unavailable; deterministic fallback shown."
            summary_provenance = (
                f"Provider {settings.provider}, model {settings.model}; summary request failed safely. "
                "Deterministic fallback shown; human review required."
            )
    summary_event = _workflow_event(
        "summary",
        "Workflow summary agent",
        "flag" if summary_mode == "provider-error" else "complete",
        summary_text,
        summary_provenance,
    )
    summary_event.duration_ms = max(1, (time.perf_counter_ns() - summary_started) // 1_000_000)
    events.append(summary_event)
    db.add(
        AgentEvent(
            run_id=run_id,
            step_order=len(events),
            step_id=summary_event.step_id,
            agent=summary_event.agent,
            status=summary_event.status,
            summary=summary_event.summary,
            provenance=summary_event.provenance,
            duration_ms=summary_event.duration_ms,
        )
    )
    run.status = "complete"
    run.summary_mode = summary_mode
    run.summary_provider = summary_provider
    run.summary_model = summary_model
    run.summary_error = summary_error
    run.completed_at = datetime.now(timezone.utc)
    db.commit()
    await agent_connections.publish(
        user.id,
        {"type": "agent_step", "run_id": run_id, "study_id": study_id, "event": summary_event.model_dump()},
    )
    await agent_connections.publish(
        user.id,
        {"type": "run_completed", "run_id": run_id, "study_id": study_id, "summary_mode": summary_mode},
    )
    return WorkflowResult(
        study_id=study_id,
        run_id=run_id,
        created_at=datetime.now(timezone.utc).isoformat(),
        human_review_required=True,
        diagnostic_output=False,
        summary_mode=summary_mode,
        summary_provider=summary_provider,
        summary_model=summary_model,
        summary_error=summary_error,
        events=events,
    )


@app.post("/api/studies/{study_id}/review")
def update_review(
    study_id: str,
    request: ReviewRequest,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    _study_index(study_id)
    if db.get(Study, study_id) is None:
        raise HTTPException(status_code=404, detail="Synthetic study not found.")
    review = db.scalar(
        select(StudyReview).where(
            StudyReview.user_id == user.id,
            StudyReview.study_id == study_id,
        )
    )
    if review is None:
        review = StudyReview(user_id=user.id, study_id=study_id, reviewed=request.reviewed)
        db.add(review)
    else:
        review.reviewed = request.reviewed
        review.updated_at = datetime.now(timezone.utc)
    db.commit()
    return {
        "study_id": study_id,
        "workflow_status": "Reviewed" if request.reviewed else "Needs review",
        "reviewed": request.reviewed,
        "note": "Human review status only; not a clinical sign-off.",
    }


@app.get("/api/studies/{study_id}/activity")
def get_study_activity(
    study_id: str,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    if db.get(Study, study_id) is None:
        raise HTTPException(status_code=404, detail="Synthetic study not found.")
    runs = db.scalars(
        select(AgentRun)
        .where(AgentRun.user_id == user.id, AgentRun.study_id == study_id)
        .order_by(AgentRun.created_at.desc())
        .limit(10)
    ).all()
    return [
        {
            "run_id": run.id,
            "status": run.status,
            "summary_mode": run.summary_mode,
            "created_at": run.created_at.isoformat(),
            "events": [
                {
                    "step_id": event.step_id,
                    "agent": event.agent,
                    "status": event.status,
                    "summary": event.summary,
                    "provenance": event.provenance,
                    "duration_ms": event.duration_ms,
                }
                for event in run.events
            ],
        }
        for run in runs
    ]


@app.get("/api/monitoring")
def get_monitoring(_user: User = Depends(require_user)):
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


@app.get("/api/ml/evaluations")
def get_ml_evaluations(_user: User = Depends(require_user), db: Session = Depends(get_db)):
    models = get_model_evaluations(db)
    return {
        "cohort_label": "SYNTHETIC GENERATED COHORTS",
        "evaluations": [
            {
                "version": model.version,
                "task": model.task,
                "algorithm": model.algorithm,
                "dataset_label": model.dataset_label,
                "sample_count": model.sample_count,
                "train_count": model.train_count,
                "test_count": model.test_count,
                "metrics": model.metrics,
                "feature_importance": model.feature_importance,
                "confusion_matrix": model.confusion_matrix,
                "artifact_available": model.artifact_available,
                "created_at": model.created_at.isoformat(),
                "caveat": "Synthetic labels and generated features only; not clinical performance or real-world validation.",
            }
            for model in models
        ],
    }


@app.post("/api/ml/predict/{version}")
def run_ml_prediction(
    version: str,
    request: ModelPredictionRequest,
    _user: User = Depends(require_user),
):
    if version not in MODEL_SPECS:
        raise HTTPException(status_code=404, detail="Synthetic demo model not found.")
    if len(request.features) != len(MODEL_SPECS[version]["features"]):
        raise HTTPException(status_code=422, detail="Feature vector does not match model input schema.")
    try:
        return predict_model(version, request.features)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=422, detail="Synthetic model is unavailable for this input.") from exc


@app.get("/api/pacs/status")
def get_pacs_status(_user: User = Depends(require_user)):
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
