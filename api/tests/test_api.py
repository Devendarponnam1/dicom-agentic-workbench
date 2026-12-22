import json

import pytest
from fastapi.testclient import TestClient

from app import ai_summary
from app.main import app

client = TestClient(app)


def test_health_identifies_synthetic_demo():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "mode": "synthetic-demo",
        "dicom_parser": "pydicom",
        "clinical_use": False,
    }


def test_study_metadata_is_parsed_from_generated_dicom():
    response = client.get("/api/studies/phantom-01")
    assert response.status_code == 200
    study = response.json()
    assert study["patient_id"] == "SYN-PHANTOM-0001"
    assert study["slice_count"] == 12
    assert study["rows"] == 128
    assert study["bits_allocated"] == 16


def test_slice_endpoint_renders_png_and_bounds_navigation():
    response = client.get("/api/studies/phantom-01/slices/3.png?window=32000&level=30000")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.content.startswith(b"\x89PNG\r\n\x1a\n")
    assert client.get("/api/studies/phantom-01/slices/12.png").status_code == 404


def test_agent_run_is_auditable_and_non_diagnostic():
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


def test_unknown_study_is_not_silently_accepted():
    assert client.get("/api/studies/phantom-99").status_code == 404


def test_monitoring_is_explicitly_synthetic():
    data = client.get("/api/monitoring").json()
    assert data["cohort_label"] == "SIMULATED EVALUATION COHORT"
    assert data["cohort_size"] == 48
    assert data["not_clinical_accuracy"] is True


def test_human_review_marker_persists_in_demo_worklist():
    response = client.post("/api/studies/phantom-03/review", json={"reviewed": True})
    assert response.status_code == 200
    assert response.json()["workflow_status"] == "Reviewed"
    studies = {study["study_id"]: study for study in client.get("/api/studies").json()}
    assert studies["phantom-03"]["workflow_status"] == "Reviewed"


def test_summary_uses_deterministic_fallback_without_credentials(monkeypatch):
    monkeypatch.setenv("AI_SUMMARY_ENABLED", "true")
    monkeypatch.delenv("AI_SUMMARY_API_KEY", raising=False)

    response = client.post("/api/studies/phantom-01/workflow")

    assert response.status_code == 200
    result = response.json()
    assert result["summary_mode"] == "demo"
    assert result["summary_provider"] == "deterministic demo"
    assert result["summary_error"] is None
    assert result["events"][-1]["status"] == "complete"
    assert "no clinical interpretation" in result["events"][-1]["summary"]


def test_openai_compatible_summary_sends_allowlisted_strict_schema(monkeypatch):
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


def test_provider_failure_is_visible_and_uses_safe_fallback(monkeypatch):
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


def test_provider_summary_rejects_clinical_content(monkeypatch):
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

    assert response.status_code == 200
    result = response.json()
    assert result["summary_mode"] == "provider-error"
    assert "outside the non-clinical summary scope" in result["summary_error"]
    assert result["events"][-1]["status"] == "flag"
    assert "no clinical interpretation" in result["events"][-1]["summary"]


def test_invalid_safety_configuration_disables_provider_and_is_visible(monkeypatch):
    monkeypatch.setenv("AI_SUMMARY_ENABLED", "true")
    monkeypatch.setenv("AI_SUMMARY_API_KEY", "synthetic-test-secret")
    monkeypatch.setenv("AI_SUMMARY_SAFETY_MODE", "off")

    status = client.get("/api/ai/status")
    workflow = client.post("/api/studies/phantom-01/workflow")

    assert status.status_code == 200
    assert status.json()["mode"] == "provider-error"
    assert status.json()["error"] == "AI summary is disabled because strict safety mode is required."
    assert "api_key" not in status.text
    assert workflow.json()["summary_mode"] == "provider-error"
    assert workflow.json()["events"][-1]["status"] == "flag"


def test_invalid_timeout_is_reported_without_provider_call(monkeypatch):
    monkeypatch.setenv("AI_SUMMARY_ENABLED", "true")
    monkeypatch.setenv("AI_SUMMARY_API_KEY", "synthetic-test-secret")
    monkeypatch.setenv("AI_SUMMARY_TIMEOUT_SECONDS", "not-a-number")

    status = client.get("/api/ai/status")
    workflow = client.post("/api/studies/phantom-01/workflow")

    assert status.json()["mode"] == "provider-error"
    assert status.json()["error"] == "AI summary timeout must be a number between 1 and 60 seconds."
    assert workflow.json()["summary_mode"] == "provider-error"


def test_remote_provider_requires_tls_and_reports_configuration_error(monkeypatch):
    monkeypatch.setenv("AI_SUMMARY_ENABLED", "true")
    monkeypatch.setenv("AI_SUMMARY_API_KEY", "synthetic-test-secret")
    monkeypatch.setenv("AI_SUMMARY_BASE_URL", "http://ai.example.test/v1")

    status = client.get("/api/ai/status")
    workflow = client.post("/api/studies/phantom-01/workflow")

    assert status.json()["mode"] == "provider-error"
    assert "HTTPS is required" in status.json()["error"]
    assert workflow.json()["summary_mode"] == "provider-error"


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
