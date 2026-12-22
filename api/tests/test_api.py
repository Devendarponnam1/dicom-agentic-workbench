from fastapi.testclient import TestClient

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
