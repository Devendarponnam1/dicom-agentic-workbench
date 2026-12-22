# DICOM Agentic Workbench

**A synthetic-data PACS workflow lab for exploring safe, auditable AI-agent patterns in medical imaging.**

> Portfolio/demo software only. It is not a medical device and does not diagnose, recommend treatment, or replace a qualified human. Use synthetic data only; never upload protected health information (PHI).

![DICOM Agentic Workbench dashboard](docs/screenshots/workbench.png)
![Responsive mobile workbench](docs/screenshots/workbench-mobile.png)

## What it demonstrates

- **DICOM intake:** reads real, locally generated DICOM Secondary Capture instances with `pydicom`; exposes study, series, and instance metadata.
- **Grayscale review:** displays the generated 16-bit phantom slices with adjustable window/level and slice navigation.
- **Auditable workflow agents:** five bounded, deterministic steps—intake metadata, privacy guard, image-quality rules, worklist prioritization, and a non-diagnostic workflow summary. Each event records its inputs, output, and provenance.
- **Human review gate:** workflow results remain suggestions until a person marks the study reviewed.
- **Synthetic model-monitoring view:** transparent counts from a fixed, simulated cohort. These are rule-coverage indicators, not clinical accuracy or real-world performance claims.
- **PACS connection status:** checks an optional local Orthanc endpoint; the app falls back to its generated in-memory DICOM studies if Orthanc is not running.
- **Responsive interface:** a focused study workbench with worklist, viewer, agent trace, and monitoring dashboard.

## Architecture

```text
React + TypeScript (Vite)
   │ REST / PNG
   ▼
FastAPI ── pydicom ── in-memory synthetic DICOM phantom
   │
   └── optional DICOMweb status check ── Orthanc ── PostgreSQL index
```

The demo API generates three small synthetic phantom studies at startup. DICOM objects are built and parsed with `pydicom`; slice pixels are encoded as grayscale PNG by the API. No real patient records, external model APIs, or credentials are required.

## Run locally

Requirements: Python 3.10+ and Node.js 20+.

```powershell
# Terminal 1: API
cd api
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
uvicorn app.main:app --reload --port 8001

# Terminal 2: web app
cd web
npm install
npm run dev
```

Open [http://localhost:5174](http://localhost:5174). The API health check and interactive API docs are at [http://localhost:8001/api/health](http://localhost:8001/api/health) and [http://localhost:8001/docs](http://localhost:8001/docs).

## Optional local PACS stack

Docker Compose starts Orthanc with its PostgreSQL index plugin and a local PostgreSQL database:

```powershell
docker compose up -d
```

Orthanc is available at [http://localhost:8042](http://localhost:8042); DICOMweb is served under `/dicom-web/`. The demo API checks the Orthanc system endpoint at `http://localhost:8042`. The synthetic worklist remains available regardless of PACS status; this portfolio demo does **not** automatically store or forward studies to Orthanc.

The Compose credentials are deliberately local-development defaults. Do not expose these services to a network, use these defaults for deployment, or put patient data into this demo. For any real environment, configure access control, TLS, secrets, audit retention, backup/recovery, and institutional privacy/security review.

## Demo walkthrough

1. Select one of the clearly labeled synthetic phantom studies.
2. Move through slices and adjust window/level to inspect the generated grayscale volume.
3. Run **Analyze workflow** and review each agent's bounded output and provenance.
4. Mark the result reviewed to demonstrate the human checkpoint.
5. Open **Monitoring** to inspect the simulated rule-coverage cohort and its caveats.

## Checks

```powershell
# API tests (from api/)
python -m pytest

# Frontend checks (from web/)
npm run typecheck
npm run build
```

## Safety and limitations

- All included records and image pixels are generated synthetic phantoms; they do not represent patients or clinical images.
- Agent steps are deterministic workflow demonstrations. They do not infer disease, provide a diagnosis, or suggest treatment.
- The privacy step checks a limited set of DICOM identity fields in the synthetic study; it is not a validated de-identification service.
- Image-quality checks are simple metadata/pixel rules, not a validated quality model.
- The monitoring cohort and values are fixed synthetic examples, not measured clinical performance, model accuracy, or evidence of fitness for clinical use.
- Human review is required. Do not use this software for clinical decisions or enter real PHI.

## Skills demonstrated

Python, FastAPI, typed API contracts, DICOM parsing with pydicom, grayscale pixel rendering, React, TypeScript, responsive product UI, REST integration, deterministic agent orchestration, event provenance, human-in-the-loop review, synthetic evaluation design, automated tests, and containerized PACS/database architecture.
