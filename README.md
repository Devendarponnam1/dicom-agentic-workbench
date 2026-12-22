# DICOM Agentic Workbench

An interactive synthetic DICOM workflow lab showcasing Python, healthcare data engineering, auditable AI agents, persistent application state, and reproducible machine-learning evaluation.

> **Portfolio demo only — not for clinical use.** Every included study is generated synthetic phantom data. Do not upload real DICOM, PHI, or patient information. Agent/model outputs are workflow demonstrations, not diagnosis or treatment advice.

![DICOM Agentic Workbench dashboard](docs/screenshots/workbench.png)

## Try the demo

Seeded local account: **demo@arcwell.local** / **Demo-Study-2026!**. This password is for the local demo only; change the seeded credentials before sharing a deployment.

1. Sign in or create a local account.
2. Select a generated phantom study and use the grayscale viewer's slice and window/level controls.
3. Run **Analyze workflow** to inspect five typed, provenance-labeled agent steps as events stream over an authenticated WebSocket.
4. Mark the result reviewed to demonstrate the human checkpoint; review state and run history persist in the database.
5. Open **Monitoring** for the generated-cohort model evaluations, confusion matrices, and feature importance.

The local Vite app is served at `http://localhost:5174/`; the API and interactive docs are at `http://localhost:8001/` and `http://localhost:8001/docs`.

## What it demonstrates

- **Authentication:** signup/login, Argon2 password hashes, signed 12-hour JWT in an HttpOnly/SameSite cookie, protected API routes, and account-scoped review/activity records.
- **DICOM/PACS workflow:** `pydicom`-generated 16-bit Secondary Capture phantoms, metadata inspection, slice rendering, adjustable window/level, and optional Orthanc connectivity check.
- **Five bounded workflow agents:** intake metadata, privacy guard, image-quality screening, synthetic worklist prioritization, and structured non-diagnostic summary. Events include status and provenance; a human review remains required.
- **Real-time activity:** authenticated WebSocket agent-step events plus persistent run/event history in SQLite or PostgreSQL.
- **Reproducible ML examples:** two deterministic pure-Python random forests trained on generated labels with a held-out synthetic split, persisted JSON artifacts, confusion matrices, macro metrics, and Gini feature importance. These are engineering demonstrations, not clinical or real-world performance evidence.
- **Optional AI summaries:** provider-neutral OpenAI-compatible structured output with strict synthetic-field allowlisting and deterministic fallback. No key is required; external calls are disabled by default.
- **Responsive React/TypeScript interface** with sign-in/sign-up, viewer, worklist, agent trace, review controls, and model monitoring.

## Architecture

```text
React + TypeScript / Vite
       │ same-origin REST + authenticated WebSocket
       ▼
FastAPI ─ pydicom ─ generated synthetic DICOM phantom studies
   ├── SQLAlchemy ─ SQLite (default) or PostgreSQL (Compose)
   ├── bounded agent workflow + JSON random-forest artifacts
   └── optional OpenAI-compatible workflow-summary provider

Optional Orthanc: separate local PACS status integration (DICOMweb enabled)
```

## Run locally

Requirements: Python 3.10+ and Node.js 20+. Run these commands from the repository root in separate terminals:

```powershell
# API and persistent SQLite database (default)
cd api
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn app.main:app --reload --env-file .env --port 8001

# Frontend
cd web
npm install
npm run dev
```

Open `http://localhost:5174/` and sign in with the demo credentials above, or create an account. SQLite state, the locally generated signing key, and model artifacts are stored under `api/data/` by default and are ignored by Git. Startup creates the schema and deterministic synthetic demo records.

### PostgreSQL and optional Orthanc

Docker Compose starts a dedicated application PostgreSQL database on host port `5433`, plus the separate Orthanc PostgreSQL index and Orthanc/DICOMweb service:

```powershell
docker compose up -d
```

To use PostgreSQL for application accounts/studies/activity, set this in `api/.env` and restart the API:

```dotenv
DATABASE_URL=postgresql+psycopg://workbench:local-demo-only@localhost:5433/workbench
```

The Compose passwords and disabled Orthanc authentication are local-demo settings only; do not expose this stack or use it for patient data. Orthanc is at `http://localhost:8042`, and its DICOMweb endpoint is `/dicom-web/`. The app currently checks Orthanc availability but does not ingest, store, or forward workbench studies to it. Docker/Orthanc are optional; SQLite/mock synthetic studies are the default.

## Optional OpenAI-compatible summary

In `api/.env`, set `AI_SUMMARY_ENABLED=true`, `AI_SUMMARY_API_KEY`, and `AI_SUMMARY_MODEL` to enable provider calls. The default is disabled and deterministic. Configure `AI_SUMMARY_PROVIDER`, `AI_SUMMARY_BASE_URL`, `AI_SUMMARY_TIMEOUT_SECONDS` (1–60), and keep `AI_SUMMARY_SAFETY_MODE=strict`. Remote endpoints require HTTPS; local loopback model servers may use HTTP.

Only allowlisted generated workflow metadata is sent: modality, image dimensions, slice count, pixel format, synthetic quality result, and synthetic worklist suggestion. No patient IDs, names, DICOM UIDs, pixel data, images, or real studies are provided to the summary provider. Provider failures or out-of-scope output are surfaced and fall back to a deterministic summary. Structured output and allowlisting reduce risk but do not validate clinical use or guarantee model behavior.

## Configuration and tests

See [`api/.env.example`](api/.env.example) for database, demo-account, cookie, PACS, and optional AI settings. Set a unique `APP_SECRET_KEY` (at least 32 characters) and `COOKIE_SECURE=true` behind HTTPS for any shared deployment. The local demo account is seeded only when it does not already exist.

```powershell
# Backend tests
cd api
python -m pytest tests -q

# Frontend typecheck and production build
cd web
npm run build
```

## Safety and limitations

- Generated phantoms are geometric calibration patterns, not anatomy or patient images.
- Privacy, quality, prioritization, and summary agents demonstrate bounded workflow orchestration; they are not validated medical algorithms.
- ML labels and test examples are generated from the same synthetic rules used to define the demo tasks; reported scores are not clinical accuracy or evidence of generalization.
- The database uses startup schema creation (`create_all`), not a versioned production migration framework.
- Orthanc integration is a connectivity check only. No real PACS ingest, DICOMweb query/store, or clinical integration is implemented.
- Use synthetic data only. Require independent security, privacy, and clinical validation before considering any real-world adaptation.

## Skills demonstrated

Python, FastAPI, SQLAlchemy, Argon2/JWT authentication, PostgreSQL/SQLite persistence, pydicom, DICOM grayscale rendering, React, TypeScript, WebSockets, bounded AI-agent orchestration, model training/evaluation, provenance, human-in-the-loop workflows, automated tests, and containerized infrastructure.
