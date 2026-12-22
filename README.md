# DICOM Agentic Workbench

**A synthetic-data PACS workflow lab for exploring safe, auditable AI-agent patterns in medical imaging.**

> Portfolio/demo software only. It is not a medical device and does not diagnose, recommend treatment, or replace a qualified human. Use synthetic data only; never upload protected health information (PHI).

![DICOM Agentic Workbench dashboard](docs/screenshots/workbench.png)
![Responsive mobile workbench](docs/screenshots/workbench-mobile.png)

## What it demonstrates

- **DICOM intake:** reads real, locally generated DICOM Secondary Capture instances with `pydicom`; exposes study, series, and instance metadata.
- **Grayscale review:** displays the generated 16-bit phantom slices with adjustable window/level and slice navigation.
- **Auditable workflow agents:** five bounded steps—intake metadata, privacy guard, image-quality rules, worklist prioritization, and a non-diagnostic workflow summary. The first four are deterministic; the optional summary agent can use an OpenAI-compatible provider. Each event records its output and provenance.
- **Optional AI summaries:** provider-neutral structured JSON output, allowlisted synthetic-only context, configurable timeout/model, visible provider errors, and deterministic no-key fallback. No clinical advice or image-based interpretation.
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

The demo API generates three small synthetic phantom studies at startup. DICOM objects are built and parsed with `pydicom`; slice pixels are encoded as grayscale PNG by the API. By default, no external model API or credentials are required.

## Run locally

Requirements: Python 3.10+ and Node.js 20+.

```powershell
# Terminal 1: API
cd api
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn app.main:app --reload --env-file .env --port 8001

# Terminal 2: web app
cd web
npm install
npm run dev
```

Open [http://localhost:5174](http://localhost:5174). The API health check and interactive API docs are at [http://localhost:8001/api/health](http://localhost:8001/api/health) and [http://localhost:8001/docs](http://localhost:8001/docs).

### Optional OpenAI-compatible workflow-summary provider

The local deterministic summary is used unless provider calls are explicitly enabled **and** a key is supplied. Copy `api/.env.example` to `api/.env`, then set the values below. Keep `.env` private; never commit keys. The summary agent sends only a small allowlist of generated fields (modality, dimensions, slice count, pixel format, synthetic rule-check result, and synthetic worklist suggestion). It does not send patient IDs, names, DICOM UIDs, pixel data, images, or real studies.

| Variable | Purpose | Default |
|---|---|---|
| `AI_SUMMARY_ENABLED` | Explicit opt-in (`true` to call the provider) | `false` |
| `AI_SUMMARY_PROVIDER` | Provider adapter | `openai-compatible` |
| `AI_SUMMARY_BASE_URL` | OpenAI-compatible API root (the app appends `/chat/completions`) | `https://api.openai.com/v1` |
| `AI_SUMMARY_MODEL` | Model identifier accepted by your endpoint | `gpt-4o-mini` |
| `AI_SUMMARY_API_KEY` | Secret bearer credential | empty |
| `AI_SUMMARY_TIMEOUT_SECONDS` | Request timeout, from 1 to 60 seconds | `12` |
| `AI_SUMMARY_SAFETY_MODE` | Must remain `strict`; other values disable provider calls | `strict` |
| `PACS_URL` | Optional Orthanc status-check URL | `http://localhost:8042` |

Restart the API after changing `.env`. Remote providers must use HTTPS; plain HTTP is accepted only for a local model running on `localhost` or loopback. The workbench shows whether the summary is in deterministic demo mode or configured provider mode. Provider timeouts, refusals, malformed structured output, or out-of-scope content are surfaced in the workflow; the deterministic summary is shown as a flagged fallback. `/api/ai/status` reports the active mode without revealing the key. An OpenAI-compatible endpoint may process request content under its own terms, so only this demo's synthetic data should ever be sent. Strict output formatting and input allowlisting are safety measures, not a clinical validation or a guarantee against model failures.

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
- The four intake/privacy/quality/priority agent steps are deterministic workflow demonstrations. The optional generative summary may paraphrase only allowlisted synthetic workflow metadata; it must not interpret images, infer disease, provide a diagnosis, or suggest treatment.
- The privacy step checks a limited set of DICOM identity fields in the synthetic study; it is not a validated de-identification service.
- Image-quality checks are simple metadata/pixel rules, not a validated quality model.
- The monitoring cohort and values are fixed synthetic examples, not measured clinical performance, model accuracy, or evidence of fitness for clinical use.
- Human review is required. Do not use this software for clinical decisions or enter real PHI.

## Skills demonstrated

Python, FastAPI, typed API contracts, DICOM parsing with pydicom, grayscale pixel rendering, React, TypeScript, responsive product UI, REST integration, deterministic agent orchestration, event provenance, human-in-the-loop review, synthetic evaluation design, automated tests, and containerized PACS/database architecture.
