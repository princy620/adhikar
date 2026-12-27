# Adhikar

**RTI filing agent:** a plain-language question becomes a print-ready Right to Information (RTI) application, and a 30-day reply clock starts.

Built for **Gemini 4 Sprints — Open Innovation / AI for India**.

> **Disclaimer:** Adhikar does not provide legal advice or predict application outcomes. Citizens review and confirm every draft before printing and posting.

---

## Overview

1. A citizen describes what information they need in plain language.
2. The agent identifies the relevant public authority from the curated directory, checks the statutory format and timelines from the RTI Act, 2005, and drafts a structured RTI application addressed to the Public Information Officer (PIO).
3. A deterministic verifier ensures every section number, fee reference, and deadline comes directly from retrieved RTI Act text.
4. Once confirmed, the citizen exports a print-ready PDF (`window.print()`), and a 30-day deadline record is tracked in Firestore.
5. After day 30 without a recorded reply, a scheduled check triggers a first-appeal draft citing the original application.

**Design Rule:** The LLM writes and reasons; the verifier and the database decide what is true. Nothing shown to a citizen carries a section number, fee, or deadline that was not copied from a retrieved corpus chunk.

---

## Current Repository Structure

```text
ADHIKAR_PROJECT/
├── data/
│   ├── authorities.json       # Curated directory of public authorities & PIO addresses
│   └── rti_sections.jsonl     # RTI Act, 2005 sections (Sections 6, 7, 19)
├── make_corpus.py             # Generates data/rti_sections.jsonl
├── tool.py                    # Gemini function-calling prototype (identify_authority, check_format, draft_application)
├── requirements.txt           # Python dependencies
└── README.md
```

---

## Quickstart

### Prerequisites

- Python 3.12+
- A Gemini API key (`GEMINI_API_KEY`)

### Setup

```bash
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

Set your Gemini API key:

```powershell
# PowerShell
$env:GEMINI_API_KEY="your-api-key"
```

```bash
# Bash
export GEMINI_API_KEY="your-api-key"
```

### Run the Agent Prototype

```bash
python tool.py
```

To regenerate `data/rti_sections.jsonl` from `make_corpus.py`:

```bash
python make_corpus.py
```

---

## Architecture & Planned Stack

| Layer | Choice | Purpose |
|---|---|---|
| **Model** | Gemini API (`gemini-2.5-flash` / latest Flash) | Function calling + structured output |
| **Backend** | Python 3.12 + FastAPI | API endpoints (`/ask`, `/confirm/{id}`, `/application/{id}`, `/cron/deadlines`) |
| **State** | Firestore (Native mode) | Persists applications, `filed_on`, and `appeal_due` (`filed_on + 30 days`) |
| **Knowledge Base** | `data/rti_sections.jsonl` + `data/authorities.json` | Grounded RTI Act text & PIO directory |
| **Frontend** | Single HTML page + vanilla JS | Ask → Review → Track flow + A4 print stylesheet |
| **Scheduler** | Cloud Scheduler → `/cron/deadlines` | Daily check for day-30 first-appeal drafting |
| **Hosting** | Cloud Run (`asia-south1`) | Public HTTPS service |

### Agent Tools

- `identify_authority` — Matches the citizen's question to candidate public authorities and PIO addresses.
- `check_format` — Reads reply period, urgent (48-hour life/liberty) period, required fields, and Section 7(1) citation from `rti_sections.jsonl`.
- `draft_application` — Produces the structured RTI application addressed to the PIO with Section 6(1) citation.
- `draft_first_appeal` *(planned)* — Drafts a first appeal under Section 19 when `appeal_due` passes with no reply.

---

## Cloud Run Deployment (Planned)

```bash
gcloud run deploy adhikar \
  --source . \
  --region asia-south1 \
  --allow-unauthenticated \
  --min-instances=1 \
  --set-env-vars GEMINI_API_KEY=...,CRON_SECRET=...
```
