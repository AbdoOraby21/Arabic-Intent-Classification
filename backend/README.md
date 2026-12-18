# Arabic Intent AI — Backend

Backend for **Arabic Intent AI**, a platform that classifies Modern Standard
Arabic questions into intent categories using a pretrained Large Language
Model with **Zero-shot** and **Few-shot** prompting. It stores predictions and
experiments, computes real evaluation metrics, and exposes database-backed
analytics.

Only real model output is ever returned. If no LLM provider is configured the
API responds with **HTTP 503** instead of inventing an answer.

---

## Features

- **Prediction API** with zero-shot and few-shot prompting strategies.
- **Provider abstraction** (OpenAI-compatible chat completions) so a different
  model backend can be plugged in without changing the API.
- **Experiments**: dataset-based evaluation (inline samples or dataset files in
  `.jsonl`, `.json`, `.csv`), with persisted metadata and metrics.
- **Evaluation metrics**: accuracy, macro precision/recall/F1, weighted F1,
  confusion matrix and per-class metrics.
- **History**: stored predictions with search, filters and pagination.
- **Analytics**: totals, intent distribution, method statistics, recent
  activity and experiment comparison, all computed from the database.
- Input validation, structured logging, CORS, optional API-key protection and
  Swagger documentation.

---

## Architecture

```
backend/
├── app/
│   ├── main.py                 # FastAPI app factory, CORS, error handlers, lifespan
│   ├── api/
│   │   ├── __init__.py         # aggregated /api/v1 router
│   │   ├── deps.py             # shared dependencies (db, settings, LLM, taxonomy)
│   │   ├── prediction.py      # POST /predict
│   │   ├── history.py         # /history endpoints
│   │   ├── experiments.py     # /experiments endpoints
│   │   └── analytics.py       # /analytics endpoints
│   ├── core/
│   │   ├── config.py          # environment-based settings
│   │   └── security.py        # optional X-API-Key protection
│   ├── data/
│   │   ├── taxonomy.py        # intent taxonomy (12 classes)
│   │   └── few_shot_examples.py
│   ├── database/
│   │   ├── connection.py      # engine, session, Base, get_db
│   │   └── models.py          # Prediction, Experiment, ExperimentMetric
│   ├── schemas/               # Pydantic request/response models
│   ├── services/
│   │   ├── llm_service.py     # provider protocol + registry + output parsing
│   │   ├── zero_shot.py
│   │   ├── few_shot.py
│   │   ├── evaluation.py
│   │   ├── prediction_service.py
│   │   ├── experiment_service.py
│   │   ├── history_service.py
│   │   └── analytics_service.py
│   └── utils/                 # logging, Arabic text normalisation, time helpers
├── data/sample_eval.jsonl     # small illustrative labelled dataset
├── tests/
├── requirements.txt
├── .env.example
└── README.md
```

Design notes:

- Routers stay thin; business logic lives in `services/`.
- `LLMService` wraps a `LLMProvider` protocol. Providers register themselves in
  a registry (`register_provider`), so new backends are additive.
- SQLAlchemy 2.0 ORM models work on both SQLite and PostgreSQL.

---

## Requirements

- Python 3.11+
- A reachable LLM endpoint (OpenAI-compatible) for real predictions
- SQLite (default, no setup) or PostgreSQL

---

## Setup

```bash
cd backend
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
```

Create your local configuration:

```bash
cp .env.example .env      # Windows: copy .env.example .env
```

Then edit `.env` and provide at least:

```dotenv
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini
LLM_API_KEY=sk-...            # keep private, never commit
```

`LLM_API_KEY` is only sent to the LLM provider. It is never returned by the API
or written to logs.

### Running

```bash
uvicorn app.main:app --reload --port 8000
```

- Swagger UI: <http://localhost:8000/docs>
- OpenAPI schema: <http://localhost:8000/openapi.json>
- Health check: <http://localhost:8000/health>

Database tables are created automatically on startup (no migration tool is
included).

---

## Configuration

All settings are environment variables (or entries in `.env`). See
`.env.example` for the full list.

| Variable | Default | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | `sqlite:///./arabic_intent.db` | SQLAlchemy URL (SQLite or PostgreSQL) |
| `CORS_ORIGINS` | `http://localhost:3000,http://localhost:5173` | Comma-separated allowed origins |
| `API_KEY` | empty | If set, required in the `X-API-Key` header on `/api/v1/*` |
| `LLM_PROVIDER` | `openai_compatible` | Registered provider name |
| `LLM_BASE_URL` | empty | Chat-completions base URL |
| `LLM_MODEL` | empty | Model identifier |
| `LLM_API_KEY` | empty | Provider API key (optional for local servers) |
| `LLM_TEMPERATURE` | `0.0` | Sampling temperature |
| `LLM_MAX_TOKENS` | `300` | Max tokens per completion |
| `LLM_TIMEOUT_SECONDS` | `60` | Provider request timeout |
| `LLM_SAMPLES` | `1` | Samples per prediction (`>1` enables confidence) |
| `FEW_SHOT_K` | `4` | Few-shot examples injected per prompt |
| `DATASET_DIR` | `data` | Base directory for `dataset_path` in experiments |
| `LOG_LEVEL` | `INFO` | Logging level |

### Supported LLM backends

The `openai_compatible` provider works with any server exposing
`POST {LLM_BASE_URL}/chat/completions`:

- OpenAI (`https://api.openai.com/v1`)
- Hugging Face Text Generation Inference (TGI) endpoints
- vLLM
- Ollama (`http://localhost:11434/v1`)

To add a different backend, implement the `LLMProvider` protocol in
`app/services/llm_service.py` and register it with `register_provider(...)`.

---

## Intent taxonomy

The 12 classes are defined in `app/data/taxonomy.py`:

`definition` (تعريف), `explanation` (شرح), `comparison` (مقارنة), `cause` (سبب),
`procedure` (إجراء), `example` (مثال), `fact` (حقيقة), `opinion` (رأي),
`math` (رياضيات), `code` (برمجة), `translation` (ترجمة), `other` (أخرى).

---

## Classification and confidence

Both methods ask the model for a single JSON object:

```json
{"intent": "fact", "explanation": "السؤال يطلب معلومة واقعية محددة."}
```

- **Zero-shot** provides the taxonomy only.
- **Few-shot** additionally injects `FEW_SHOT_K` examples chosen by lexical
  similarity (Arabic-normalised token Jaccard) with intent diversity.

The output is strictly validated: unknown intent codes, missing fields or
non-JSON answers raise an error (HTTP 502) instead of being guessed.

**Confidence** is only returned when it is genuinely measurable. With
`LLM_SAMPLES=1` the field is `null`, because a single generation does not
provide a calibrated probability. With `LLM_SAMPLES >= 2` the prompt is sampled
multiple times (temperature at least 0.7) and the agreement ratio of the
majority intent is returned as `confidence` with
`confidence_method = "self_consistency"`.

---

## API reference

Base path: `/api/v1` (the health check lives at the server root: `GET /health`).
All endpoints are documented interactively in Swagger.

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/api/v1/predict` | Classify one Arabic question |
| `GET` | `/api/v1/history` | List/search/filter predictions (paginated) |
| `GET` | `/api/v1/history/{id}` | Fetch one prediction |
| `DELETE` | `/api/v1/history/{id}` | Delete one prediction |
| `POST` | `/api/v1/experiments/run` | Run a zero-shot or few-shot evaluation |
| `GET` | `/api/v1/experiments` | List experiments |
| `GET` | `/api/v1/experiments/{id}` | Get an experiment with metrics |
| `DELETE` | `/api/v1/experiments/{id}` | Delete an experiment |
| `GET` | `/api/v1/analytics/overview` | Aggregated statistics |
| `GET` | `/api/v1/analytics/intents` | Intent distribution |
| `GET` | `/api/v1/analytics/methods` | Per-method counts and averages |
| `GET` | `/api/v1/analytics/activity?days=7` | Daily prediction activity |
| `GET` | `/api/v1/analytics/experiments` | Latest completed experiments comparison |

### `POST /api/v1/predict`

Request:

```json
{"question": "ما عاصمة المملكة المغربية؟", "method": "zero_shot"}
```

`method` is `zero_shot` (default) or `few_shot`. Response `200`:

```json
{
  "id": 1,
  "question": "ما عاصمة المملكة المغربية؟",
  "predicted_intent": "fact",
  "intent_label_ar": "حقيقة",
  "confidence": null,
  "confidence_method": null,
  "explanation_ar": "السؤال يطلب معلومة واقعية محددة عن عاصمة دولة.",
  "processing_time_ms": 812.4,
  "model_id": "gpt-4o-mini",
  "method": "zero_shot",
  "created_at": "2026-01-01T10:00:00"
}
```

Every successful prediction is stored in history.

Errors:

- `422` invalid payload (empty question, unknown method, question > 2000 chars)
- `502` provider failure or unparsable/invalid model output
- `503` no LLM provider configured on the server
- `401` missing/invalid `X-API-Key` when `API_KEY` is set

503 example:

```json
{"detail": "The LLM provider is not configured. Set LLM_BASE_URL and LLM_MODEL (and LLM_API_KEY when the provider requires authentication)."}
```

### `GET /api/v1/history`

Query parameters: `page` (≥1, default 1), `page_size` (1–100, default 20),
`q` (substring search), `intent`, `method`, `min_confidence` (0–1),
`date_from`, `date_to` (ISO datetimes, inclusive, UTC).

Response:

```json
{
  "items": [
    {
      "id": 1, "question": "...", "predicted_intent": "fact",
      "intent_label_ar": "حقيقة", "confidence": null,
      "confidence_method": null, "explanation_ar": "...",
      "method": "zero_shot", "model_id": "gpt-4o-mini",
      "processing_time_ms": 812.4, "experiment_id": null,
      "created_at": "2026-01-01T10:00:00"
    }
  ],
  "total": 1, "page": 1, "page_size": 20, "pages": 1
}
```

`400` is returned when `date_from > date_to`.

### `POST /api/v1/experiments/run`

Request (one of `samples` or `dataset_path` is required):

```json
{
  "name": "zero-shot baseline",
  "method": "zero_shot",
  "dataset_path": "sample_eval.jsonl",
  "limit": 24,
  "save_predictions": false
}
```

Inline samples:

```json
{
  "method": "few_shot",
  "samples": [{"question": "ما هو النحو؟", "intent": "definition"}]
}
```

`dataset_path` is resolved inside `DATASET_DIR`; paths escaping that directory
are rejected. Supported formats:

- `.jsonl`: one `{"question": "...", "intent": "..."}` per line
- `.json`: a list of samples, or `{"samples": [...]}`
- `.csv`: columns `question,intent`

Response `200` (abridged):

```json
{
  "id": 1,
  "name": "zero-shot baseline",
  "method": "zero_shot",
  "dataset_name": "sample_eval.jsonl",
  "dataset_size": 24,
  "model_id": "gpt-4o-mini",
  "status": "completed",
  "error_message": null,
  "duration_ms": 20123.5,
  "created_at": "...",
  "completed_at": "...",
  "metrics": {
    "accuracy": 0.75,
    "macro_precision": 0.76,
    "macro_recall": 0.74,
    "macro_f1": 0.75,
    "weighted_f1": 0.75,
    "n_samples": 24,
    "labels": ["cause", "code", "..."],
    "confusion_matrix": {"fact": {"fact": 2, "other": 0}},
    "per_class": {"fact": {"precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 2}}
  }
}
```

The numbers above are placeholders illustrating the shape only; real values are
computed from the model's actual predictions. If the LLM fails mid-run the
experiment is stored with `status: "failed"` and the error message, and the API
returns `502`.

`data/sample_eval.jsonl` contains 24 illustrative labelled questions (2 per
intent). It is a sample dataset, not a benchmark result; replace it with your
own corpus.

### Evaluation metric definitions

- **Accuracy**: correct predictions / total samples.
- **Per-class precision/recall/F1**: standard definitions; undefined ratios are
  `0.0` (`zero_division=0`).
- **Macro averages**: unweighted mean over all labels in the union of gold and
  predicted labels.
- **Weighted F1**: per-class F1 weighted by gold support.
- **Confusion matrix**: `matrix[gold][predicted]`, rows are gold labels.

### Analytics

`GET /api/v1/analytics/overview` returns (abridged example):

```json
{
  "total_predictions": 3,
  "predictions_last_7_days": 3,
  "total_experiments": 1,
  "completed_experiments": 1,
  "avg_processing_time_ms": 20.0,
  "avg_confidence": 0.5,
  "intent_distribution": [{"intent": "fact", "label_ar": "حقيقة", "count": 2}],
  "method_distribution": [
    {"method": "few_shot", "count": 1,
     "avg_processing_time_ms": 20.0, "avg_confidence": 0.5},
    {"method": "zero_shot", "count": 2,
     "avg_processing_time_ms": 20.0, "avg_confidence": null}
  ],
  "activity": [{"date": "2026-01-01", "count": 3}]
}
```

All values come from stored rows. Averages over confidence ignore predictions
with `confidence = null`.

---

## Tests

```bash
cd backend
python -m pytest
```

The suite covers evaluation metrics, output parsing, prompt building, example
selection, self-consistency confidence, API validation, 503/502 error paths,
history search/filter/pagination, analytics aggregation and experiment runs
with inline and file datasets.

**Actual result of the last run in this repository:**

```
53 passed
```

---

## Limitations

- Experiments run synchronously inside the request; very large datasets should
  be split with `limit` or moved to a background worker.
- No authentication beyond the optional static API key.
- No schema migration tool: tables are created at startup.
- Confidence is only available through self-consistency sampling; log-probability
  based confidence would require a provider that exposes token logprobs.
