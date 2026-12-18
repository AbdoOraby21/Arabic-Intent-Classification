# Arabic Intent AI — Frontend

**تحليل النوايا للأسئلة العربية** · A premium AI dashboard for analyzing Arabic questions and predicting their intent with large language models.

Built with React, TypeScript, Vite, Tailwind CSS, Framer Motion, React Router, TanStack Query, Recharts and Lucide icons.

---

## Features

| Page | What it does |
| --- | --- |
| **Dashboard** (`/`) | Total analyzed questions, most common intent, intent distribution chart, recent activity and model performance overview — all from the analytics API, with loading / empty / error states. |
| **AI Playground** (`/playground`) | Large RTL Arabic input with character counter, zero-shot / few-shot selector, analyze action with an animated loading state, predicted intent, confidence (only when the backend supplies it), explanation, model name, processing time and copy-to-clipboard. |
| **Model Comparison** (`/comparison`) | Side-by-side zero-shot vs few-shot comparison: accuracy, macro precision, macro recall, macro F1, weighted F1, bar chart, confusion matrices, per-class tables and experiment metadata. |
| **Prediction History** (`/history`) | Searchable, filterable (intent + method), paginated history with a details dialog. |
| **Experiments** (`/experiments`) | Experiment cards with status, dataset size, model identifier and key evaluation results. |
| **Experiment details** (`/experiments/:id`) | Full evaluation report: overview, metrics, confusion matrix, per-class performance and metadata. |
| **Settings** (`/settings`) | Language (Arabic RTL / English LTR), theme (dark / light) and live backend connection status. |

The interface is **Arabic-first (RTL)** with a complete English (LTR) translation, and supports both a dark navy theme (default) and a light theme. Preferences persist in `localStorage`.

---

## Getting started

### Requirements

- Node.js 20+ (developed on Node 24)
- npm 10+
- A running Arabic Intent AI backend (see [Backend contract](#backend-contract))

### Install & run

```bash
cd frontend
npm install
cp .env.example .env      # then edit VITE_API_BASE_URL
npm run dev
```

The dev server runs at <http://localhost:5173>.

### Scripts

```bash
npm run dev        # start the Vite dev server
npm run typecheck  # TypeScript strict type-check
npm run build      # type-check + production build into dist/
npm run preview    # serve the production build locally
```

### Environment

| Variable | Required | Description |
| --- | --- | --- |
| `VITE_API_BASE_URL` | Yes | Base URL of the backend, without a trailing slash, e.g. `http://localhost:8000`. Read at build/dev time by Vite. |

If the variable is missing, the app clearly reports that the backend is not configured instead of showing fake data.

---

## Backend contract

All requests go through one typed client (`src/services/api.ts`) using `VITE_API_BASE_URL`.

### Endpoints used

| Method | Path | Used by |
| --- | --- | --- |
| `POST` | `/api/v1/predict` | Playground |
| `GET` | `/api/v1/history` | History, Dashboard recent activity |
| `GET` | `/api/v1/analytics` | Dashboard |
| `GET` | `/api/v1/experiments` | Experiments, Comparison, connection status |
| `GET` | `/api/v1/experiments/{id}` | Experiment details, Comparison |

### Request sent to `/predict`

```json
{ "text": "ما هي مواعيد العمل يوم الجمعة؟", "method": "zero_shot" }
```

`method` is either `zero_shot` or `few_shot`.

### Response schemas (assumed)

The backend schema was not provided, so responses are normalized defensively in
`src/services/normalize.ts`. The following canonical shapes are supported, plus common aliases:

```ts
// POST /predict
{ intent: string, confidence?: number, explanation?: string, model?: string, processing_time_ms?: number }

// GET /history  (or a bare array, or { results: [...] })
{ items: [{ id, question, intent, method, confidence?, model?, created_at }], total?: number }

// GET /analytics
{
  total_analyzed: number,
  intent_distribution: [{ intent: string, count: number }],
  model_performance: { accuracy, macro_precision, macro_recall, macro_f1, weighted_f1 },
  recent_activity?: [...]
}

// GET /experiments (or a bare array)
{ experiments: [{
  id, name, method, model, dataset_size, status,
  metrics: { accuracy, macro_precision, macro_recall, macro_f1, weighted_f1 },
  confusion_matrix?: { labels: string[], matrix: number[][] } | number[][],
  per_class?: [...], created_at, metadata?: {...}
}] }
```

Aliases tolerated include `predicted_intent` / `label` for the intent, `question` for the text,
`timestamp` / `createdAt` for dates, snake_case and camelCase metric names, a bare
`confusion_matrix` array paired with a `labels`/`classes` field, and sklearn-style
`classification_report` objects (`"macro avg"`, `"weighted avg"`, per-class keys).
Percentages supplied as `0–100` are normalized to `0–1`.

**Confidence is optional.** If the backend does not return it, the UI omits it entirely rather than
inventing a value. The same applies to explanations, model names and processing time (shown as
"not provided by the backend" when missing).

Processing time is read from `processing_time_ms` (or `*_ms` fields). A generic
`processing_time` smaller than 60 is treated as seconds; otherwise it is treated as milliseconds.

---

## Architecture

```
frontend/
├── src/
│   ├── components/      # reusable UI (Button, Card, Badge, Modal, charts, layout…)
│   ├── pages/           # one component per route
│   ├── layouts/         # AppLayout (sidebar + topbar + outlet)
│   ├── hooks/           # TanStack Query hooks (useApi.ts)
│   ├── services/        # API client, response normalizers, error types
│   ├── types/           # typed API models
│   ├── contexts/        # language, theme and toast providers
│   ├── i18n/            # Arabic + English translation dictionary
│   ├── utils/           # formatting, colors, metric definitions
│   ├── App.tsx          # providers + routes (pages are code-split)
│   └── main.tsx
├── public/
├── .env.example
├── package.json
└── README.md
```

Key decisions:

- **TanStack Query** owns all server state (caching, retries, invalidation after a prediction).
- **Route-level code splitting** via `React.lazy` keeps each page in its own chunk.
- **Normalization at the boundary**: pages consume clean typed models; raw backend variability
  stays in `services/normalize.ts`.
- **Direction-aware styling**: logical CSS properties (`ms-`, `pe-`, `start-`, `end-`) so the same
  markup mirrors correctly for RTL and LTR.
- **Error handling**: typed `ApiError` codes (`config`, `network`, `timeout`, `http`, `invalid`)
  map to human-readable, translated states; a top-level error boundary catches render failures,
  and toast notifications confirm prediction/copy outcomes.

---

## Deployment

`npm run build` outputs a static SPA in `dist/`. Serve it from any static host with an
**SPA fallback** (rewrite all unknown paths to `index.html`) so deep links such as
`/experiments/exp-zero-001` work. Set `VITE_API_BASE_URL` in the environment (or `.env`) before
building, and make sure the backend enables CORS for the frontend origin.

---

## Notes

- No predictions or analytics are generated on the client: every number and label comes from the
  backend, and connection failures are surfaced explicitly.
- The app was verified with a strict TypeScript build and a headless-browser end-to-end check
  (navigation, data rendering in Arabic RTL, English LTR + light theme, and a full
  type → analyze → result interaction against a local API stub).
