# Arabic Intent Classification

Intent classification of Modern Standard Arabic questions using a locally-run
Large Language Model, evaluated on the **AAFAQ** Arabic question dataset.

This project benchmarks **Qwen3-0.6B** under **zero-shot** and **few-shot**
prompting on a 14-class Arabic question-intent task, and ships a companion
FastAPI + React web platform for interactive analysis. The project is
**experimental**: the current configuration performs poorly and the intent
labels are **provisional**.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Project Objectives](#project-objectives)
- [Repository Structure](#repository-structure)
- [Dataset](#dataset)
- [Intent Classification](#intent-classification)
- [Model Architecture](#model-architecture)
- [Experimental Approaches](#experimental-approaches)
- [Evaluation Pipeline](#evaluation-pipeline)
- [Experimental Results](#experimental-results)
- [Development Challenges and Problems](#development-challenges-and-problems)
- [Solutions and Improvements](#solutions-and-improvements)
- [Current Project Status](#current-project-status)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Installation and Usage](#installation-and-usage)
- [Interactive Web Platform](#interactive-web-platform)
- [Technologies Used](#technologies-used)
- [Acknowledgments and References](#acknowledgments-and-references)

---

## Project Overview

Understanding *what a user is actually asking* is a prerequisite for any Arabic
question-answering, search, tutoring, or assistant system. Arabic adds
difficulty through its morphology, optional diacritics, and the way the same
interrogative word can signal very different goals (a `كيف` question can be a
request for a mechanism, an opinion, a suggestion, or a factual lookup).

This project explores whether a small, locally-runnable causal LLM can assign an
Arabic question to one of 14 intent classes drawn from the AAFAQ framework,
comparing two prompting strategies under a fixed, reproducible evaluation. It
also includes a web dashboard for inspecting predictions, experiments,
confusion matrices and history.

## Project Objectives

- Classify Arabic questions into 14 intent categories.
- Evaluate an LLM (Qwen3-0.6B) on this task using a **fixed** train/test split.
- Compare **zero-shot** and **few-shot** prompting under identical conditions.
- Report a full metric suite (accuracy, macro/weighted precision–recall–F1,
  per-class metrics, confusion matrices) rather than a single headline number.
- Document honestly where the approach fails and what remains unverified.

## Repository Structure

```
.
├── dataset/
│   ├── raw/aafaq_dataset.arrow            # original AAFAQ records (5,009 rows, 19 columns)
│   ├── processed/aafaq_clean.csv          # cleaned questions (4,640 rows)
│   ├── splits/aafaq_split.csv             # fixed train/test split (3,712 / 928)
│   ├── examples/few_shot_examples.json    # 28 few-shot demonstrations (2 per class, train-only)
│   └── mappings/intent_mapping_provisional.json  # 14 provisional intent labels
├── src/
│   ├── model_engine.py                   # Qwen3-0.6B loading, prompting, generation, JSON parsing
│   └── evaluate_model.py                 # evaluation loop, metrics, per-class & confusion reports
├── results/
│   ├── evaluation_metrics.json           # aggregate metrics for both methods
│   ├── zero_shot_predictions.csv
│   ├── few_shot_predictions.csv
│   ├── zero_shot_per_class_metrics.csv
│   ├── few_shot_per_class_metrics.csv
│   ├── zero_shot_confusion_matrix.csv
│   └── few_shot_confusion_matrix.csv
├── intent_mapping.json                   # earlier/unverified label variant (see note below)
├── backend/                              # FastAPI service (own 12-class demo taxonomy)
├── frontend/                             # React + TypeScript dashboard
└── README.md
```

> `intent_mapping.json` at the repository root is an **earlier, unverified**
> label variant. The mapping actually loaded by `src/model_engine.py` is
> `dataset/mappings/intent_mapping_provisional.json`. The two disagree on
> several names (see [Intent Classification](#intent-classification)).

## Dataset

**AAFAQ** (Arabic Analytical Framework for Advanced Questions) is an open-domain
benchmark of Modern Standard Arabic questions annotated across multiple
linguistic and cognitive dimensions.

| Property | Value |
| --- | --- |
| Original dataset size | **5,009** questions |
| Cleaned dataset size | **4,640** questions |
| Training samples | **3,712** |
| Testing samples | **928** |
| Intent classes | **14** |
| Columns (raw) | QuestionID, QuestionText, QuestionTool, QuestionToolType, QuestionType, List, AnswerType, Intent, CognitiveLevel, Category, ComplexityLevel, Subjectivity, TemporalContext, PurposeContext, AnswerSourceText, Answer, … |
| Columns (processed) | `sample_id`, `question`, `intent` (+ `split` in the split file) |

**Links**

- Paper: <https://www.nature.com/articles/s41597-025-05688-0>
- Dataset (Dryad): <https://datadryad.org/dataset/doi:10.5061/dryad.9w0vt4brx>
- Original repository: <https://github.com/Mohanad-Deif/AAFAQ-Dataset>

### Preprocessing and splitting (as reflected by the artifacts)

- The processed file `aafaq_clean.csv` contains **4,640 unique questions** with
  no duplicated question text, reduced from the 5,009 raw records. Comparing it
  against `dataset/raw/aafaq_dataset.arrow` shows that cleaning primarily
  removed duplicate questions. **The exact cleaning script is not included in
  this repository**, so the precise filtering criteria cannot be fully verified
  here; the counts above are what the shipped artifacts contain.
- `aafaq_split.csv` adds a `split` column with **3,712** `train` and **928**
  `test` rows (≈80/20). All 14 classes appear in the test set (see the per-class
  `support` column in `results/`), and each class contributes roughly 20% of its
  samples to the test set, i.e. the split is approximately stratified.
- The split is **fixed** and stored on disk; the evaluation reads it rather than
  re-splitting (`src/evaluate_model.py` asserts exactly 928 test samples).

## Intent Classification

The 14 intent IDs and their **provisional** labels (from
`dataset/mappings/intent_mapping_provisional.json`) are:

| ID | Provisional label | Working interpretation (Arabic) | Evidence strength |
| --- | --- | --- | --- |
| 0 | Parse | الإعراب / التحليل النحوي | Strong |
| 1 | Selection | الاختيار / نعم–لا | **Uncertain** (≈98.7% yes/no) |
| 2 | Inference | الاستنتاج | Strong (small n) |
| 3 | Suggestion | الاقتراح / الحل | Strong |
| 4 | Planning | التخطيط / الأهداف | Strong |
| 5 | Ordering | الترتيب | Strong |
| 6 | Definition | التعريف | Strong |
| 7 | Explanatory | التفسير السببي / التعليل | Strong |
| 8 | Prediction | التنبؤ | **Limited** (n = 8) |
| 9 | Calculation | الحساب | Strong |
| 10 | Opinion | الرأي / التفضيل / الافتراض | Heterogeneous |
| 11 | Explain | الشرح الوصفي | Strong |
| 12 | Informational | المعلوماتي / استرجاع المعلومة | Count-anchored |
| 13 | Comparison | المقارنة | Strong |

> **These labels are operational interpretations, not officially verified
> class names.** The original AAFAQ source inspected during this work did not
> expose human-readable names for all intent IDs in a directly usable form, and
> the Arabic label strings in the published documentation could not be fully
> recovered. Class 12 is the only class with an independent anchor (the paper
> reports 2,132 informational questions, matching class 12's original count
> exactly); even that is a count match, not an official ID-level statement.
> Classes 1, 8, and the 7/11 distinction in particular require manual review.
>
> The labels are also **inconsistent across files**: the root
> `intent_mapping.json` uses different names (e.g. `Yes_No_Question`,
> `Goals_and_Aims`, `Reasoning_and_Causation`), and the per-class result CSVs
> were generated with yet another variant (`Causal_Explanation` for 7,
> `Descriptive_Explanation` for 11). This inconsistency is itself evidence of the
> unresolved mapping question.

## Model Architecture

- **Model:** `Qwen/Qwen3-0.6B` (0.6B-parameter causal decoder), loaded locally
  from the Hugging Face cache.
- **Runtime:** PyTorch, Hugging Face Transformers (`AutoTokenizer`,
  `AutoModelForCausalLM`), CUDA when available (`device_map="auto"`,
  `float16` on GPU, `float32` on CPU), otherwise CPU.
- **Inference:** deterministic greedy decoding (`do_sample=False`), chat template
  with thinking disabled, `max_new_tokens=100`.
- **Structured output:** the model is instructed to return a single JSON object
  `{"intent": <int>, "explanation": "<Arabic>"}`.
- **Prompt construction** (`QwenArabicEngine.build_prompt`):
  1. A system-style Arabic instruction describing the task.
  2. The 14 class labels, followed by an Arabic operational **definition for
     every class** and explicit **distinction rules** (e.g. `Explanatory` vs
     `Explain` vs `Inference` vs `Suggestion`).
  3. Decision steps, including "default to Informational (12) if nothing more
     specific applies".
  4. Few-shot demonstrations (only in `few_shot` mode).
  5. The target question and the required JSON output format.
- **Output parsing** (`parse_result`): extract the first `{...}` block with a
  regex, parse it, require an integer `intent` that exists in the mapping, and
  otherwise return an invalid result (`intent = null`) that the evaluator counts
  as incorrect.

> The model is used **as-is** for inference. It was **not fine-tuned** in this
> project.

## Experimental Approaches

Two prompting strategies are compared on the same fixed test set:

1. **Zero-shot** — the prompt contains the task instructions, all 14 intent
   definitions and the distinction rules, but **no labelled examples**.
2. **Few-shot** — the same prompt plus **28 labelled demonstrations**
   (`dataset/examples/few_shot_examples.json`, 2 per class). All 28 examples are
   taken from the **training split**; this was verified programmatically (none
   belong to the test split).

They are compared to test whether in-context demonstrations improve the model's
class discrimination on this task, and to measure the cost (latency) of the
additional context.

## Evaluation Pipeline

Implemented in `src/evaluate_model.py`:

- Fixed train/test split; evaluation on the **same 928 test samples** for both
  methods (the script raises an error if the test size is not 928).
- The model is loaded **once** and reused for both methods.
- Invalid predictions are counted as incorrect (mapped to `-1`).
- Metrics: **accuracy**, **macro** precision/recall/F1, **weighted**
  precision/recall/F1, per-class precision/recall/F1/support, and **confusion
  matrices** (including an `Invalid` row/column).
- Inference time is measured per sample (`time.perf_counter`, with
  `torch.cuda.synchronize()` when CUDA is used) and aggregated.
- Outputs are persisted to `results/` (predictions, metrics, per-class tables,
  confusion matrices).

**Why Macro-F1 matters here.** The classes are severely imbalanced (class 12 has
384 of the 928 test samples; class 8 has only 2). Accuracy is dominated by the
majority classes, and a model that predicts only one class can still look
"acceptable" on accuracy. Macro-F1 averages each class equally, so it exposes
failure on the long tail. On this dataset, a model that only ever predicts the
minority class 0 scores ~0.9% accuracy but non-zero macro-recall for class 0,
while doing nothing for the other 13 classes — which is exactly the failure this
metric is designed to reveal.

## Experimental Results

Aggregate metrics (from `results/evaluation_metrics.json`, 928 test samples):

| Metric | Zero-shot | Few-shot |
| --- | ---: | ---: |
| Accuracy | **6.47%** | **1.83%** |
| Macro Precision | 13.79% | 25.06% |
| Macro Recall | 10.23% | 8.46% |
| Macro F1 | **3.31%** | **2.56%** |
| Weighted Precision | 38.55% | 56.37% |
| Weighted Recall | 6.47% | 1.83% |
| Weighted F1 | 6.81% | 1.84% |
| Invalid predictions | 3 | 9 |
| Avg inference time / sample | 1.49 s | 2.53 s |
| Total inference time | ≈1,380.45 s | ≈2,345.92 s |

**Prediction collapse (from the saved prediction files):**

- Zero-shot: 541/928 predicted class **0**, 320 predicted class 11; only
  **6 distinct** classes were ever predicted; 3 invalid.
- Few-shot: **906/928** predicted class **0**; 9 invalid; the remaining 13
  predictions were scattered across 7 other classes.

**Interpretation.**

- Both configurations perform very poorly. Few-shot is **worse** than zero-shot
  on accuracy (1.83% vs 6.47%) and on macro-F1 (2.56% vs 3.31%).
- The higher **weighted precision** in few-shot (56.37%) does **not** mean better
  classification. Weighted precision is inflated because the handful of
  non-zero predictions were often correct (precision 1.0 for classes 9, 10, 12),
  while recall for almost every class is ~0. With 906/928 predictions on a single
  class, the model has essentially no class discrimination.
- Latency increases substantially in few-shot mode (2.53 s vs 1.49 s per
  sample) because of the much longer prompt.

### Manual sanity test

A small 14-question manual check (one question per intent) was run as a
diagnostic: **1 of 14** expected classifications was correct. This is **not** a
formal benchmark (n = 14, hand-graded), but it independently indicates that the
current prompting setup is insufficient for reliable classification.

## Development Challenges and Problems

1. **Severe class imbalance.** Intent 12 has 2,132 original examples (384 in the
   test set), while Intent 8 has only 8 (2 in the test set). Rare classes give
   the model almost no signal to learn from in-context, make per-class metrics
   unstable, and let a majority-seeking model score deceptively on accuracy.

2. **Intent mapping uncertainty.** The inspected documentation did not provide
   verified human-readable names for all intent IDs, and the original Arabic
   label strings were not recoverable from the sources that were accessible. A
   **provisional** mapping was created and is used operationally. Different
   files in the project still use different label names. Until the taxonomy is
   verified, per-class results are hard to interpret and any downstream use of
   the labels is risky.

3. **Zero-shot prediction collapse.** The model concentrated its predictions on
   a small subset of classes, frequently choosing Intent 0, and several classes
   received no predictions at all.

4. **Few-shot prediction collapse.** Despite 28 demonstrations, the model
   predicted Intent 0 for **906 of 928** test samples. This indicates poor class
   discrimination: the model is not using the demonstrations to separate
   classes, it is defaulting to one label.

5. **Prompt engineering limitations.** Early prompts contained only class
   labels. Later prompts added Arabic operational definitions and explicit
   distinction rules, but a small sanity test showed the model still struggled
   to separate similar intents (e.g. Explanatory vs Explain vs Inference vs
   Suggestion).

6. **Memory and loading issues.** On Windows, model loading initially failed
   with a paging-file error (error 1455, "the paging file is too small for this
   operation"). This is an operating-system memory/page-file limitation, **not**
   a bug in the classification code. The model eventually loaded successfully
   (e.g. after freeing memory / adjusting the page file).

## Solutions and Improvements

**Implemented in this repository**

- Local execution with Qwen3-0.6B (no external API dependency for the experiments).
- Explicit device handling and CUDA acceleration when available.
- Strict JSON-output instructions and prompt-side output rules.
- JSON parsing plus validation (must be an integer, must be a known intent),
  with invalid outputs rejected and counted.
- Arabic operational definitions for all 14 intents and extra distinction rules.
- A fixed, reproducible evaluation pipeline on the stored split.
- Separate zero-shot and few-shot evaluation with identical test samples.
- Few-shot demonstrations drawn only from the training split.
- Persisting predictions, metrics, per-class tables and confusion matrices.

**Proposed, not yet implemented (see [Future Improvements](#future-improvements))**

- Verifying the official AAFAQ intent taxonomy.
- Stronger or Arabic-specialized models, encoder-based baselines, class-imbalance
  handling, and supervised fine-tuning.

## Current Project Status

- The evaluation pipeline is **implemented** and reproducible.
- Zero-shot and few-shot experiments have been **completed** on the 928-sample test set.
- The current Qwen3-0.6B configuration **performs poorly** (accuracy 6.47% /
  1.83%; macro-F1 3.31% / 2.56%) and exhibits severe prediction collapse.
- Intent mapping verification is **pending**.
- Further prompt and model experiments are needed.
- The project is **still experimental** and not ready for production use.

## Limitations

- The intent labels are provisional and not officially verified.
- Results are from a single small model with a single prompt design; they do not
  establish what larger or Arabic-specialized models would achieve.
- Class 8 has only 8 samples overall (2 in test), so its metrics are not
  statistically meaningful.
- Macro/weighted metrics are unstable for classes with near-zero predictions.
- The exact dataset-cleaning script is not included, so preprocessing is only
  documented by its artifacts.
- No confidence calibration: predictions are single greedy samples.
- The web platform's demo taxonomy (12 classes) is distinct from the 14-class
  AAFAQ experiment taxonomy and should not be conflated with it.

## Future Improvements

- Verify the official AAFAQ intent taxonomy and reconcile the label variants.
- Review all 28 few-shot examples for correctness and balance.
- Investigate label quality and class overlap (especially 7 vs 11, and class 1).
- Test simpler and more structured prompts (e.g. constrained single-token
  scoring over class names, shorter instructions).
- Evaluate stronger Arabic-capable models.
- Compare encoder-based classifiers (e.g. AraBERT-style) as baselines.
- Investigate class-imbalance handling (resampling, class weights, thresholding).
- Explore supervised fine-tuning as a future experiment.
- Perform error analysis using the saved confusion matrices.
- Report stratified per-class metrics and confidence intervals.

## Installation and Usage

### Environment

The ML pipeline was developed with:

- Python 3.11
- PyTorch (CUDA build), Transformers, Accelerate
- Pandas, NumPy, scikit-learn, PyArrow

The backend/frontend have their own dependencies (`backend/requirements.txt`,
`frontend/package.json`).

### Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch transformers accelerate pandas numpy scikit-learn pyarrow
```

The exact versions used in the development environment are listed in
[Technologies Used](#technologies-used). No root-level `requirements.txt` is
included; the ML dependencies must be installed as above.

### Running the model engine (single question)

```powershell
python -m src.model_engine
```

### Running the full evaluation

Run from the repository root so that `from src.model_engine import ...` resolves:

```powershell
python -m src.evaluate_model
```

This writes the metrics, per-class reports, confusion matrices and prediction
files to `results/`. Expect a long runtime (roughly 20–40 minutes on the
hardware used here: ~1,380 s zero-shot + ~2,346 s few-shot).

### Web platform

```powershell
# Backend
cd backend
pip install -r requirements.txt
copy .env.example .env   # then edit values
uvicorn app.main:app --reload --port 8000

# Frontend
cd frontend
npm install
copy .env.example .env   # set VITE_API_BASE_URL=http://localhost:8000
npm run dev
```

## Interactive Web Platform

The repository also contains a full-stack dashboard:

- **`backend/`** — FastAPI service with prediction, history, experiments and
  analytics endpoints, SQLAlchemy persistence, and a provider-agnostic
  OpenAI-compatible LLM client. It uses its **own 12-class demonstration
  taxonomy** (`app/data/taxonomy.py`) and is independent of the 14-class AAFAQ
  experiments. See `backend/README.md`.
- **`frontend/`** — React + TypeScript + Vite dashboard (Arabic-first RTL with
  English translation, dark/light themes) for the playground, model comparison,
  history, experiments and analytics. See `frontend/README.md`.

The web platform is an inspection/demo tool; the reported experimental results
in this README come from `src/evaluate_model.py`, not from the web backend.

## Technologies Used

| Area | Technology |
| --- | --- |
| Language | Python 3.11.9 |
| Deep learning | PyTorch 2.14.1+cu126 |
| Model / NLP | Hugging Face Transformers 5.27.1, Accelerate 1.16.0 |
| Model | Qwen3-0.6B (`Qwen/Qwen3-0.6B`) |
| GPU | CUDA (1 device available in the development environment) |
| Data | Pandas 3.1.1, NumPy 2.4.6, PyArrow 26.0.1 |
| Metrics | scikit-learn 1.9.1 |
| Dataset | AAFAQ |
| Web backend | FastAPI, Uvicorn, Pydantic, SQLAlchemy |
| Web frontend | React, TypeScript, Vite, Tailwind CSS, TanStack Query, Recharts |

## Acknowledgments and References

This project uses the **AAFAQ** dataset and framework. All credit for the
dataset and taxonomy belongs to its authors.

- Paper: Essam, M., Deif, M., Algamdi, S. A., & Elgohary, R. *A Benchmark Arabic
  Dataset for Arabic Question Classification using AAFAQ Framework.*
  Scientific Data 12:1444 (2025). <https://doi.org/10.1038/s41597-025-05688-0>
- Dataset: <https://datadryad.org/dataset/doi:10.5061/dryad.9w0vt4brx>
- Original repository: <https://github.com/Mohanad-Deif/AAFAQ-Dataset>
