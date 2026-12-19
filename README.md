# Arabic Question Intent Classification (AAFAQ)

Classify an Arabic question into one of **14 intents** using a pretrained LLM
with **zero-shot / few-shot prompting only** (no fine-tuning, no Ollama), and
compare it with a classical TF-IDF + Linear SVC baseline. Includes a FastAPI +
React dashboard (`backend/`, `frontend/`).

## Intents (single source of truth: `dataset/mappings/intent_mapping.json`)
معلوماتي، تفسير، شرح، رأي، اقتراح، مقارنة، اختيار، حساب، تعريف، تخطيط، إعراب، ترتيب، استدلال، تنبؤ

> Labels are stored as **Arabic names** everywhere. Numeric ids are derived only
> at encoding time. The raw AAFAQ file uses a *different* id order than
> `intent_mapping.json`; never copy ids between them (`src/build_dataset.py`
> converts raw ids to names once).

## Data pipeline (run in this order)
```bash
python -m src.build_dataset            # raw .arrow -> dataset/processed/aafaq_clean.csv (4,640 rows)
python -m src.apply_review_decisions   # 36 approved label fixes -> aafaq_clean_reviewed.csv
python -m src.split_dataset            # grouped + stratified train/validation/test (3314/663/663)
python -m src.find_label_conflicts     # report only: inconsistent labels for manual review
python -m pytest tests -q              # integrity + leakage + scoring checks
```
* Cleaning: 364 exact duplicates and 5 conflicting duplicate groups removed (5,009 -> 4,640).
* The split is **grouped**: questions identical after removing diacritics/punctuation never cross splits.
* `.gitignore` no longer hides `dataset/splits`, `dataset/processed`, `dataset/reports`, `results`.

## Method (`src/intent_classifier.py`, `src/scoring.py`)
1. **Rank classification** — the model is not asked to write JSON with a numeric
   id. We score the log-probability of each of the 14 label names after the
   prompt and take the argmax. No invalid outputs, no id-0 bias.
2. **Form-aware few-shot retrieval** — the k nearest *training* questions
   (word TF-IDF with the opening words up-weighted) are shown as examples.
   Intent in AAFAQ follows the question's *form* (opening word/verb), so the
   retriever matches on form, not topic.
3. Short labelling-convention guide in the system prompt (`GUIDE`).

## Run
```bash
python -m src.train_baseline                                   # classical baseline
python -m src.evaluate_llm --mode zero_shot --limit 100        # smoke test
python -m src.evaluate_llm --mode retrieval --k 8              # validation, full
python -m src.evaluate_llm --mode retrieval --split test --final   # ONCE, at the end
```
Change only one thing per experiment (model first, then prompt), keep the same validation set.

## Results
Verified on the rebuilt grouped split (validation, 663 questions, no LLM needed):

| Method | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| TF-IDF + Linear SVC (`src.train_baseline`, best config) | 93.8% | 86.5% |
| Opening-word majority rule (one feature) | 82.7% | 61.1% |
| 8-nearest-neighbour vote (retrieval used for few-shot) | 86.9% | 81.2% |

LLM results (Qwen3-0.6B / 1.7B, rank classification) must be produced with
`src.evaluate_llm` on a GPU machine and added here. Older generation-based runs
(Prompt V1/V2, and the 6.5% / 1.8% runs) are kept in
`results/legacy_provisional_mapping/` and `docs/legacy_experiments_readme.md`;
they used a scrambled id mapping and JSON generation and should not be compared
with the numbers above.

## Known data issues (see `dataset/reports/`)
* `label_conflicts.csv`: opening patterns split between intents, e.g. 73 "رتب…"
  questions labelled معلوماتي vs 33 ترتيب; 41 "اعرب…" labelled إعراب vs 94 رأي
  (those are "أعرب عن رأيك", i.e. correct). Needs a manual decision, nothing is auto-changed.
* `data_quality_notes.csv`: calculation questions without data, statements without a question form.
* Classes are very imbalanced (تنبؤ = 8 rows), so use macro-F1.
* The test split was used in earlier exploratory comparisons; for a clean final
  number, create a fresh holdout or state this explicitly.
