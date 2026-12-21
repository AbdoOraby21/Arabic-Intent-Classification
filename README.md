# Arabic Question Intent Classification

Classifying Modern Standard Arabic questions into 14 intents — تفسير, شرح, معلوماتي, رأي, مقارنة, تعريف, اقتراح, اختيار, حساب, تخطيط, ترتيب, إعراب, استدلال, تنبؤ — on the AAFAQ question set.

The project is both a study in how far simple methods get on Arabic question classification and a working application around the best of them.

## The model

The trained classifier is fully offline and uses no pretrained model:

1. **Arabic normalisation and light rule-based stemming** (`src/nlp_utils.py`) — diacritic and tatweel removal, alef/ya/ta-marbuta unification, stopword handling, plus structural cue tokens that mark question openings (هل, لماذا, كيف, قارن …).
2. **TF-IDF features** — word n-grams, character n-grams and the structural tokens, concatenated.
3. **Multinomial logistic regression** with balanced class weights.

The same module keeps a TF-IDF cosine retrieval index, which supplies the nearest reference questions shown with a prediction and the support set for the few-shot prompt builder.

## Baselines it is measured against

`src/baselines.py` implements the comparison systems in one place:

| System | What it is |
| --- | --- |
| Zero-shot v1 | Original particle rules: first question particle maps to an intent |
| Zero-shot v2 | Improved hand-written rules, no training and no examples |
| Curated few-shot kNN | kNN over the 115 curated examples in `few_shot_examples_v3.json` only |
| Few-shot kNN v2 | kNN (K=15) over the whole leak-free reference set in the richer feature space |
| RAG v1 | Original split-based retrieval voting, kept for comparison |

## Results

From `evaluation_summary.txt`: 5,009 questions, 14 intents, a stratified 1,500-question test set (seed 42), and a leak-free reference set after removing 190 rows that duplicated test text.

| System | Accuracy | Macro-F1 | Weighted-F1 |
| --- | --- | --- | --- |
| Zero-shot v1 (particle rules) | 71.07% | 0.5167 | 0.6701 |
| Zero-shot v2 (improved rules) | 89.73% | 0.8081 | 0.8958 |
| Few-shot, 115 curated examples | 64.53% | 0.5581 | 0.6688 |
| Few-shot kNN v2 (K=15) | 85.67% | 0.8038 | 0.8579 |
| **Full model (TF-IDF + logistic regression)** | **95.47%** | **0.8808** | **0.9541** |

Full model, additional numbers: top-3 accuracy 99.13%, grouped 5-fold cross-validation on the reference set 95.60% accuracy / 0.9272 macro-F1. Per-intent precision, recall and F1 for every system are in `evaluation_summary.txt`.

Two honest caveats, both stated in that file: `تنبؤ` has 8 questions in the whole dataset and `استدلال` 26, so their F1 (and macro-F1) swing on a single question; and the zero-shot v2 rules were written after looking at the dataset's question openings, so their score is slightly optimistic.

## The application

- **`backend/`** — FastAPI service. Classifies a question, stores predictions, runs dataset-based evaluation experiments, and serves analytics over stored data. SQLite by default (`sqlite:///./arabic_intent.db`), PostgreSQL through `DATABASE_URL`. Prediction runs either the rule-based zero-shot classifier or the few-shot classifier, both able to call an OpenAI-compatible LLM endpoint configured through environment variables; an optional API key guards the routes.
- **`frontend/`** — React dashboard with a playground for a single question, an experiments list and detail view, a method comparison page with metric charts and a confusion matrix, prediction history, and settings. Bilingual interface (Arabic/English) with light and dark themes.

## Stack

| Layer | Choice |
| --- | --- |
| Model | Python, scikit-learn (TF-IDF, logistic regression), NumPy, pandas, joblib |
| Backend | FastAPI, Pydantic v2, SQLAlchemy, Uvicorn, pytest |
| Frontend | React 19, TypeScript, Vite, Tailwind CSS 4, TanStack Query, React Router, Recharts, Framer Motion |

## Run it

**Offline model and evaluation** — needs the AAFAQ dataset CSV next to the scripts:

```bash
cd src
pip install scikit-learn numpy pandas joblib
python baselines.py    # score every baseline
python evaluate.py     # train the full model, write the reports
```

**Backend:**

```bash
cd backend
pip install -r requirements.txt
cp .env.example .env    # set DATABASE_URL and, if you want LLM predictions, the LLM_* variables
uvicorn app.main:app --reload
```

API under `http://127.0.0.1:8000/api/v1`, interactive docs at `/docs`. Tests: `pytest`.

**Frontend:**

```bash
cd frontend
npm install
npm run dev
```

## Layout

```
src/         model, baselines, evaluation, JSON assets
backend/     FastAPI app: api/ services/ database/ tests/
frontend/    React dashboard
dataset/     cleaned AAFAQ subset, intent mapping, evaluation results
evaluation_summary.txt
```
