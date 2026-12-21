# Arabic Intent Classification

Intent classification of Modern Standard Arabic questions with a Large Language
Model, built on the **AAFAQ** Arabic question dataset, together with a
FastAPI + React web platform for interactive analysis.

> **Status:** the model / evaluation code is being replaced. This repository
> currently contains the dataset artifacts and the web platform
> (`backend/` + `frontend/`). The new model integration will be added here.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Repository Structure](#repository-structure)
- [Dataset](#dataset)
- [Intent Classes](#intent-classes)
- [Interactive Web Platform](#interactive-web-platform)
- [Installation and Usage](#installation-and-usage)
- [Technologies Used](#technologies-used)
- [Acknowledgments and References](#acknowledgments-and-references)

---

## Project Overview

Understanding *what a user is actually asking* is a prerequisite for any Arabic
question-answering, search, tutoring, or assistant system. Arabic adds
difficulty through its morphology, optional diacritics, and the way the same
interrogative word can signal very different goals (a `كيف` question can be a
request for a mechanism, an opinion, a suggestion, or a factual lookup).

The goal is to assign an Arabic question to one of 14 intent classes drawn from
the AAFAQ framework using an LLM (zero-shot / few-shot prompting), and to
inspect predictions, experiments, confusion matrices and history through a web
dashboard.

## Repository Structure

```
.
├── dataset/
│   ├── processed/aafaq_clean.csv          # cleaned questions (4,640 rows)
│   └── mappings/intent_mapping.json       # intent ID -> label mapping
├── backend/                               # FastAPI service
├── frontend/                              # React + TypeScript dashboard
└── README.md
```

## Dataset

**AAFAQ** (Arabic Analytical Framework for Advanced Questions) is an open-domain
benchmark of Modern Standard Arabic questions annotated across multiple
linguistic and cognitive dimensions.

| Property | Value |
| --- | --- |
| Original dataset size | **5,009** questions |
| Cleaned dataset size | **4,640** questions |
| Intent classes | **14** |

**Links**

- Paper: <https://www.nature.com/articles/s41597-025-05688-0>
- Dataset (Dryad): <https://datadryad.org/dataset/doi:10.5061/dryad.9w0vt4brx>
- Original repository: <https://github.com/Mohanad-Deif/AAFAQ-Dataset>

The cleaned file contains unique question texts only (duplicates removed from the
5,009 raw records). The raw dataset, train/test splits and generated reports are
git-ignored; download the original data from the links above if you need them.

## Intent Classes

The classes are the 14 AAFAQ intent IDs. The label names in
`dataset/mappings/intent_mapping.json` are **operational interpretations** and
should be verified before being treated as official class names. The most
frequent class is *Informational* (2,132 of 5,009 raw questions); some classes
(e.g. *Prediction*) are very rare, so per-class metrics for them are unstable.

## Interactive Web Platform

- **`backend/`** — FastAPI service with prediction, history, experiments and
  analytics endpoints, SQLAlchemy persistence, and a provider-agnostic
  OpenAI-compatible LLM client. It uses its own 12-class demonstration taxonomy
  (`app/data/taxonomy.py`). See `backend/README.md`.
- **`frontend/`** — React + TypeScript + Vite dashboard (Arabic-first RTL with
  English translation, dark/light themes) for the playground, model comparison,
  history, experiments and analytics. See `frontend/README.md`.

## Installation and Usage

```powershell
# Backend
cd backend
pip install -r requirements.txt
copy .env.example .env   # then edit values (LLM_BASE_URL, LLM_MODEL, ...)
uvicorn app.main:app --reload --port 8000

# Frontend
cd frontend
npm install
copy .env.example .env   # set VITE_API_BASE_URL=http://localhost:8000
npm run dev
```

## Technologies Used

| Area | Technology |
| --- | --- |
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
