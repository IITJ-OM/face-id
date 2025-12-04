face-search/
├─ README.md
├─ requirements.txt
├─ .gitignore
├─ pyproject.toml            # optional, for formatting / linting config
├─ src/
│  ├─ face_search/
│  │  ├─ __init__.py
│  │  ├─ face_model.py
│  │  ├─ faiss_db.py
│  │  ├─ bulk_enroll_faiss_db.py
│  │  ├─ search_cli.py
│  │  └─ utils.py
├─ tests/
│  ├─ test_face_model.py     # lightweight test stubs (optional)
│  └─ test_faiss_db.py
└─ logs/


# Face-Search (FAISS + SQLite) — Bulk Enroll & Search

This repository contains a robust pipeline to extract face embeddings using InsightFace
and store them into a FAISS index while saving metadata in SQLite.

## Structure
- `src/face_search/face_model.py` — FaceAnalysis wrapper (InsightFace).
- `src/face_search/faiss_db.py` — FAISS + SQLite management (IndexIDMap wrapper).
- `src/face_search/bulk_enroll_faiss_db.py` — Bulk importer (concurrent, resume capable).
- `src/face_search/search_cli.py` — CLI to search using a query image.
- `requirements.txt` — Python dependencies.

## Quickstart
1. Create venv and activate:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1


python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt

python -m src.face_search.bulk_enroll_faiss_db --bulk "G:\AI\OfficeWork\Workspace\meheshbabu\data" --concurrency 8 --resume

python -m src.face_search.search_cli --query "G:\AI\OfficeWork\Workspace\meheshbabu\mahesh-babu-hd-indian-superstar-1rj0exyyxcxgn6hv.jpg" --k 5

python -m src.face_search.bulk_enroll_faiss_db --bulk "C:\Users\manis\Downloads\temp" --concurrency 8 --resume

python -m uvicorn src.face_search.api:app --host 0.0.0.0 --port 8000 --workers 1