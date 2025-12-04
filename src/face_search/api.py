"""
FastAPI microservice for face search using FAISS + SQLite.

Endpoints:
 - POST /search  (multipart file: image) -> returns top-k matches with distances and metadata
 - GET  /health  -> returns service health and counts

Start with:
  .venv\Scripts\Activate.ps1
  python -m uvicorn src.face_search.api:app --host 0.0.0.0 --port 8000 --workers 1

Notes:
 - The service expects the FAISS index and SQLite DB created by the bulk importer.
 - If no index exists, service will still start; /health will indicate index missing.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import faiss
import sqlite3
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .face_model import FaceModel
from .faiss_db import FaissDB

logger = logging.getLogger("face_search_api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

# Default files (adjust if you use different paths)
DEFAULT_INDEX = "face_index.faiss"
DEFAULT_DB = "face_meta.db"

# Thread pool for blocking CPU-bound work (embedding generation + faiss search)
EXECUTOR = ThreadPoolExecutor(max_workers=4)


class Match(BaseModel):
    id: int
    image_path: str
    created_at: float
    info: str
    distance: float


class SearchResponse(BaseModel):
    query_detected: bool
    matches: List[Match]


def create_app(index_file: str = DEFAULT_INDEX, db_file: str = DEFAULT_DB) -> FastAPI:
    app = FastAPI(title="Face Search API", version="1.0")

    @app.on_event("startup")
    def startup_event() -> None:
        logger.info("Starting up Face Search API")
        # Load face model
        try:
            fm = FaceModel(ctx_id=-1, det_size=(640, 640), providers=["CPUExecutionProvider"])
            fm.prepare()
            app.state.face_model = fm
            app.state.model_ready = True
            logger.info("Loaded FaceModel (FaceAnalysis)")
        except Exception as e:
            app.state.face_model = None
            app.state.model_ready = False
            logger.exception("Failed to prepare FaceModel: %s", e)

        # Load FaissDB (this will load or create index)
        try:
            db = FaissDB(dim=None, index_file=index_file, db_file=db_file)
            app.state.db = db
            logger.info("Loaded FaissDB (index=%s db=%s)", index_file, db_file)
        except Exception as e:
            app.state.db = None
            logger.exception("Failed to initialize FaissDB: %s", e)

        # executor available via global EXECUTOR if needed
        app.state.executor = EXECUTOR
        app.state.start_time = time.time()

    @app.on_event("shutdown")
    def shutdown_event() -> None:
        logger.info("Shutting down Face Search API")
        try:
            db: Optional[FaissDB] = getattr(app.state, "db", None)
            if db:
                db.persist()
                db.close()
                logger.info("FaissDB persisted and closed")
        except Exception as e:
            logger.exception("Error closing FaissDB: %s", e)
        try:
            EXECUTOR.shutdown(wait=False)
        except Exception:
            pass

    # Simple health endpoint
    @app.get("/health")
    def health() -> JSONResponse:
        db: Optional[FaissDB] = getattr(app.state, "db", None)
        model_ready: bool = getattr(app.state, "model_ready", False)
        idx_exists = False
        db_count: Optional[int] = None
        index_path = None
        try:
            if db is not None:
                index_path = db.index_file
                idx_exists = Path(db.index_file).exists()
                db_count = db.count()
        except Exception:
            logger.exception("Health check error reading DB/index")
        payload: Dict[str, Any] = {
            "uptime_seconds": time.time() - getattr(app.state, "start_time", time.time()),
            "model_ready": model_ready,
            "index_file_exists": idx_exists,
            "index_file": index_path,
            "db_count": db_count,
        }
        status = 200 if model_ready else 503
        return JSONResponse(status_code=status, content=payload)

    # POST /search - file upload with optional k parameter
    @app.post("/search", response_model=SearchResponse)
    async def search(
        file: UploadFile = File(...),
        k: int = Query(5, ge=1, le=100, description="Top K results to return"),
    ) -> SearchResponse:
        """
        Accepts an image file, detects the primary face, computes an embedding, and returns top-k matches.
        """
        # check dependencies
        fm: Optional[FaceModel] = getattr(app.state, "face_model", None)
        db: Optional[FaissDB] = getattr(app.state, "db", None)
        if fm is None or not getattr(app.state, "model_ready", False):
            raise HTTPException(status_code=503, detail="Model not ready")
        if db is None:
            raise HTTPException(status_code=503, detail="Index/DB not available")

        # read file bytes and decode to opencv image
        try:
            contents = await file.read()
            arr = np.frombuffer(contents, np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("Could not decode image")
        except Exception as exc:
            logger.exception("Failed to read/parse uploaded image")
            raise HTTPException(status_code=400, detail=f"Invalid image: {exc}")

        # run model / search in executor to avoid blocking the loop
        loop = None
        try:
            import asyncio

            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        def compute_and_search() -> Dict[str, Any]:
            # detect and embed
            faces = fm.analyze(img)
            if not faces:
                return {"detected": False, "matches": []}
            f = faces[0]
            emb = getattr(f, "embedding", None)
            if emb is None:
                return {"detected": False, "matches": []}
            emb = np.asarray(emb, dtype=np.float32).reshape(1, -1)

            # search FAISS - protect with lock while searching to avoid concurrent writes
            with db.lock:
                try:
                    index = db.index
                    if index is None:
                        raise RuntimeError("FAISS index not initialized")
                    # optional: for IVF indexes, you may set nprobe on the index object
                    # perform search
                    D, I = index.search(emb, k)
                except Exception as e:
                    logger.exception("FAISS search failed: %s", e)
                    raise

                ids = I[0].tolist()
                dists = D[0].tolist()
                # fetch metadata for non-negative ids
                filtered = [(int(i), float(d)) for i, d in zip(ids, dists) if i is not None and i > 0]
                results = []
                if filtered:
                    ids_to_fetch = [i for i, _ in filtered]
                    rows = db.get_meta_by_id(ids_to_fetch)
                    # rows: list of (id, image_path, created_at, info)
                    # convert to dict by id for lookup
                    row_map = {r[0]: r for r in rows}
                    for vid, dist in filtered:
                        r = row_map.get(vid)
                        if r:
                            results.append(
                                {
                                    "id": int(r[0]),
                                    "image_path": r[1],
                                    "created_at": r[2],
                                    "info": r[3] or "",
                                    "distance": float(dist),
                                }
                            )
                return {"detected": True, "matches": results}

        try:
            if loop:
                result = await loop.run_in_executor(app.state.executor, compute_and_search)
            else:
                # fallback synchronous
                result = compute_and_search()
        except Exception as exc:
            logger.exception("Computation/search failed: %s", exc)
            raise HTTPException(status_code=500, detail="Internal search error")

        matches = [Match(**m) for m in result["matches"]]
        return SearchResponse(query_detected=result["detected"], matches=matches)

    return app


# create ASGI app for uvicorn to import
app = create_app()
