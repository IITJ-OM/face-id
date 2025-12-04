"""FAISS index + SQLite metadata manager."""

from __future__ import annotations

import logging
import sqlite3
import time
from pathlib import Path
from typing import Optional
import threading
import numpy as np

logger = logging.getLogger(__name__)


class FaissDB:
    """
    Manages FAISS index and SQLite metadata.
    Uses an IDMap wrapper so we can use stable integer ids (DB rowid -> vector id).
    """

    def __init__(self, dim: Optional[int] = None, index_file: str = "face_index.faiss", db_file: str = "face_meta.db"):
        self.index_file = index_file
        self.db_file = db_file
        self.dim = dim
        self.lock = threading.Lock()
        self.index = None
        self._init_db()
        self._load_or_create_index()

    # ---------- DB bootstrap ----------
    def _init_db(self) -> None:
        self.conn = sqlite3.connect(self.db_file, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous = NORMAL;")
        cur = self.conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS faces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_path TEXT NOT NULL UNIQUE,
                created_at REAL NOT NULL,
                info TEXT
            )
            """
        )
        self.conn.commit()

    # ---------- FAISS utilities ----------
    def _wrap_with_id_map(self, base_index):
        import faiss  # local import
        try:
            if hasattr(faiss, "IndexIDMap2"):
                return faiss.IndexIDMap2(base_index)
            return faiss.IndexIDMap(base_index)
        except Exception:
            logger.exception("Failed to wrap base index with IDMap.")
            raise

    def _load_or_create_index(self) -> None:
        import faiss

        idx_path = Path(self.index_file)
        if idx_path.exists():
            logger.info("Loading existing FAISS index from %s", self.index_file)
            base_idx = faiss.read_index(self.index_file)
            clsname = type(base_idx).__name__
            if "IDMap" in clsname:
                self.index = base_idx
                self.dim = self.index.d
                logger.info("Loaded FAISS index (IDMap) dim=%d", self.dim)
            else:
                logger.info("Wrapping loaded index (%s) with IDMap", clsname)
                self.index = self._wrap_with_id_map(base_idx)
                self.dim = self.index.d
        else:
            if self.dim is None:
                logger.info("No FAISS index found and dim unknown; index will be created on first vector.")
                self.index = None
            else:
                logger.info("Creating new FAISS HNSW base index with dim=%d", self.dim)
                base = faiss.IndexHNSWFlat(self.dim, 32)
                self.index = self._wrap_with_id_map(base)
                faiss.write_index(self.index, self.index_file)
                logger.info("Created and persisted new FAISS index to %s", self.index_file)

    def _create_index_with_dim(self, dim: int) -> None:
        import faiss

        logger.info("Initializing FAISS HNSW index with dim=%d", dim)
        base = faiss.IndexHNSWFlat(dim, 32)
        self.index = self._wrap_with_id_map(base)
        self.dim = dim
        faiss.write_index(self.index, self.index_file)

    # ---------- public API ----------
    def add_vector(self, emb: np.ndarray, image_path: str, info: Optional[str] = None) -> int:
        import faiss

        emb = emb.astype(np.float32).ravel()
        if self.dim is None:
            self._create_index_with_dim(len(emb))

        with self.lock:
            cur = self.conn.cursor()
            ts = time.time()
            try:
                cur.execute("INSERT INTO faces (image_path, created_at, info) VALUES (?, ?, ?)", (image_path, ts, info or ""))
                rowid = cur.lastrowid
                self.conn.commit()
            except sqlite3.IntegrityError:
                cur.execute("SELECT id FROM faces WHERE image_path = ?", (image_path,))
                rowid = cur.fetchone()[0]
                logger.debug("Image already indexed (db id=%d): %s", rowid, image_path)
                return rowid

            emb_vec = np.ascontiguousarray(emb.reshape(1, -1).astype(np.float32))
            ids = np.array([rowid], dtype=np.int64)
            try:
                self.index.add_with_ids(emb_vec, ids)
                return rowid
            except Exception:
                logger.exception("Failed to add vector to FAISS index for id=%d path=%s", rowid, image_path)
                cur.execute("DELETE FROM faces WHERE id = ?", (rowid,))
                self.conn.commit()
                raise

    def persist(self) -> None:
        import faiss

        with self.lock:
            if self.index is not None:
                faiss.write_index(self.index, self.index_file)
                logger.info("Persisted FAISS index to %s", self.index_file)
            self.conn.commit()

    def close(self) -> None:
        try:
            self.persist()
        except Exception:
            pass
        try:
            self.conn.close()
        except Exception:
            pass

    def count(self) -> int:
        cur = self.conn.cursor()
        cur.execute("SELECT COUNT(*) FROM faces")
        return cur.fetchone()[0]

    def get_meta_by_id(self, ids: list[int]):
        cur = self.conn.cursor()
        placeholder = ",".join("?" for _ in ids)
        cur.execute(f"SELECT id, image_path, created_at, info FROM faces WHERE id IN ({placeholder})", tuple(ids))
        return cur.fetchall()
