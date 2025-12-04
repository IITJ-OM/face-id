"""Search CLI using a query image against FAISS + SQLite metadata."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import numpy as np
import cv2
import faiss
import sqlite3

from .face_model import FaceModel

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def search_image(query_path: str, index_file: str, db_file: str, k: int = 5):
    fm = FaceModel(ctx_id=-1, det_size=(640, 640), providers=["CPUExecutionProvider"])
    fm.prepare()

    img = cv2.imread(query_path)
    if img is None:
        raise RuntimeError("Failed to read query image")

    faces = fm.analyze(img)
    if not faces:
        raise RuntimeError("No face detected in query image")

    emb = np.asarray(faces[0].embedding, dtype=np.float32).reshape(1, -1)

    idx = faiss.read_index(index_file)
    # optional: set nprobe if using IVF
    try:
        if hasattr(idx, "nprobe"):
            setattr(idx, "nprobe", 10)  # type: ignore[attr-defined]
    except Exception:
        pass

    D, I = idx.search(emb, k)
    ids = I[0].tolist()
    dists = D[0].tolist()

    conn = sqlite3.connect(db_file)
    results = []
    for vid, dist in zip(ids, dists):
        if vid <= 0:
            continue
        cur = conn.cursor()
        cur.execute("SELECT image_path, created_at, info FROM faces WHERE id = ?", (int(vid),))
        row = cur.fetchone()
        if row:
            results.append({"id": int(vid), "path": row[0], "created_at": row[1], "info": row[2], "distance": float(dist)})
    conn.close()
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", required=True, help="Path to query image")
    ap.add_argument("--index", default="face_index.faiss", help="FAISS index file")
    ap.add_argument("--db", default="face_meta.db", help="SQLite DB path")
    ap.add_argument("--k", type=int, default=5, help="Top-K results")
    args = ap.parse_args()

    res = search_image(args.query, args.index, args.db, args.k)
    if not res:
        print("No results")
    else:
        for r in res:
            print(f"[{r['id']}] {r['path']} (distance={r['distance']:.6f})")


if __name__ == "__main__":
    main()
