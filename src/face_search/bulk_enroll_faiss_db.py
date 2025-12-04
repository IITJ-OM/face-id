"""Bulk enroll images into FAISS + SQLite metadata."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict
import time
import cv2
import numpy as np

from .face_model import FaceModel
from .faiss_db import FaissDB
from .utils import list_image_files

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

PERSIST_INTERVAL = 100


def process_image_task(path: Path, fm: FaceModel, db: FaissDB, persist_counter: Dict[str, int]) -> str:
    pstr = str(path)
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return "skip: not a file or zero size"

        img = cv2.imread(pstr)
        if img is None:
            return "error: cv2 failed to read image (possibly corrupt)"

        faces = fm.analyze(img)
        if not faces:
            return "no_faces"

        f = faces[0]
        emb = getattr(f, "embedding", None)
        if emb is None:
            return "error: embedding missing"

        emb = np.asarray(emb, dtype=np.float32)
        rowid = db.add_vector(emb, pstr, info="")
        # update persist counter thread-safely
        with db.lock:
            persist_counter["count"] += 1
            curcnt = persist_counter["count"]
        if curcnt % PERSIST_INTERVAL == 0:
            db.persist()
        return "ok"
    except Exception as exc:
        logger.exception("Exception while processing %s", pstr)
        return f"exception: {exc}"


def load_existing_image_set(db: FaissDB) -> set[str]:
    cur = db.conn.cursor()
    cur.execute("SELECT image_path FROM faces")
    return {r[0] for r in cur.fetchall()}


def main() -> None:
    ap = argparse.ArgumentParser(description="Bulk enroll images into FAISS + SQLite metadata")
    ap.add_argument("--bulk", required=True, help="Directory of images to process (walked recursively)")
    ap.add_argument("--concurrency", type=int, default=4, help="Number of parallel workers")
    ap.add_argument("--resume", action="store_true", help="Skip images already present in DB")
    ap.add_argument("--det-size", type=int, default=640, help="detection size (scalar)")
    ap.add_argument("--index", default="face_index.faiss", help="FAISS index file path")
    ap.add_argument("--db", default="face_meta.db", help="SQLite DB path")
    args = ap.parse_args()

    base = Path(args.bulk)
    if not base.exists():
        logger.error("Bulk folder does not exist: %s", base)
        sys.exit(2)

    fm = FaceModel(ctx_id=-1, det_size=(args.det_size, args.det_size), providers=["CPUExecutionProvider"])
    fm.prepare()

    db = FaissDB(dim=None, index_file=args.index, db_file=args.db)

    files = list_image_files(base)
    logger.info("Discovered %d candidate files", len(files))

    existing = set()
    if args.resume:
        existing = load_existing_image_set(db)
        files = [p for p in files if str(p) not in existing]
        logger.info("After resume filter: %d files to process", len(files))

    total = len(files)
    if total == 0:
        logger.info("No files to process. Exiting.")
        db.close()
        return

    workers = max(1, min(args.concurrency, 64))
    logger.info("Starting processing with %d workers", workers)

    persist_counter = {"count": db.count()}
    failed_log_path = Path("failed_images_faiss.log")
    failed_log = failed_log_path.open("a", encoding="utf-8")

    processed = 0
    try:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = {ex.submit(process_image_task, p, fm, db, persist_counter): p for p in files}
            for fut in as_completed(futures):
                p = futures[fut]
                try:
                    res = fut.result()
                except Exception as exc:
                    res = f"exception: {exc}"
                processed += 1
                logger.info("[%d/%d] %s -> %s", processed, total, p, res)
                if res != "ok":
                    failed_log.write(f"{p} :: {res}\n")
    finally:
        failed_log.close()
        try:
            db.persist()
            total_count = db.count()
        except Exception:
            total_count = None
        db.close()

    logger.info("Bulk enroll complete. Processed %d files. DB count=%s", processed, total_count)


if __name__ == "__main__":
    main()
