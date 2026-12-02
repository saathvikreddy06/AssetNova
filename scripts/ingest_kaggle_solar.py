"""CLI entry point for the Kaggle Solar Ingestion, Preprocessing, and PostgreSQL Storage Pipeline."""

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT_DIR / "backend"
for path in (str(ROOT_DIR), str(BACKEND_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from app.database.init_db import init_db  # noqa: E402
from app.database.session import SessionLocal  # noqa: E402
from ml.preprocessing.kaggle_solar_pipeline import (  # noqa: E402
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_DIR,
    run_kaggle_solar_pipeline,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the GreenGuard AI Kaggle Solar ingestion & preprocessing pipeline."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Directory containing the 4 raw Kaggle Solar CSV files.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=DEFAULT_PROCESSED_DIR,
        help="Directory where processed CSVs, JSON report, and ML splits will be written.",
    )
    parser.add_argument(
        "--tolerance-minutes",
        type=float,
        default=5.0,
        help="Maximum nearest-timestamp weather matching tolerance in minutes (default: 5.0).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2000,
        help="Batch size for PostgreSQL bulk inserts (default: 2000).",
    )
    parser.add_argument(
        "--skip-db",
        action="store_true",
        help="Skip PostgreSQL persistence and only run inspection, cleaning, export, and ML prep.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()

    if args.skip_db:
        summary = run_kaggle_solar_pipeline(
            raw_dir=args.raw_dir,
            processed_dir=args.processed_dir,
            tolerance_minutes=args.tolerance_minutes,
            db=None,
            batch_size=args.batch_size,
        )
        print(json.dumps(summary, indent=2))
        return

    init_db()
    db = SessionLocal()
    try:
        summary = run_kaggle_solar_pipeline(
            raw_dir=args.raw_dir,
            processed_dir=args.processed_dir,
            tolerance_minutes=args.tolerance_minutes,
            db=db,
            batch_size=args.batch_size,
        )
        print(json.dumps(summary, indent=2))
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


if __name__ == "__main__":
    main()
