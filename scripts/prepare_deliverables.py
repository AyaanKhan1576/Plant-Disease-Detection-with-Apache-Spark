#!/usr/bin/env python3
"""
Prepare submission-ready deliverables bundle.

Creates a `deliverables/` folder with:
- ingestion/processing/model/frontend code snapshots
- trained MLlib models (latest logistic regression + random forest)
- logs/reports/runtime outputs
- MongoDB collection exports (JSONL)
- report scaffold for architecture/challenges/optimization
- testing checklist and commands
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Iterable

from pymongo import MongoClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DELIVERABLES_DIR = PROJECT_ROOT / "deliverables"


def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def copy_files(paths: Iterable[Path], target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    for src in paths:
        if src.exists():
            shutil.copy2(src, target_dir / src.name)


def copy_tree(src: Path, dst: Path) -> None:
    if src.exists():
        shutil.copytree(src, dst, dirs_exist_ok=True)


def latest_model_dir(prefix: str) -> Path | None:
    models_root = PROJECT_ROOT / "models_output"
    candidates = [p for p in models_root.iterdir() if p.is_dir() and p.name.startswith(prefix)]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def export_mongo(deliverables_db_dir: Path) -> dict:
    """Export MongoDB collections to JSONL files.

    Returns stats dictionary.
    """
    deliverables_db_dir.mkdir(parents=True, exist_ok=True)

    stats = {}
    client = MongoClient("mongodb://localhost:27017", serverSelectionTimeoutMS=5000)

    try:
        # Trigger early connectivity check.
        client.admin.command("ping")
    except Exception:
        for collection_name in ["images_metadata", "feature_vectors", "model_metadata"]:
            stats[collection_name] = 0
        (deliverables_db_dir / "MONGODB_EXPORT_FAILED.txt").write_text(
            "Could not connect to MongoDB at mongodb://localhost:27017. "
            "Start MongoDB and rerun scripts/prepare_deliverables.py to export collections.\n",
            encoding="utf-8",
        )
        client.close()
        return stats

    db = client["plant_disease_db"]

    for collection_name in ["images_metadata", "feature_vectors", "model_metadata"]:
        collection = db[collection_name]
        out_path = deliverables_db_dir / f"{collection_name}.jsonl"
        count = 0
        with out_path.open("w", encoding="utf-8") as f:
            for doc in collection.find({}, {"_id": False}):
                f.write(json.dumps(doc, default=str) + "\n")
                count += 1
        stats[collection_name] = count

    client.close()
    return stats


def write_report(report_path: Path, mongo_stats: dict, copied_models: list[str]) -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    report_text = f"""# Distributed Plant Disease Detection Report

Generated: {now}

## 1. Architecture
- Dataset -> Spark ingestion -> MongoDB/Parquet -> Spark MLlib -> Frontend
- Ingestion: Binary image loading and metadata extraction
- Feature engineering: grayscale, resize (64x64), flatten, normalization
- Data processing: class analysis, balancing, train/test split, scaling
- Training: Logistic Regression + Random Forest using Spark MLlib
- Frontend: Streamlit image prediction app

## 2. Implementation Summary
- Language: Python
- Distributed engine: Apache Spark (local[*])
- Database: MongoDB (`plant_disease_db`)
- Model library: Spark MLlib only (no deep learning frameworks)

### Bundled model artifacts
{chr(10).join(f'- {m}' for m in copied_models) if copied_models else '- No model directories found'}

### MongoDB exported record counts
- images_metadata: {mongo_stats.get('images_metadata', 0)}
- feature_vectors: {mongo_stats.get('feature_vectors', 0)}
- model_metadata: {mongo_stats.get('model_metadata', 0)}

## 3. Challenges Encountered
- Spark vector conversion from array<float> -> Vector for MLlib compatibility
- Multinomial LogisticRegression coefficient logging differences
- Training memory pressure in Random Forest on large feature vectors
- Resume/checkpoint path consistency for train/test parquet artifacts

## 4. Optimizations Applied
- Checkpoint-based resume in `logs/pipeline_progress.json`
- Parquet caching for intermediate datasets
- Memory-aware Random Forest parameter tuning
- Robust signal handling for cleaner interruption behavior

## 5. Reproducibility Notes
- Random seed configured in `src/config/settings.py`
- Runtime metrics and pipeline logs captured under `logs/`
- All essential artifacts mirrored inside `deliverables/`
"""
    report_path.write_text(report_text, encoding="utf-8")


def write_testing_guide(testing_path: Path) -> None:
    testing_text = """# Testing Guide

Run from project root:

```bash
source venv/bin/activate
```

## A. Validate pipeline components

```bash
python tests/test_components.py
python tests/test_pipeline_simple.py
```

## B. Verify trained model artifacts exist

```bash
ls -la models_output
ls -la deliverables/models
```

## C. Verify frontend starts

```bash
streamlit run src/frontend/app.py
```

Then open: http://localhost:8501

## D. Verify MongoDB exports

```bash
wc -l deliverables/mongodb/images_metadata.jsonl
wc -l deliverables/mongodb/feature_vectors.jsonl
wc -l deliverables/mongodb/model_metadata.jsonl
```

## E. Verify delivery package completeness

```bash
find deliverables -maxdepth 3 -type f | sort
```

Expected key items:
- deliverables/code/src/
- deliverables/code/scripts/
- deliverables/models/
- deliverables/logs/
- deliverables/mongodb/
- deliverables/report/PROJECT_REPORT.md
"""
    testing_path.write_text(testing_text, encoding="utf-8")


def main() -> None:
    reset_dir(DELIVERABLES_DIR)

    code_dir = DELIVERABLES_DIR / "code"
    models_dir = DELIVERABLES_DIR / "models"
    logs_dir = DELIVERABLES_DIR / "logs"
    parquet_dir = DELIVERABLES_DIR / "parquet"
    mongodb_dir = DELIVERABLES_DIR / "mongodb"
    report_dir = DELIVERABLES_DIR / "report"

    # 1) Code deliverables
    copy_tree(PROJECT_ROOT / "src", code_dir / "src")
    copy_tree(PROJECT_ROOT / "scripts", code_dir / "scripts")
    copy_tree(PROJECT_ROOT / "tests", code_dir / "tests")
    copy_files([PROJECT_ROOT / "README.md", PROJECT_ROOT / "requirements.txt"], code_dir)

    # 2) Models deliverables (latest per type)
    models_dir.mkdir(parents=True, exist_ok=True)
    copied_models = []
    for prefix in ["logistic_regression_", "random_forest_"]:
        model_path = latest_model_dir(prefix)
        if model_path:
            copy_tree(model_path, models_dir / model_path.name)
            copied_models.append(model_path.name)

    # 3) Logs/reports deliverables
    logs_dir.mkdir(parents=True, exist_ok=True)
    copy_files(
        [
            PROJECT_ROOT / "logs" / "pipeline.log",
            PROJECT_ROOT / "logs" / "pipeline_progress.json",
            PROJECT_ROOT / "logs" / "runtime_metrics.txt",
            PROJECT_ROOT / "logs" / "model_comparison_report.txt",
        ],
        logs_dir,
    )

    # 4) Parquet artifacts needed for reproducibility
    parquet_dir.mkdir(parents=True, exist_ok=True)
    copy_tree(PROJECT_ROOT / "parquet" / "images_metadata", parquet_dir / "images_metadata")
    copy_tree(PROJECT_ROOT / "parquet" / "feature_vectors", parquet_dir / "feature_vectors")
    copy_tree(PROJECT_ROOT / "parquet" / "train_data", parquet_dir / "train_data")
    copy_tree(PROJECT_ROOT / "parquet" / "test_data", parquet_dir / "test_data")

    # 5) MongoDB export
    mongo_stats = export_mongo(mongodb_dir)

    # 6) Report + testing guide
    report_dir.mkdir(parents=True, exist_ok=True)
    write_report(report_dir / "PROJECT_REPORT.md", mongo_stats, copied_models)
    write_testing_guide(DELIVERABLES_DIR / "TESTING.md")

    manifest = {
        "generated_at": datetime.now().isoformat(),
        "deliverables_root": str(DELIVERABLES_DIR),
        "models": copied_models,
        "mongo_counts": mongo_stats,
    }
    (DELIVERABLES_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    print("Deliverables prepared successfully")
    print(f"Location: {DELIVERABLES_DIR}")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
