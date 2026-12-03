from __future__ import annotations

import json
import math
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.mesh_generator import generate_brain_tumor_glb
from backend.model_engine import BrainTumorModelEngine
from backend.slice_renderer import render_axial_slice

ROOT_DIR = Path(__file__).resolve().parent.parent
DEMO_DIR = ROOT_DIR / "demo_patients"
DATA_DIR = ROOT_DIR / "data"
CACHE_DIR = ROOT_DIR / "cache"
FRONTEND_DIR = ROOT_DIR / "frontend"
WEIGHTS_PATH = ROOT_DIR / "best_3d_unet.pth"
METADATA_PATH = DATA_DIR / "model_metadata.json"
TRAINING_LOG_PATH = ROOT_DIR / "training_log.csv"
TEST_RESULTS_PATH = ROOT_DIR / "test_results.csv"

CACHE_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="3B Beyin Tümörü Segmentasyonu & İnteraktif 3B Laboratuvarı",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount frontend static assets
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

_engine: BrainTumorModelEngine | None = None


def get_engine() -> BrainTumorModelEngine:
    global _engine
    if _engine is None:
        _engine = BrainTumorModelEngine(WEIGHTS_PATH)
    return _engine


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else round(f, 6)
    except (TypeError, ValueError):
        return None


def _find_modality_files(patient_dir: Path) -> dict[str, Path] | None:
    """Locate the 4 required MRI sequences (never uses _seg for inference)."""
    if not patient_dir.is_dir():
        return None
    files = list(patient_dir.glob("*.nii.gz")) + list(patient_dir.glob("*.nii"))
    found: dict[str, Path] = {}
    for f in files:
        name = f.name.lower()
        if "_seg." in name:
            continue
        if "_flair." in name:
            found["flair"] = f
        elif "_t1ce." in name:
            found["t1ce"] = f
        elif "_t1." in name:
            found["t1"] = f
        elif "_t2." in name:
            found["t2"] = f
    if len(found) == 4:
        return found
    return None


@app.get("/")
def serve_index() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(index_path))


@app.get("/api/presentation-data")
def get_presentation_data() -> JSONResponse:
    metadata: dict[str, Any] = {}
    if METADATA_PATH.exists():
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    # Read training_log.csv dynamically if present
    training_history: list[dict[str, Any]] = []
    training_source = "metadata_fallback"
    if TRAINING_LOG_PATH.exists():
        df = pd.read_csv(TRAINING_LOG_PATH)
        for _, row in df.iterrows():
            training_history.append(
                {
                    "epoch": int(row["epoch"]),
                    "train_loss": _safe_float(row.get("train_loss")),
                    "lr": _safe_float(row.get("lr")),
                    "mean_dice": _safe_float(row.get("mean_dice")),
                    "dice_wt": _safe_float(row.get("dice_wt")),
                    "dice_tc": _safe_float(row.get("dice_tc")),
                    "dice_et": _safe_float(row.get("dice_et")),
                    "epoch_sec": _safe_float(row.get("epoch_sec")),
                }
            )
        training_source = "training_log.csv"
    else:
        for m in metadata.get("milestones", []):
            training_history.append(
                {
                    "epoch": int(m["epoch"]),
                    "train_loss": _safe_float(m.get("train_loss")),
                    "lr": None,
                    "mean_dice": _safe_float(m.get("mean_dice")),
                    "dice_wt": _safe_float(m.get("dice_wt")),
                    "dice_tc": _safe_float(m.get("dice_tc")),
                    "dice_et": _safe_float(m.get("dice_et")),
                    "epoch_sec": None,
                }
            )

    # Read test_results.csv dynamically if present
    test_summary: dict[str, Any] | None = None
    if TEST_RESULTS_PATH.exists():
        tdf = pd.read_csv(TEST_RESULTS_PATH)
        if len(tdf) > 0:
            test_summary = {
                "count": int(len(tdf)),
                "mean_dice": round(float(tdf["mean_dice"].mean()), 4),
                "median_dice": round(float(tdf["mean_dice"].median()), 4),
                "mean_wt": round(float(tdf["dice_wt"].mean()), 4),
                "mean_tc": round(float(tdf["dice_tc"].mean()), 4),
                "mean_et": round(float(tdf["dice_et"].mean()), 4),
                "median_wt": round(float(tdf["dice_wt"].median()), 4),
                "median_tc": round(float(tdf["dice_tc"].median()), 4),
                "median_et": round(float(tdf["dice_et"].median()), 4),
                "above_90_pct": round(float((tdf["mean_dice"] >= 0.90).mean() * 100.0), 1),
                "above_80_pct": round(float((tdf["mean_dice"] >= 0.80).mean() * 100.0), 1),
                "top_patients": tdf.nlargest(5, "mean_dice")[
                    ["patient_id", "mean_dice", "dice_wt", "dice_tc", "dice_et", "true_wt_ml", "pred_wt_ml"]
                ].to_dict(orient="records"),
            }

    return JSONResponse(
        {
            "metadata": metadata,
            "training_source": training_source,
            "training_history": training_history,
            "test_summary": test_summary,
        }
    )


@app.get("/api/demo-patients")
def list_demo_patients() -> JSONResponse:
    if not DEMO_DIR.exists():
        return JSONResponse({"patients": []})

    # Optional enrichment with test_results.csv (only for informational badge, never fed to model)
    test_lookup: dict[str, dict[str, Any]] = {}
    if TEST_RESULTS_PATH.exists():
        tdf = pd.read_csv(TEST_RESULTS_PATH)
        for _, row in tdf.iterrows():
            test_lookup[str(row["patient_id"])] = {
                "test_mean_dice": round(float(row["mean_dice"]), 4),
                "test_dice_wt": round(float(row["dice_wt"]), 4),
                "test_dice_tc": round(float(row["dice_tc"]), 4),
                "test_dice_et": round(float(row["dice_et"]), 4),
            }

    patients = []
    for pdir in sorted(DEMO_DIR.iterdir()):
        mods = _find_modality_files(pdir)
        if mods is None:
            continue
        pid = pdir.name
        cached = (CACHE_DIR / pid / "result.json").exists() and (CACHE_DIR / pid / "scene.glb").exists()
        item: dict[str, Any] = {
            "patient_id": pid,
            "cached": cached,
            "modalities": sorted(mods.keys()),
        }
        if pid in test_lookup:
            item["reference_scores"] = test_lookup[pid]
        patients.append(item)

    return JSONResponse({"patients": patients})


def _run_and_cache_analysis(
    analysis_id: str,
    label: str,
    flair_path: Path,
    t1ce_path: Path,
    t1_path: Path,
    t2_path: Path,
) -> dict[str, Any]:
    out_dir = CACHE_DIR / analysis_id
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = get_engine()
    pred = engine.predict(
        flair_path=flair_path,
        t1ce_path=t1ce_path,
        t1_path=t1_path,
        t2_path=t2_path,
    )

    glb_path = out_dir / "scene.glb"
    mesh_info = generate_brain_tumor_glb(
        brain_mask=pred["brain_mask"],
        ed_mask=pred["ed_mask"],
        ncr_mask=pred["ncr_mask"],
        et_mask=pred["et_mask"],
        output_path=glb_path,
    )

    # Save compact arrays for fast 2D axial slice browsing
    np.savez_compressed(
        out_dir / "volumes.npz",
        raw_flair=pred["raw_flair"].astype(np.float16),
        raw_t1ce=pred["raw_t1ce"].astype(np.float16),
        ed_mask=pred["ed_mask"],
        ncr_mask=pred["ncr_mask"],
        et_mask=pred["et_mask"],
    )

    result = {
        "analysis_id": analysis_id,
        "patient_label": label,
        "cached": False,
        "mesh_url": f"/api/mesh/{analysis_id}",
        "mesh_layers": mesh_info["layers"],
        "glb_size_kb": round(mesh_info["glb_size_bytes"] / 1024.0, 1),
        **pred["metrics"],
    }

    (out_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result


@app.post("/api/predict/demo/{patient_id}")
def predict_demo_patient(patient_id: str, force: bool = False) -> JSONResponse:
    # Prevent path traversal
    if "/" in patient_id or "\\" in patient_id or ".." in patient_id:
        raise HTTPException(status_code=400, detail="Invalid patient_id.")

    patient_dir = DEMO_DIR / patient_id
    mods = _find_modality_files(patient_dir)
    if mods is None:
        raise HTTPException(
            status_code=404,
            detail=f"Demo patient '{patient_id}' not found or missing one of FLAIR/T1ce/T1/T2.",
        )

    cache_dir = CACHE_DIR / patient_id
    result_file = cache_dir / "result.json"
    glb_file = cache_dir / "scene.glb"
    vol_file = cache_dir / "volumes.npz"

    if not force and result_file.exists() and glb_file.exists() and vol_file.exists():
        cached_result = json.loads(result_file.read_text(encoding="utf-8"))
        cached_result["cached"] = True
        return JSONResponse(cached_result)

    result = _run_and_cache_analysis(
        analysis_id=patient_id,
        label=patient_id,
        flair_path=mods["flair"],
        t1ce_path=mods["t1ce"],
        t1_path=mods["t1"],
        t2_path=mods["t2"],
    )
    return JSONResponse(result)


@app.post("/api/predict/upload")
async def predict_uploaded_mri(
    flair: UploadFile = File(...),
    t1ce: UploadFile = File(...),
    t1: UploadFile = File(...),
    t2: UploadFile = File(...),
) -> JSONResponse:
    analysis_id = f"upload_{uuid.uuid4().hex[:10]}"
    tmp_dir = Path(tempfile.mkdtemp(prefix="brats_upload_"))
    try:
        saved: dict[str, Path] = {}
        for key, upload in [("flair", flair), ("t1ce", t1ce), ("t1", t1), ("t2", t2)]:
            suffix = ".nii.gz" if (upload.filename or "").lower().endswith(".nii.gz") else ".nii"
            dst = tmp_dir / f"{key}{suffix}"
            with dst.open("wb") as f:
                shutil.copyfileobj(upload.file, f)
            saved[key] = dst

        label = Path(flair.filename or analysis_id).name.replace(".nii.gz", "").replace("_flair", "")
        result = _run_and_cache_analysis(
            analysis_id=analysis_id,
            label=label or analysis_id,
            flair_path=saved["flair"],
            t1ce_path=saved["t1ce"],
            t1_path=saved["t1"],
            t2_path=saved["t2"],
        )
        return JSONResponse(result)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.get("/api/mesh/{analysis_id}")
def get_mesh_glb(analysis_id: str) -> FileResponse:
    if "/" in analysis_id or "\\" in analysis_id or ".." in analysis_id:
        raise HTTPException(status_code=400, detail="Invalid analysis_id.")
    glb_path = CACHE_DIR / analysis_id / "scene.glb"
    if not glb_path.exists():
        raise HTTPException(status_code=404, detail="3D mesh not found for this analysis_id.")
    return FileResponse(
        path=str(glb_path),
        media_type="model/gltf-binary",
        filename=f"{analysis_id}.glb",
    )


@app.get("/api/slice/{analysis_id}/{z_index}")
def get_axial_slice(analysis_id: str, z_index: int) -> JSONResponse:
    if "/" in analysis_id or "\\" in analysis_id or ".." in analysis_id:
        raise HTTPException(status_code=400, detail="Invalid analysis_id.")
    vol_path = CACHE_DIR / analysis_id / "volumes.npz"
    if not vol_path.exists():
        raise HTTPException(status_code=404, detail="Slice volume not found for this analysis_id.")
    payload = render_axial_slice(vol_path, z_index)
    return JSONResponse(payload)
