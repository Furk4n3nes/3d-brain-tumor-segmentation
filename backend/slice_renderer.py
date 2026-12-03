from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
from PIL import Image


def _normalize_slice_to_uint8(vol: np.ndarray, z_idx: int) -> np.ndarray:
    """Normalize a 2D axial MRI slice to 0-255 using robust nonzero percentiles."""
    sl = vol[:, :, z_idx].astype(np.float32)
    nonzero = vol[vol > 0]
    if nonzero.size > 0:
        p1, p99 = np.percentile(nonzero, [1.0, 99.5])
        if p99 > p1:
            sl = np.clip((sl - p1) / (p99 - p1), 0.0, 1.0)
        else:
            sl = np.zeros_like(sl)
    else:
        sl = np.zeros_like(sl)
    # Rotate 90° CCW so anterior is at top in standard radiological axial view
    return np.rot90((sl * 255.0).astype(np.uint8), k=1)


def _encode_png_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def render_axial_slice(volumes_npz_path: str | Path, z_index: int) -> dict[str, str | int]:
    """Render FLAIR, T1ce, and FLAIR+Tumor Mask overlay PNGs for axial slice z_index."""
    with np.load(volumes_npz_path) as data:
        flair = data["raw_flair"]
        t1ce = data["raw_t1ce"]
        ed_mask = data["ed_mask"]
        ncr_mask = data["ncr_mask"]
        et_mask = data["et_mask"]

    num_slices = int(flair.shape[2])
    z = max(0, min(int(z_index), num_slices - 1))

    flair_u8 = _normalize_slice_to_uint8(flair, z)
    t1ce_u8 = _normalize_slice_to_uint8(t1ce, z)

    ed_2d = np.rot90(ed_mask[:, :, z] > 0, k=1)
    ncr_2d = np.rot90(ncr_mask[:, :, z] > 0, k=1)
    et_2d = np.rot90(et_mask[:, :, z] > 0, k=1)

    # Build RGB overlay on FLAIR
    rgb = np.stack([flair_u8, flair_u8, flair_u8], axis=-1).astype(np.float32)

    # Colors matching 3D scene: Edema (#10B981), Core/NCR (#EF233C), Enhancing (#FFB703)
    if np.any(ed_2d):
        alpha = 0.52
        rgb[ed_2d] = rgb[ed_2d] * (1.0 - alpha) + np.array([16.0, 185.0, 129.0]) * alpha
    if np.any(ncr_2d):
        alpha = 0.72
        rgb[ncr_2d] = rgb[ncr_2d] * (1.0 - alpha) + np.array([239.0, 35.0, 60.0]) * alpha
    if np.any(et_2d):
        alpha = 0.85
        rgb[et_2d] = rgb[et_2d] * (1.0 - alpha) + np.array([255.0, 183.0, 3.0]) * alpha

    overlay_u8 = np.clip(rgb, 0, 255).astype(np.uint8)

    flair_img = Image.fromarray(flair_u8, mode="L")
    t1ce_img = Image.fromarray(t1ce_u8, mode="L")
    overlay_img = Image.fromarray(overlay_u8, mode="RGB")

    return {
        "z_index": z,
        "num_slices": num_slices,
        "flair": _encode_png_base64(flair_img),
        "t1ce": _encode_png_base64(t1ce_img),
        "overlay": _encode_png_base64(overlay_img),
        "slice_tumor_voxels": {
            "ed": int(np.count_nonzero(ed_2d)),
            "ncr": int(np.count_nonzero(ncr_2d)),
            "et": int(np.count_nonzero(et_2d)),
        },
    }
