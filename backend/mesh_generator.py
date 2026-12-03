from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes


def _extract_surface(
    mask: np.ndarray,
    sigma: float,
    step_size: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Smooth a binary 3D mask and extract a watertight surface via Marching Cubes."""
    if mask is None or not np.any(mask):
        return None

    # Pad by 1 voxel on all sides so surfaces touching the volume boundary close cleanly
    padded = np.pad(mask.astype(np.float32), pad_width=1, mode="constant", constant_values=0.0)
    smoothed = gaussian_filter(padded, sigma=sigma)

    max_val = float(smoothed.max())
    if max_val <= 1e-4:
        return None

    level = 0.5 if max_val > 0.55 else max_val * 0.5
    try:
        verts, faces, _, _ = marching_cubes(smoothed, level=level, step_size=step_size)
    except (ValueError, RuntimeError):
        return None

    if len(verts) == 0 or len(faces) == 0:
        return None

    # Remove the 1-voxel pad offset so all layers share the exact original voxel coordinates
    verts = verts - 1.0
    return verts, faces


def generate_brain_tumor_glb(
    brain_mask: np.ndarray,
    ed_mask: np.ndarray,
    ncr_mask: np.ndarray,
    et_mask: np.ndarray,
    output_path: str | Path,
) -> dict[str, Any]:
    """
    Generate a single centered & aligned GLB file containing:
      - brain_shell      (step_size=2, sigma=1.0)
      - tumor_edema      (step_size=1, sigma=0.8)
      - tumor_core       (step_size=1, sigma=0.8)
      - tumor_enhancing  (step_size=1, sigma=0.8)

    All four meshes use the EXACT SAME centering and scaling transform computed
    from brain_shell so the tumor sits at its exact millimeter anatomical location.
    """
    brain_surf = _extract_surface(brain_mask, sigma=1.0, step_size=2)
    if brain_surf is None:
        raise ValueError("Brain shell surface could not be extracted from empty mask.")

    brain_verts, brain_faces = brain_surf

    # Critical alignment rule: compute center & scale once from brain_shell
    center = brain_verts.mean(axis=0)
    extent = brain_verts.max(axis=0) - brain_verts.min(axis=0)
    max_extent = float(np.max(extent))
    scale = 2.0 / max_extent if max_extent > 0 else 1.0

    def _transform(v: np.ndarray) -> np.ndarray:
        return (v - center) * scale

    scene = trimesh.Scene()
    layer_stats: dict[str, dict[str, int]] = {}

    # 1. Brain shell
    brain_mesh = trimesh.Trimesh(
        vertices=_transform(brain_verts),
        faces=brain_faces,
        process=False,
    )
    scene.add_geometry(brain_mesh, node_name="brain_shell", geom_name="brain_shell")
    layer_stats["brain_shell"] = {
        "vertices": int(len(brain_verts)),
        "faces": int(len(brain_faces)),
    }

    # 2-4. Tumor subregions (skip gracefully if empty)
    tumor_specs = [
        ("tumor_edema", ed_mask),
        ("tumor_core", ncr_mask),
        ("tumor_enhancing", et_mask),
    ]

    for layer_name, mask in tumor_specs:
        surf = _extract_surface(mask, sigma=0.8, step_size=1)
        if surf is None:
            continue
        verts, faces = surf
        mesh = trimesh.Trimesh(
            vertices=_transform(verts),
            faces=faces,
            process=False,
        )
        scene.add_geometry(mesh, node_name=layer_name, geom_name=layer_name)
        layer_stats[layer_name] = {
            "vertices": int(len(verts)),
            "faces": int(len(faces)),
        }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    glb_bytes = scene.export(file_type="glb")
    out.write_bytes(glb_bytes)

    return {
        "glb_path": str(out),
        "glb_size_bytes": len(glb_bytes),
        "layers": layer_stats,
    }
