from __future__ import annotations

import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from backend.model_engine import BrainTumorModelEngine
from monai.transforms import (
    Compose,
    CropForegroundd,
    EnsureChannelFirstd,
    LoadImaged,
    Orientationd,
    SpatialPadd,
)

ASSETS_DIR = ROOT_DIR / "assets"
DEMO_DIR = ROOT_DIR / "demo_patients"
WEIGHTS_PATH = ROOT_DIR / "best_3d_unet.pth"
TRAINING_LOG = ROOT_DIR / "training_log.csv"
TEST_RESULTS = ROOT_DIR / "test_results.csv"

ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def _norm_u8(vol: np.ndarray, z: int) -> np.ndarray:
    sl = vol[:, :, z].astype(np.float32)
    nz = vol[vol > 0]
    if nz.size > 0:
        p1, p99 = np.percentile(nz, [1.0, 99.5])
        sl = np.clip((sl - p1) / (p99 - p1), 0.0, 1.0) if p99 > p1 else np.zeros_like(sl)
    else:
        sl = np.zeros_like(sl)
    return np.rot90((sl * 255.0).astype(np.uint8), k=1)


def _overlay_mask(base_u8: np.ndarray, ed: np.ndarray, ncr: np.ndarray, et: np.ndarray) -> np.ndarray:
    rgb = np.stack([base_u8, base_u8, base_u8], axis=-1).astype(np.float32)
    if np.any(ed):
        rgb[ed] = rgb[ed] * 0.48 + np.array([16.0, 185.0, 129.0]) * 0.52
    if np.any(ncr):
        rgb[ncr] = rgb[ncr] * 0.28 + np.array([239.0, 35.0, 60.0]) * 0.72
    if np.any(et):
        rgb[et] = rgb[et] * 0.15 + np.array([255.0, 183.0, 3.0]) * 0.85
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _overlay_diff(base_u8: np.ndarray, gt_wt: np.ndarray, pred_wt: np.ndarray) -> np.ndarray:
    rgb = np.stack([base_u8, base_u8, base_u8], axis=-1).astype(np.float32)
    tp = gt_wt & pred_wt
    fn = gt_wt & (~pred_wt)
    fp = (~gt_wt) & pred_wt
    if np.any(tp):
        rgb[tp] = rgb[tp] * 0.35 + np.array([34.0, 197.0, 94.0]) * 0.65
    if np.any(fn):
        rgb[fn] = rgb[fn] * 0.25 + np.array([239.0, 68.0, 68.0]) * 0.75
    if np.any(fp):
        rgb[fp] = rgb[fp] * 0.25 + np.array([59.0, 130.0, 246.0]) * 0.75
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _load_gt_aligned(pdir: Path, pid: str) -> np.ndarray:
    """Load _seg.nii.gz aligned through the exact same spatial transforms as image."""
    tf = Compose(
        [
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            CropForegroundd(keys=["image", "label"], source_key="image", allow_smaller=True),
            SpatialPadd(keys=["image", "label"], spatial_size=(128, 128, 128)),
        ]
    )
    out = tf(
        {
            "image": [
                str(pdir / f"{pid}_flair.nii.gz"),
                str(pdir / f"{pid}_t1ce.nii.gz"),
                str(pdir / f"{pid}_t1.nii.gz"),
                str(pdir / f"{pid}_t2.nii.gz"),
            ],
            "label": str(pdir / f"{pid}_seg.nii.gz"),
        }
    )
    return np.asarray(out["label"][0], dtype=np.int16)


def generate_mri_slice_sweep_gif(pid: str, pred: dict) -> Path:
    """1. assets/mri_slice_sweep.gif — Axial sweep from bottom to top (< 5 MB)."""
    flair = pred["raw_flair"]
    t1ce = pred["raw_t1ce"]
    ed_m = pred["ed_mask"] > 0
    ncr_m = pred["ncr_mask"] > 0
    et_m = pred["et_mask"] > 0
    brain_m = pred["brain_mask"] > 0

    nz_z = np.where(brain_m.sum(axis=(0, 1)) > 200)[0]
    z_start = int(nz_z[0]) + 4 if len(nz_z) > 16 else 0
    z_end = int(nz_z[-1]) - 4 if len(nz_z) > 16 else flair.shape[2] - 1
    z_indices = list(range(z_start, z_end + 1, 2))
    total_z = flair.shape[2]

    panel_size = 240
    pad = 14
    header_h = 44
    footer_h = 40
    w = pad * 4 + panel_size * 3
    h = header_h + panel_size + footer_h

    frames: list[Image.Image] = []
    for idx, z in enumerate(z_indices):
        fl_u8 = _norm_u8(flair, z)
        t1c_u8 = _norm_u8(t1ce, z)
        ov_u8 = _overlay_mask(
            fl_u8,
            np.rot90(ed_m[:, :, z], 1),
            np.rot90(ncr_m[:, :, z], 1),
            np.rot90(et_m[:, :, z], 1),
        )

        canvas = Image.new("RGB", (w, h), (11, 17, 32))
        draw = ImageDraw.Draw(canvas)

        # Header
        draw.text((pad, 13), f"{pid}  |  3B Residual U-Net Canli Aksiyal Tarama", fill=(248, 250, 252))
        draw.text((w - 155, 13), f"Kesit Z: {z:03d} / {total_z - 1}", fill=(255, 183, 3))

        panels = [
            (Image.fromarray(fl_u8).convert("RGB"), "1. FLAIR"),
            (Image.fromarray(t1c_u8).convert("RGB"), "2. T1ce"),
            (Image.fromarray(ov_u8), "3. FLAIR + 3B U-Net"),
        ]
        for i, (img, label) in enumerate(panels):
            x0 = pad + i * (panel_size + pad)
            y0 = header_h
            resized = img.resize((panel_size, panel_size), Image.Resampling.BILINEAR)
            canvas.paste(resized, (x0, y0))
            draw.rectangle([x0, y0, x0 + panel_size - 1, y0 + panel_size - 1], outline=(36, 50, 75), width=1)
            draw.rectangle([x0 + 6, y0 + 6, x0 + 132, y0 + 24], fill=(11, 17, 32))
            draw.text((x0 + 10, y0 + 9), label, fill=(226, 232, 240))

        # Progress bar & Legend
        bar_y = header_h + panel_size + 10
        bar_w = w - 2 * pad
        draw.rectangle([pad, bar_y, pad + bar_w, bar_y + 5], fill=(30, 41, 59))
        prog = int(bar_w * (idx + 1) / max(1, len(z_indices)))
        draw.rectangle([pad, bar_y, pad + prog, bar_y + 5], fill=(255, 183, 3))

        leg_y = bar_y + 11
        draw.ellipse([pad, leg_y + 2, pad + 8, leg_y + 10], fill=(16, 185, 129))
        draw.text((pad + 13, leg_y), "Odem (ED)", fill=(203, 213, 225))
        draw.ellipse([pad + 95, leg_y + 2, pad + 103, leg_y + 10], fill=(239, 35, 60))
        draw.text((pad + 108, leg_y), "Cekirdek (NCR)", fill=(203, 213, 225))
        draw.ellipse([pad + 215, leg_y + 2, pad + 223, leg_y + 10], fill=(255, 183, 3))
        draw.text((pad + 228, leg_y), "Aktif Tumor (ET)", fill=(203, 213, 225))

        frames.append(canvas.convert("P", palette=Image.Palette.ADAPTIVE, colors=128))

    out_path = ASSETS_DIR / "mri_slice_sweep.gif"
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=90,  # ~11 FPS
        loop=0,
        optimize=True,
    )
    print(f"Saved {out_path.name}: {out_path.stat().st_size / (1024 * 1024):.2f} MB ({len(frames)} frames)")
    return out_path


def generate_3d_turntable_gif(pid: str, pred: dict) -> Path:
    """2. assets/3d_brain_turntable.gif — 360-degree rotating transparent 3D brain & tumor (< 5 MB)."""
    def _surf(mask: np.ndarray, sigma: float, step: int):
        if not np.any(mask):
            return None
        padded = np.pad(mask.astype(np.float32), 1, mode="constant")
        sm = gaussian_filter(padded, sigma=sigma)
        level = 0.5 if sm.max() > 0.55 else sm.max() * 0.5
        verts, faces, _, _ = marching_cubes(sm, level=level, step_size=step)
        return verts - 1.0, faces

    b_v, b_f = _surf(pred["brain_mask"], sigma=1.2, step=4)
    center = b_v.mean(axis=0)
    scale = 2.0 / float(np.max(b_v.max(axis=0) - b_v.min(axis=0)))

    def _norm_v(v):
        return (v - center) * scale

    b_v = _norm_v(b_v)
    layers = [
        (b_v, b_f, (0.78, 0.84, 0.92, 0.14), (0.65, 0.75, 0.88, 0.03)),
    ]
    for mask, rgba in [
        (pred["ed_mask"], (0.06, 0.73, 0.51, 0.42)),
        (pred["ncr_mask"], (0.94, 0.14, 0.24, 0.85)),
        (pred["et_mask"], (1.00, 0.72, 0.01, 0.95)),
    ]:
        s = _surf(mask, sigma=0.8, step=2)
        if s is not None:
            layers.append((_norm_v(s[0]), s[1], rgba, None))

    fig = plt.figure(figsize=(6.4, 5.4), dpi=100, facecolor="#0B1120")
    ax = fig.add_subplot(111, projection="3d", facecolor="#0B1120")
    ax.set_axis_off()
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_zlim(-0.95, 0.95)
    ax.set_box_aspect((1, 1, 0.9))

    for verts, faces, fc, ec in layers:
        poly = Poly3DCollection(verts[faces], linewidths=0.1 if ec else 0.0)
        poly.set_facecolor(fc)
        if ec:
            poly.set_edgecolor(ec)
        ax.add_collection3d(poly)

    fig.suptitle(
        f"{pid} — 3B Seffaf Beyin & Tumor Alt Bolgeleri (360°)",
        color="#F8FAFC",
        fontsize=11,
        fontweight="bold",
        y=0.95,
    )
    legend_handles = [
        Patch(facecolor="#CBD5E1", alpha=0.4, label="Beyin Kabugu"),
        Patch(facecolor="#10B981", label="Odem (ED)"),
        Patch(facecolor="#EF233C", label="Cekirdek (NCR)"),
        Patch(facecolor="#FFB703", label="Aktif Tumor (ET)"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=4,
        frameon=False,
        labelcolor="#E2E8F0",
        fontsize=8.5,
    )
    plt.subplots_adjust(left=0, right=1, top=0.92, bottom=0.05)

    frames: list[Image.Image] = []
    for azim in range(0, 360, 10):
        ax.view_init(elev=18, azim=azim)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor="#0B1120", dpi=100)
        buf.seek(0)
        im = Image.open(buf).convert("RGB")
        frames.append(im.convert("P", palette=Image.Palette.ADAPTIVE, colors=128))
    plt.close(fig)

    out_path = ASSETS_DIR / "3d_brain_turntable.gif"
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=85,  # ~12 FPS
        loop=0,
        optimize=True,
    )
    print(f"Saved {out_path.name}: {out_path.stat().st_size / (1024 * 1024):.2f} MB ({len(frames)} frames)")
    return out_path


def generate_cases_comparison_png(preds: dict[str, dict]) -> Path:
    """3. assets/cases_comparison.png — 4x5 comparison grid (Success & Hard cases)."""
    tdf = pd.read_csv(TEST_RESULTS).set_index("patient_id")
    order = ["BraTS2021_01374", "BraTS2021_01564", "BraTS2021_01313", "BraTS2021_01502"]
    col_titles = [
        "1. FLAIR",
        "2. T1ce",
        "3. Gercek Maske (Doktor)",
        "4. Model Tahmini (3B U-Net)",
        "5. Fark Haritasi (WT)",
    ]

    fig, axes = plt.subplots(4, 5, figsize=(18, 14.5), facecolor="#0B1120")
    plt.subplots_adjust(left=0.02, right=0.98, top=0.91, bottom=0.04, wspace=0.06, hspace=0.26)

    fig.suptitle(
        "BraTS 2021 Bagimsiz Test Vakalari — Doktor Maskesi vs. 3B Residual U-Net Fark Analizi",
        color="#F8FAFC",
        fontsize=15,
        fontweight="bold",
        y=0.965,
    )

    for r_idx, pid in enumerate(order):
        pred = preds[pid]
        gt = _load_gt_aligned(DEMO_DIR / pid, pid)
        z = pred["metrics"]["best_slice_z"]

        fl_u8 = _norm_u8(pred["raw_flair"], z)
        t1c_u8 = _norm_u8(pred["raw_t1ce"], z)

        gt_sl = np.rot90(gt[:, :, z], 1)
        gt_ed = gt_sl == 2
        gt_ncr = gt_sl == 1
        gt_et = (gt_sl == 4) | (gt_sl == 3)
        gt_wt = gt_ed | gt_ncr | gt_et
        gt_ov = _overlay_mask(fl_u8, gt_ed, gt_ncr, gt_et)

        pr_ed = np.rot90(pred["ed_mask"][:, :, z] > 0, 1)
        pr_ncr = np.rot90(pred["ncr_mask"][:, :, z] > 0, 1)
        pr_et = np.rot90(pred["et_mask"][:, :, z] > 0, 1)
        pr_wt = pr_ed | pr_ncr | pr_et
        pr_ov = _overlay_mask(fl_u8, pr_ed, pr_ncr, pr_et)

        diff_ov = _overlay_diff(fl_u8, gt_wt, pr_wt)

        imgs = [fl_u8, t1c_u8, gt_ov, pr_ov, diff_ov]
        row = tdf.loc[pid]
        row_header = (
            f"{pid} (Kesit Z={z})  |  Mean Dice: {row['mean_dice']:.4f} "
            f"(WT: {row['dice_wt']:.3f}, TC: {row['dice_tc']:.3f}, ET: {row['dice_et']:.3f})  |  "
            f"Hacim: Gercek {row['true_wt_ml']:.2f} mL vs Tahmin {row['pred_wt_ml']:.2f} mL"
        )

        for c_idx, img in enumerate(imgs):
            ax = axes[r_idx, c_idx]
            ax.set_facecolor("#0B1120")
            ax.imshow(img, cmap="gray" if img.ndim == 2 else None)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#24324B")
                sp.set_linewidth(1.0)
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], color="#E2E8F0", fontsize=11, fontweight="bold", pad=8)

        # Row banner centered above the 5 columns
        bbox_left = axes[r_idx, 0].get_position()
        bbox_right = axes[r_idx, 4].get_position()
        cx = (bbox_left.x0 + bbox_right.x1) / 2.0
        cy = bbox_left.y1 + (0.022 if r_idx == 0 else 0.008)
        if r_idx > 0:
            fig.text(cx, cy, row_header, ha="center", va="bottom", color="#FFE08A", fontsize=10.5, fontweight="bold")
        else:
            fig.text(cx, 0.935, row_header, ha="center", va="bottom", color="#FFE08A", fontsize=10.5, fontweight="bold")

    legend_handles = [
        Patch(facecolor="#10B981", label="Odem (ED)"),
        Patch(facecolor="#EF233C", label="Cekirdek (NCR)"),
        Patch(facecolor="#FFB703", label="Aktif Tumor (ET)"),
        Patch(facecolor="#22C55E", label="Fark: Dogru (TP)"),
        Patch(facecolor="#EF4444", label="Fark: Eksik (FN)"),
        Patch(facecolor="#3B82F6", label="Fark: Fazla (FP)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=6,
        frameon=False,
        labelcolor="#E2E8F0",
        fontsize=10,
        bbox_to_anchor=(0.5, 0.005),
    )

    out_path = ASSETS_DIR / "cases_comparison.png"
    fig.savefig(out_path, dpi=150, facecolor="#0B1120")
    plt.close(fig)
    print(f"Saved {out_path.name}: {out_path.stat().st_size / (1024 * 1024):.2f} MB")
    return out_path


def generate_training_curves_png() -> Path:
    """4. assets/training_curves.png — 50-epoch Loss & Validation Dice curves."""
    df = pd.read_csv(TRAINING_LOG)
    val_df = df.dropna(subset=["mean_dice"])
    best_row = val_df.loc[val_df["mean_dice"].idxmax()]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), dpi=160, facecolor="#FAF7F2")
    for ax in (ax1, ax2):
        ax.set_facecolor("#FFFFFF")
        ax.grid(True, color="#E5DDD0", linestyle="--", linewidth=0.7, alpha=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#CFC5B4")

    # Left: Train Loss
    ax1.plot(df["epoch"], df["train_loss"], color="#183A63", linewidth=2.4, label="Train DiceCE Loss")
    ax1.fill_between(df["epoch"], df["train_loss"], alpha=0.12, color="#183A63")
    ax1.set_title("Egitim Kaybi (DiceCELoss) — Epoch 1 -> 50", fontsize=12, fontweight="bold", color="#1E242B", pad=10)
    ax1.set_xlabel("Epoch", color="#5A6472", fontweight="bold")
    ax1.set_ylabel("Loss", color="#5A6472", fontweight="bold")
    ax1.legend(frameon=False, loc="upper right")

    # Right: Validation Dice
    ax2.plot(val_df["epoch"], val_df["mean_dice"], color="#183A63", linewidth=2.6, marker="o", markersize=4, label="Mean Dice")
    ax2.plot(val_df["epoch"], val_df["dice_wt"], color="#10B981", linewidth=2.0, label="WT (Tum Tumor)")
    ax2.plot(val_df["epoch"], val_df["dice_tc"], color="#EF233C", linewidth=2.0, label="TC (Cekirdek)")
    ax2.plot(val_df["epoch"], val_df["dice_et"], color="#C87D32", linewidth=2.0, label="ET (Aktif Tumor)")

    ax2.scatter([best_row["epoch"]], [best_row["mean_dice"]], color="#183A63", s=70, zorder=6)
    ax2.annotate(
        f"En Iyi: Epoch {int(best_row['epoch'])}\nMean Dice = {best_row['mean_dice']:.4f}",
        xy=(best_row["epoch"], best_row["mean_dice"]),
        xytext=(best_row["epoch"] - 16, best_row["mean_dice"] - 0.16),
        arrowprops=dict(arrowstyle="->", color="#183A63", lw=1.4),
        fontsize=9.5,
        fontweight="bold",
        color="#183A63",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFBF4", edgecolor="#C87D32"),
    )

    ax2.set_title("Dogrulama Dice Skorlari (WT / TC / ET / Mean)", fontsize=12, fontweight="bold", color="#1E242B", pad=10)
    ax2.set_xlabel("Epoch", color="#5A6472", fontweight="bold")
    ax2.set_ylabel("Dice Skoru", color="#5A6472", fontweight="bold")
    ax2.set_ylim(0.0, 1.02)
    ax2.legend(frameon=False, loc="lower right")

    plt.tight_layout(pad=2.0)
    out_path = ASSETS_DIR / "training_curves.png"
    fig.savefig(out_path, dpi=160, facecolor="#FAF7F2")
    plt.close(fig)
    print(f"Saved {out_path.name}: {out_path.stat().st_size / (1024 * 1024):.2f} MB")
    return out_path


def main() -> None:
    print("Loading 3D Residual U-Net...")
    engine = BrainTumorModelEngine(WEIGHTS_PATH)

    demo_ids = ["BraTS2021_01374", "BraTS2021_01564", "BraTS2021_01313", "BraTS2021_01502"]
    preds: dict[str, dict] = {}
    for pid in demo_ids:
        pdir = DEMO_DIR / pid
        print(f"Running 3D inference for {pid}...")
        preds[pid] = engine.predict(
            flair_path=pdir / f"{pid}_flair.nii.gz",
            t1ce_path=pdir / f"{pid}_t1ce.nii.gz",
            t1_path=pdir / f"{pid}_t1.nii.gz",
            t2_path=pdir / f"{pid}_t2.nii.gz",
        )

    generate_mri_slice_sweep_gif("BraTS2021_01374", preds["BraTS2021_01374"])
    generate_3d_turntable_gif("BraTS2021_01374", preds["BraTS2021_01374"])
    generate_cases_comparison_png(preds)
    generate_training_curves_png()
    print("All README assets generated successfully!")


if __name__ == "__main__":
    main()
