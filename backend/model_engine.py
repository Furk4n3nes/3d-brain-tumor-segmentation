from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Compatibility shim: PyTorch 2.16+ removed torch.jit.interface used by MONAI's dints module
if not hasattr(torch.jit, "interface"):
    torch.jit.interface = lambda obj: obj

from monai.inferers import sliding_window_inference
from monai.networks.layers import Norm
from monai.networks.nets import UNet
from monai.transforms import (
    Activations,
    AsDiscrete,
    Compose,
    CropForegroundd,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    NormalizeIntensityd,
    Orientationd,
    SpatialPadd,
)


class BrainTumorModelEngine:
    """3D Residual U-Net inference engine for BraTS 2021 multi-sequence MRI."""

    def __init__(self, weights_path: str | Path) -> None:
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Model weights not found: {self.weights_path}")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._build_model()
        state_dict = torch.load(
            str(self.weights_path),
            map_location=self.device,
            weights_only=True,
        )
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

        # Stage 1: Spatial preprocessing (preserves raw intensities for brain shell & 2D slices)
        self.spatial_transforms = Compose(
            [
                LoadImaged(keys=["image"]),
                EnsureChannelFirstd(keys="image"),
                Orientationd(keys=["image"], axcodes="RAS"),
                CropForegroundd(keys=["image"], source_key="image", allow_smaller=True),
                SpatialPadd(keys=["image"], spatial_size=(128, 128, 128)),
            ]
        )

        # Stage 2: Intensity normalization for model input
        self.intensity_transforms = Compose(
            [
                NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
                EnsureTyped(keys=["image"], dtype=torch.float32),
            ]
        )

        self.post_trans = Compose(
            [
                Activations(sigmoid=True),
                AsDiscrete(threshold=0.5),
            ]
        )

    @staticmethod
    def _build_model() -> UNet:
        return UNet(
            spatial_dims=3,
            in_channels=4,  # Order: [FLAIR, T1ce, T1, T2]
            out_channels=3,  # Order: [TC, WT, ET]
            channels=(32, 64, 128, 256, 512),
            strides=(2, 2, 2, 2),
            num_res_units=2,
            norm=Norm.INSTANCE,
        )

    def _run_sliding_window(self, inputs: torch.Tensor) -> torch.Tensor:
        """Run sliding window inference on CUDA (fp16) with automatic CPU fallback on OOM."""
        if self.device.type == "cuda":
            try:
                inputs_dev = inputs.to(self.device)
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        outputs = sliding_window_inference(
                            inputs=inputs_dev,
                            roi_size=(128, 128, 128),
                            sw_batch_size=1,
                            predictor=self.model,
                            overlap=0.5,
                        )
                outputs_cpu = outputs.detach().float().cpu()
                del inputs_dev, outputs
                torch.cuda.empty_cache()
                return outputs_cpu
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                self.device = torch.device("cpu")
                self.model.to(self.device)

        inputs_cpu = inputs.to("cpu")
        with torch.no_grad():
            outputs = sliding_window_inference(
                inputs=inputs_cpu,
                roi_size=(128, 128, 128),
                sw_batch_size=1,
                predictor=self.model,
                overlap=0.5,
            )
        return outputs.detach().float().cpu()

    def predict(
        self,
        flair_path: str | Path,
        t1ce_path: str | Path,
        t1_path: str | Path,
        t2_path: str | Path,
    ) -> dict[str, Any]:
        """Run end-to-end preprocessing and 3D U-Net inference on 4 MRI sequences."""
        t0 = time.perf_counter()

        # Exact required channel order: [FLAIR, T1ce, T1, T2]
        data = {
            "image": [
                str(flair_path),
                str(t1ce_path),
                str(t1_path),
                str(t2_path),
            ]
        }

        # Stage 1: spatial alignment + crop + pad
        spatial_out = self.spatial_transforms(data)
        raw_tensor = spatial_out["image"]
        raw_np = (
            raw_tensor.detach().cpu().numpy()
            if isinstance(raw_tensor, torch.Tensor)
            else np.asarray(raw_tensor)
        ).astype(np.float32)

        raw_flair = raw_np[0].copy()
        raw_t1ce = raw_np[1].copy()
        raw_t1 = raw_np[2].copy()

        # Brain shell mask in exact same (H, W, D) voxel space as prediction
        brain_mask = ((raw_flair > 0) | (raw_t1 > 0)).astype(np.uint8)

        # Stage 2: channel-wise nonzero normalization
        norm_out = self.intensity_transforms(spatial_out)
        img_tensor = norm_out["image"]
        if not isinstance(img_tensor, torch.Tensor):
            img_tensor = torch.as_tensor(img_tensor, dtype=torch.float32)
        inputs = img_tensor.unsqueeze(0)  # (1, 4, H, W, D)

        # Inference
        logits = self._run_sliding_window(inputs)
        pred = self.post_trans(logits[0]).numpy()  # (3, H, W, D) -> [TC, WT, ET]

        tc_mask = pred[0] > 0.5
        wt_mask = pred[1] > 0.5
        et_mask = pred[2] > 0.5

        # Mutually exclusive subregions for 3D & 2D visualization
        ncr_mask = tc_mask & (~et_mask)
        ed_mask = wt_mask & (~tc_mask)

        # Physical volumes (BraTS 2021 isotropic 1.0 mm³ -> 1000 voxels = 1 mL)
        wt_ml = round(float(np.count_nonzero(wt_mask)) / 1000.0, 2)
        tc_ml = round(float(np.count_nonzero(tc_mask)) / 1000.0, 2)
        et_ml = round(float(np.count_nonzero(et_mask)) / 1000.0, 2)
        ed_ml = round(float(np.count_nonzero(ed_mask)) / 1000.0, 2)
        ncr_ml = round(float(np.count_nonzero(ncr_mask)) / 1000.0, 2)

        # 3D tumor bounding box dimensions (mm) & best axial slice (Z)
        num_slices = int(wt_mask.shape[2])
        if np.any(wt_mask):
            coords = np.argwhere(wt_mask)
            mins = coords.min(axis=0)
            maxs = coords.max(axis=0)
            dims_mm = {
                "x": int(maxs[0] - mins[0] + 1),
                "y": int(maxs[1] - mins[1] + 1),
                "z": int(maxs[2] - mins[2] + 1),
            }
            slice_areas = wt_mask.sum(axis=(0, 1))
            best_slice_z = int(np.argmax(slice_areas))
        else:
            dims_mm = {"x": 0, "y": 0, "z": 0}
            best_slice_z = num_slices // 2

        elapsed_sec = round(time.perf_counter() - t0, 2)

        return {
            "brain_mask": brain_mask,
            "ed_mask": ed_mask.astype(np.uint8),
            "ncr_mask": ncr_mask.astype(np.uint8),
            "et_mask": et_mask.astype(np.uint8),
            "raw_flair": raw_flair,
            "raw_t1ce": raw_t1ce,
            "metrics": {
                "volumes_ml": {
                    "wt": wt_ml,
                    "tc": tc_ml,
                    "et": et_ml,
                    "ed": ed_ml,
                    "ncr": ncr_ml,
                },
                "dimensions_mm": dims_mm,
                "best_slice_z": best_slice_z,
                "num_slices": num_slices,
                "volume_shape": list(wt_mask.shape),
                "inference_sec": elapsed_sec,
                "device": str(self.device),
                "layers_present": {
                    "brain_shell": bool(np.any(brain_mask)),
                    "tumor_edema": bool(np.any(ed_mask)),
                    "tumor_core": bool(np.any(ncr_mask)),
                    "tumor_enhancing": bool(np.any(et_mask)),
                },
            },
        }
