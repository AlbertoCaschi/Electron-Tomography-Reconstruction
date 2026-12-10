import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset
import mrcfile

from cDDPM_v2.config import CONFIG, get_ablation_config
from cDDPM_v2.physics.operators import TomographyOperator, PyTorchTomographyOperator


DATA_CONFIGURATIONS = {
    "standard":      {"max_tilt": 50.0, "num_proj": 21},  # 5° step
    "sparse_view":   {"max_tilt": 50.0, "num_proj": 6},   # 20° step
    "degraded":      {"max_tilt": 40.0, "num_proj": 9},   # 10° step
    "extreme_wedge": {"max_tilt": 20.0, "num_proj": 9},   # 5° step
    "worst_case":    {"max_tilt": 10.0, "num_proj": 5},   # 5° step
}


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def normalize_to_ddpm_range(image):
    """Min-max scales a 2D numpy image to [-1, 1]."""
    img_min, img_max = image.min(), image.max()
    if img_max - img_min < 1e-6:
        return np.full_like(image, -1.0, dtype=np.float32)
    img_norm = (image - img_min) / (img_max - img_min)
    return ((img_norm * 2.0) - 1.0).astype(np.float32)


def center_crop_np(image, target_h, target_w):
    """Center-crops a 2D numpy array to (target_h, target_w) if larger."""
    h, w = image.shape
    if h > target_h or w > target_w:
        sy = (h - target_h) // 2
        sx = (w - target_w) // 2
        return image[sy : sy + target_h, sx : sx + target_w]
    return image


class AblationTestDataset(Dataset):
    """
    Standalone evaluation dataset for ablation studies.
    - Reads raw full-angle .mrc sinograms from `test_dir` with 1-to-1 deterministic ordering.
    - Applies no augmentations and no multi-view expansion.
    - Computes GT, limited-angle sinogram, SIRT/FBP conditioning, and uncertainty map
      on the fly for the selected DATA_CONFIGURATION regime.
    """

    def __init__(
        self,
        config=CONFIG,
        data_configuration="standard",
        test_dir=None,
        device=None,
        cache_in_memory=True,
    ):
        if data_configuration not in DATA_CONFIGURATIONS:
            raise ValueError(
                f"Unknown data_configuration '{data_configuration}'. "
                f"Choose from: {list(DATA_CONFIGURATIONS.keys())}"
            )

        self.config = config
        self.data_configuration = data_configuration
        self.regime = DATA_CONFIGURATIONS[data_configuration]
        self.max_tilt = float(self.regime["max_tilt"])
        self.num_proj = int(self.regime["num_proj"])
        self.angles_deg = np.linspace(-self.max_tilt, self.max_tilt, self.num_proj)

        abl = get_ablation_config(config)
        self.conditioning_type = abl["conditioning_type"]
        self.use_uncertainty_map = abl["use_uncertainty_map"]

        if test_dir is None:
            test_dir = os.path.join(
                config["ablations"]["ablations_dir"], "data", "test_samples"
            )
        self.test_dir = test_dir
        self.file_paths = sorted(glob.glob(os.path.join(self.test_dir, "*.mrc")))

        if len(self.file_paths) == 0:
            raise FileNotFoundError(
                f"No .mrc files found in {self.test_dir}. "
                "Place your 50 raw test sinograms there before running evaluation."
            )

        self.target_h, self.target_w = config["data"]["image_dims"]
        self.noise_threshold = config["data"]["noise_threshold"]
        self.sirt_iterations = config["physics"]["SIRT_iterations"]

        self.use_gpu = config["physics"].get("use_gpu", False)
        self.device = (device or get_device()) if self.use_gpu else torch.device("cpu")

        if self.use_gpu:
            self.physics_operator = PyTorchTomographyOperator(
                config["physics"]["detector_pixels"], self.device
            )
        else:
            self.physics_operator = TomographyOperator(config["physics"])

        raw_start, raw_end, raw_step = config["physics"]["raw_angles"]
        self.raw_start = raw_start
        self.raw_end = raw_end
        self.full_angles = np.arange(raw_start, raw_end + raw_step, raw_step)

        self.cache_in_memory = cache_in_memory
        self._cache = {}

    def __len__(self):
        return len(self.file_paths)

    def _compute_gt(self, raw_sinogram):
        """Reconstructs and standardizes the [0, 1] ground truth from a full-angle sinogram."""
        if raw_sinogram.shape[0] == len(self.full_angles):
            raw_sinogram = raw_sinogram.T

        num_angles = raw_sinogram.shape[1]
        current_angles = (
            np.linspace(self.raw_start, self.raw_end, num_angles)
            if len(self.full_angles) != num_angles
            else self.full_angles
        )

        if self.use_gpu:
            sino_t = (
                torch.from_numpy(raw_sinogram)
                .unsqueeze(0)
                .unsqueeze(0)
                .to(self.device, dtype=torch.float32)
            )
            x_0_np = (
                self.physics_operator.filtered_back_project(sino_t, current_angles)
                .squeeze()
                .cpu()
                .numpy()
            )
        else:
            x_0_np = self.physics_operator.filtered_back_project(
                raw_sinogram, current_angles
            )

        x_0_np = np.clip(x_0_np, a_min=0.0, a_max=None)

        pad_h = max(0, self.target_h - x_0_np.shape[0])
        pad_w = max(0, self.target_w - x_0_np.shape[1])
        pad_top, pad_left = pad_h // 2, pad_w // 2
        x_0_padded = np.pad(
            x_0_np,
            ((pad_top, pad_h - pad_top), (pad_left, pad_w - pad_left)),
            mode="constant",
            constant_values=0.0,
        )
        x_0_padded = center_crop_np(x_0_padded, self.target_h, self.target_w)

        g_min, g_max = x_0_padded.min(), x_0_padded.max()
        if g_max - g_min > 1e-6:
            gt_01 = (x_0_padded - g_min) / (g_max - g_min)
        else:
            gt_01 = np.zeros_like(x_0_padded, dtype=np.float32)

        if self.noise_threshold > 0:
            gt_01 = np.where(gt_01 < self.noise_threshold, 0.0, gt_01)

        return np.ascontiguousarray(gt_01, dtype=np.float32)

    def _compute_uncertainty_map(self, limited_sino_tensor, limited_sino_np):
        """Computes the [-1, 1] per-projection back-projection variance map."""
        if self.use_gpu:
            angles_t = torch.tensor(self.angles_deg, device=self.device, dtype=torch.float32)
            b_maps = []
            for i in range(self.num_proj):
                angle = angles_t[i : i + 1]
                sino_slice = limited_sino_tensor[:, :, :, i : i + 1]
                b_i = self.physics_operator.back_project(sino_slice, angle)
                hb, wb = b_i.shape[2], b_i.shape[3]
                if hb > self.target_h or wb > self.target_w:
                    sy = (hb - self.target_h) // 2
                    sx = (wb - self.target_w) // 2
                    b_i = b_i[:, :, sy : sy + self.target_h, sx : sx + self.target_w]
                b_maps.append(b_i)

            b_maps_t = torch.cat(b_maps, dim=0)
            var_map = torch.var(b_maps_t, dim=0, keepdim=True)
            v_min, v_max = var_map.min(), var_map.max()
            if v_max - v_min > 1e-8:
                u_map = (var_map - v_min) / (v_max - v_min)
            else:
                u_map = torch.zeros_like(var_map)
            u_np = u_map.squeeze().cpu().numpy()
        else:
            b_maps = []
            for i in range(self.num_proj):
                angle = np.array([self.angles_deg[i]])
                sino_slice = limited_sino_np[:, i : i + 1]
                b_i = self.physics_operator.back_project(sino_slice, angle)
                b_i = center_crop_np(b_i, self.target_h, self.target_w)
                b_maps.append(b_i)

            var_map = np.var(np.stack(b_maps, axis=0), axis=0)
            v_min, v_max = var_map.min(), var_map.max()
            if v_max - v_min > 1e-8:
                u_np = (var_map - v_min) / (v_max - v_min)
            else:
                u_np = np.zeros_like(var_map, dtype=np.float32)

        u_ddpm = (np.clip(u_np, 0.0, 1.0) * 2.0) - 1.0
        return torch.from_numpy(np.ascontiguousarray(u_ddpm, dtype=np.float32)).unsqueeze(0)

    def __getitem__(self, idx):
        if self.cache_in_memory and idx in self._cache:
            return self._cache[idx]

        file_path = self.file_paths[idx]
        file_name = os.path.basename(file_path)

        with mrcfile.open(file_path, permissive=True) as mrc:
            raw_sinogram = np.squeeze(mrc.data).astype(np.float32).copy()

        # Ground Truth in [0, 1] (array) and [-1, 1] (tensor)
        gt_01 = self._compute_gt(raw_sinogram)
        x_0_tensor = torch.from_numpy((gt_01 * 2.0) - 1.0).unsqueeze(0)

        # Limited sinogram
        if self.use_gpu:
            gt_t = (
                torch.from_numpy(gt_01)
                .unsqueeze(0)
                .unsqueeze(0)
                .to(self.device, dtype=torch.float32)
            )
            limited_sino_tensor = self.physics_operator.forward_project(gt_t, self.angles_deg)
            limited_sino_np = limited_sino_tensor.squeeze().cpu().numpy()
        else:
            limited_sino_tensor = None
            limited_sino_np = self.physics_operator.forward_project(gt_01, self.angles_deg)

        # Conditioning image (FBP or SIRT)
        if self.conditioning_type == "fbp":
            if self.use_gpu:
                x_cond_np = (
                    self.physics_operator.filtered_back_project(
                        limited_sino_tensor, self.angles_deg
                    )
                    .squeeze()
                    .cpu()
                    .numpy()
                )
            else:
                x_cond_np = self.physics_operator.filtered_back_project(
                    limited_sino_np, self.angles_deg
                )
            x_cond_np = np.clip(x_cond_np, a_min=0.0, a_max=None)
        else:
            if self.use_gpu:
                x_cond_np = (
                    self.physics_operator.sirt(
                        limited_sino_tensor,
                        self.angles_deg,
                        num_iterations=self.sirt_iterations,
                    )
                    .squeeze()
                    .cpu()
                    .numpy()
                )
            else:
                x_cond_np = self.physics_operator.sirt(
                    limited_sino_np,
                    self.angles_deg,
                    num_iterations=self.sirt_iterations,
                )

        x_cond_np = center_crop_np(x_cond_np, self.target_h, self.target_w)
        x_cond_np = np.ascontiguousarray(x_cond_np, dtype=np.float32)
        x_cond_tensor = torch.from_numpy(normalize_to_ddpm_range(x_cond_np)).unsqueeze(0)

        # Uncertainty map
        if self.use_uncertainty_map:
            x_unc_tensor = self._compute_uncertainty_map(limited_sino_tensor, limited_sino_np)
        else:
            x_unc_tensor = torch.zeros_like(x_cond_tensor)

        acq_config = torch.tensor([self.max_tilt, float(self.num_proj)], dtype=torch.float32)


        # Final sample

        sample = {
            "sample_idx": idx,
            "file_name": file_name,
            "x_0": x_0_tensor,                                    # (1, H, W) in [-1, 1]
            "gt_01": gt_01,                                       # (H, W) numpy in [0, 1]
            "x_cond": x_cond_tensor,                              # (1, H, W) in [-1, 1]
            "x_unc": x_unc_tensor,                                # (1, H, W) in [-1, 1]
            "acq_config": acq_config,                             # (2,) [max_tilt, num_proj]
            "angles_deg": self.angles_deg,                        # (num_proj,) numpy
            "true_sinogram": np.ascontiguousarray(limited_sino_np, dtype=np.float32),
        }

        if self.cache_in_memory:
            self._cache[idx] = sample

        return sample