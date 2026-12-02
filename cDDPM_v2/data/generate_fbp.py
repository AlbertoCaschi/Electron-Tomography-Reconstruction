import os
import glob
import csv
import torch
import numpy as np
import mrcfile
from tqdm import tqdm

from cDDPM_v2.config import CONFIG, get_ablation_config
from cDDPM_v2.physics.operators import PyTorchTomographyOperator, TomographyOperator


def get_device():
    """Returns the optimal available PyTorch device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def generate_limited_fbp_dataset(
    input_dir=CONFIG["data"]["dataset_path"],
    fbp_output_dir="./cDDPM_v2/dataset/FBP_dataset",
    csv_path="./cDDPM_v2/dataset/sirt_configurations.csv",
):

    os.makedirs(fbp_output_dir, exist_ok=True)

    use_gpu = CONFIG["physics"].get("use_gpu", False)
    device = get_device() if use_gpu else torch.device("cpu")
    print(f"Generating FBP dataset using device: {device}")

    if use_gpu:
        physics_operator = PyTorchTomographyOperator(CONFIG["physics"]["detector_pixels"], device)
    else:
        physics_operator = TomographyOperator(CONFIG["physics"])

    raw_start, raw_end, raw_step = CONFIG["physics"]["raw_angles"]
    raw_angles = np.arange(raw_start, raw_end + raw_step, raw_step)
    target_h, target_w = CONFIG["data"]["image_dims"]

    configs = []
    with open(csv_path, mode="r") as f:
        reader = csv.reader(f)
        next(reader)  # Skip header
        for row in reader:
            configs.append(row[1:])

    mrc_files = sorted(glob.glob(os.path.join(input_dir, "*.mrc")))
    if len(mrc_files) != len(configs):
        print(f"Warning: Found {len(mrc_files)} MRC files but {len(configs)} CSV rows.")

    for idx, file_path in tqdm(enumerate(mrc_files), total=len(mrc_files), desc="Generating FBP files"):
        base_name = os.path.basename(file_path).replace(".mrc", "")
        cfgs = configs[idx]

        with mrcfile.open(file_path, permissive=True) as mrc:
            raw_sinogram = np.squeeze(mrc.data).astype(np.float32).copy()

        if raw_sinogram.shape[0] == len(raw_angles):
            raw_sinogram = raw_sinogram.T

        num_angles = raw_sinogram.shape[1]
        current_raw_angles = (
            np.linspace(raw_start, raw_end, num_angles)
            if len(raw_angles) != num_angles
            else raw_angles
        )

        # Ground Truth FBP
        if use_gpu:
            raw_sino_tensor = torch.from_numpy(raw_sinogram).unsqueeze(0).unsqueeze(0).to(device)
            x_0_np = physics_operator.filtered_back_project(raw_sino_tensor, current_raw_angles).squeeze().cpu().numpy()
        else:
            x_0_np = physics_operator.filtered_back_project(raw_sinogram, current_raw_angles)

        x_0_np = np.clip(x_0_np, a_min=0.0, a_max=None)

        pad_h = max(0, target_h - x_0_np.shape[0])
        pad_w = max(0, target_w - x_0_np.shape[1])
        pad_top, pad_left = pad_h // 2, pad_w // 2
        x_0_padded = np.pad(
            x_0_np,
            ((pad_top, pad_h - pad_top), (pad_left, pad_w - pad_left)),
            mode="constant",
            constant_values=0.0,
        )

        threshold = CONFIG["data"]["noise_threshold"]
        x_0_normalized = (x_0_padded - x_0_padded.min()) / (x_0_padded.max() - x_0_padded.min() + 1e-8)
        x_0_standardized = np.where(x_0_normalized < threshold, 0.0, x_0_normalized)

        if use_gpu:
            x_0_standardized_tensor = (
                torch.from_numpy(x_0_standardized).unsqueeze(0).unsqueeze(0).to(device, dtype=torch.float32)
            )

        # Generate limited-angle FBP reconstructions
        for cfg_idx, cfg_str in enumerate(cfgs):
            max_tilt, num_proj = map(float, cfg_str.split("_"))
            angles_deg = np.linspace(-max_tilt, max_tilt, int(num_proj))

            if use_gpu:
                limited_sinogram_tensor = physics_operator.forward_project(x_0_standardized_tensor, angles_deg)
                recon_tensor = physics_operator.filtered_back_project(limited_sinogram_tensor, angles_deg)
                reconstruction = recon_tensor.squeeze().cpu().numpy()
            else:
                limited_sinogram = physics_operator.forward_project(x_0_standardized, angles_deg)
                reconstruction = physics_operator.filtered_back_project(limited_sinogram, angles_deg)

            # Clip negative FBP streak artifacts (consistent with GT FBP)
            reconstruction = np.clip(reconstruction, a_min=0.0, a_max=None)

            H, W = reconstruction.shape
            if H > target_h or W > target_w:
                start_y = (H - target_h) // 2
                start_x = (W - target_w) // 2
                reconstruction = reconstruction[start_y : start_y + target_h, start_x : start_x + target_w]

            reconstruction = np.ascontiguousarray(reconstruction, dtype=np.float32)

            out_path = os.path.join(fbp_output_dir, f"{base_name}_cfg_{cfg_idx}.mrc")
            with mrcfile.new(out_path, overwrite=True) as mrc_out:
                mrc_out.set_data(reconstruction)


if __name__ == "__main__":
    generate_limited_fbp_dataset()