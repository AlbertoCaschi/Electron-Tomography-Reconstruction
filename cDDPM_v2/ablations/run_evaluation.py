import os
import copy
import argparse
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
import shlex
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from skimage.filters import threshold_otsu
from skimage.morphology import remove_small_objects

from cDDPM_v2.config import CONFIG, get_ablation_config
from cDDPM_v2.models.unet import ConditionalUNet
from cDDPM_v2.models.diffusion import GaussianDiffusion
from cDDPM_v2.physics.operators import TomographyOperator, PyTorchTomographyOperator
from cDDPM_v2.ablations.ablation_dataset import (
    AblationTestDataset,
    DATA_CONFIGURATIONS,
    get_device,
)


# =============================================================================
# EXPERIMENT REGISTRY (Ordered Progressive Ablation Ladder)
# =============================================================================
ABLATIONS_ROOT = CONFIG["ablations"]["ablations_dir"]


# "overrides": any component at inference that gets changed can be written here, and it overrides the
# previous configuration(s). E.g.
#
# "overrides": {
#            "ablations.CFG_guidance_scale": 1.0,
#            "ablations.projector_guidance_lambda": 0.0
#            }
#
# In this case both CFG and projector guidance do not require retraining, therefore we can use the same
# checkpoint and change only the configurations at inference
#
# Useful also for changing parameters after performing sensitivity analysis
#


EXPERIMENTS = [
    {
        "name": "01_minimal_baseline",
        "checkpoint": os.path.join(ABLATIONS_ROOT, "01_minimal_baseline", "checkpoints", "unet_checkpoint_best.pt"),
        "overrides": {
            "ablations.CFG_guidance_scale": 1.0,
            "ablations.projector_guidance_lambda": 0.0,
        },
    },
    {
        "name": "02_plus_sirt",
        "checkpoint": os.path.join(ABLATIONS_ROOT, "02_plus_sirt", "checkpoints", "unet_checkpoint_best.pt"),
        "overrides": {
            "ablations.CFG_guidance_scale": 1.0,
            "ablations.projector_guidance_lambda": 0.0,
        },
    },
    {
        "name": "03_plus_acq_config",
        "checkpoint": os.path.join(ABLATIONS_ROOT, "03_plus_acq_config", "checkpoints", "unet_checkpoint_best.pt"),
        "overrides": {
            "ablations.CFG_guidance_scale": 1.0,
            "ablations.projector_guidance_lambda": 0.0,
        },
    },
    {
        "name": "04_plus_uncertainty",
        "checkpoint": os.path.join(ABLATIONS_ROOT, "04_plus_uncertainty", "checkpoints", "unet_checkpoint_best.pt"),
        "overrides": {
            "ablations.CFG_guidance_scale": 1.0,
            "ablations.projector_guidance_lambda": 0.0,
        },
    },
    {
        "name": "05_plus_l1_tv",
        "checkpoint": os.path.join(ABLATIONS_ROOT, "05_plus_l1_tv", "checkpoints", "unet_checkpoint_best.pt"),
        "overrides": {
            "ablations.CFG_guidance_scale": 1.0,
            "ablations.projector_guidance_lambda": 0.0,
        },
    },
    {
        "name": "06_plus_cfg",
        "checkpoint": os.path.join(ABLATIONS_ROOT, "05_plus_l1_tv", "checkpoints", "unet_checkpoint_best.pt"),
        "overrides": {
            "ablations.CFG_guidance_scale": 1.5,
            "ablations.projector_guidance_lambda": 0.0,
        },
    },
    {
        "name": "07_full_system_projector",
        "checkpoint": os.path.join(ABLATIONS_ROOT, "05_plus_l1_tv", "checkpoints", "unet_checkpoint_best.pt"),
        "overrides": {
            "ablations.CFG_guidance_scale": 1.5,
            "ablations.projector_guidance_lambda": 0.5,
        },
    },
]


# =============================================================================
# UTILITIES
# =============================================================================
def set_deterministic_seed(seed):
    """Sets identical random seeds across CPU and GPU for paired noise priors."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def unnormalize_to_01(tensor):
    """Maps [-1, 1] diffusion outputs back to [0, 1] numpy arrays."""
    arr = torch.clamp(tensor, -1.0, 1.0).squeeze().detach().cpu().numpy()
    return np.clip((arr + 1.0) / 2.0, 0.0, 1.0).astype(np.float32)


def apply_nested_overrides(config, overrides):
    """Applies dotted-key overrides (e.g., 'inference.sampler': 'ddim') to a config copy."""
    cfg = copy.deepcopy(config)
    for dotted_key, value in overrides.items():
        keys = dotted_key.split(".")
        target = cfg
        for k in keys[:-1]:
            if k not in target or not isinstance(target[k], dict):
                target[k] = {}
            target = target[k]
        target[keys[-1]] = value
    return cfg


# =============================================================================
# ROI BOUNDING BOX & METRICS
# =============================================================================
def compute_gt_roi_bbox(gt_01, threshold=0.05, margin=12, min_size=16, min_obj_pixels=16):
    """
    Computes a deterministic bounding box (y_min, y_max, x_min, x_max) strictly from
    the [0, 1] ground-truth image so all models are evaluated on identical pixel regions.
    If `threshold <= 0`, falls back to Otsu thresholding.
    """
    h, w = gt_01.shape

    if threshold <= 0.0:
        if gt_01.max() - gt_01.min() < 1e-6:
            return 0, h, 0, w
        thr = float(threshold_otsu(gt_01))
    else:
        thr = float(threshold)

    mask = gt_01 > thr
    if np.any(mask):
        cleaned = remove_small_objects(mask, min_size=min_obj_pixels)
        if np.any(cleaned):
            mask = cleaned

    ys, xs = np.where(mask)
    if len(ys) == 0:
        return 0, h, 0, w

    y_min = max(0, int(ys.min()) - margin)
    y_max = min(h, int(ys.max()) + 1 + margin)
    x_min = max(0, int(xs.min()) - margin)
    x_max = min(w, int(xs.max()) + 1 + margin)

    # Enforce minimum crop size (required for SSIM win_size=7)
    if (y_max - y_min) < min_size:
        cy = (y_min + y_max) // 2
        y_min = max(0, cy - min_size // 2)
        y_max = min(h, y_min + min_size)
        y_min = max(0, y_max - min_size)

    if (x_max - x_min) < min_size:
        cx = (x_min + x_max) // 2
        x_min = max(0, cx - min_size // 2)
        x_max = min(w, x_min + min_size)
        x_min = max(0, x_max - min_size)

    return y_min, y_max, x_min, x_max

def compute_r_factor(sino_true, sino_recon):
    """Normalized re-projection error (R-factor) on measured angles. Lower is better."""
    num = np.sum(np.abs(sino_true - sino_recon))
    denom = np.sum(np.abs(sino_true)) + 1e-8
    return float(num / denom)


# =============================================================================
# PHASE 1: PER-EXPERIMENT, PER-REGIME EVALUATION
# =============================================================================
def evaluate_experiment(
    exp_entry,
    regime_name,
    device,
    dataset_cache,
    test_dir=None,
    base_seed=42,
    sampler="ddim",
    ddim_steps=50,
    max_samples=None,
    roi_threshold=0.05,
    roi_margin=12,
    overwrite=False,
):
    exp_name = exp_entry["name"]
    ckpt_path = exp_entry["checkpoint"]
    eval_dir = os.path.join(ABLATIONS_ROOT, exp_name, "eval")
    per_sample_csv = os.path.join(eval_dir, f"{regime_name}_per_sample.csv")

    if os.path.exists(per_sample_csv) and not overwrite:
        print(f"[Skip] {exp_name} ({regime_name}): found {per_sample_csv} (use --overwrite to re-run).")
        return per_sample_csv

    if not os.path.exists(ckpt_path):
        print(f"[Missing] {exp_name}: checkpoint not found at {ckpt_path}. Skipping.")
        return None

    os.makedirs(eval_dir, exist_ok=True)
    print(f"\n============================================================")
    print(f"Evaluating: {exp_name} | Regime: {regime_name}")
    print(f"Checkpoint: {ckpt_path}")
    print(f"============================================================")

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    if "config" in checkpoint:
        exp_config = copy.deepcopy(checkpoint["config"])
    else:
        print("  [Warning] Checkpoint has no saved 'config'; falling back to current CONFIG.")
        exp_config = copy.deepcopy(CONFIG)

    eval_overrides = {
        "DO_ABLATIONS": True,
        "inference.sampler": sampler,
        "inference.ddim_steps": ddim_steps,
    }
    eval_overrides.update(exp_entry.get("overrides", {}))
    exp_config = apply_nested_overrides(exp_config, eval_overrides)

    abl = get_ablation_config(exp_config)
    use_gpu_physics = exp_config["physics"].get("use_gpu", False)
    use_projector = abl["projector_guidance_lambda"] > 0.0

    print(
        f"  Config -> cond={abl['conditioning_type']} | acq={abl['use_acq_configs']} | "
        f"unc={abl['use_uncertainty_map']} | loss={abl['loss_type']} | "
        f"CFG={abl['CFG_guidance_scale']} | proj_lambda={abl['projector_guidance_lambda']} | "
        f"sampler={exp_config['inference']['sampler']} ({exp_config['inference']['ddim_steps']} steps)"
    )

    # Reuse cached AblationTestDataset across experiments sharing (regime, cond, unc)
    cache_key = (regime_name, abl["conditioning_type"], abl["use_uncertainty_map"])
    if cache_key not in dataset_cache:
        dataset_cache[cache_key] = AblationTestDataset(
            config=exp_config,
            data_configuration=regime_name,
            test_dir=test_dir,
            device=device,
            cache_in_memory=True,
        )
    test_dataset = dataset_cache[cache_key]

    unet = ConditionalUNet(exp_config).to(device)
    unet.load_state_dict(checkpoint["model_state_dict"])
    unet.eval()

    diffusion = GaussianDiffusion(exp_config).to(device)

    if use_gpu_physics:
        physics_op = PyTorchTomographyOperator(exp_config["physics"]["detector_pixels"], device)
    else:
        physics_op = TomographyOperator(exp_config["physics"])

    total_samples = len(test_dataset)
    if max_samples is not None:
        total_samples = min(total_samples, max_samples)

    records = []
    with torch.no_grad():
        for idx in tqdm(range(total_samples), desc=f"{exp_name} [{regime_name}]"):
            sample = test_dataset[idx]
            gt_01_np = sample["gt_01"]
            angles_deg = sample["angles_deg"]
            true_sino_np = sample["true_sinogram"]

            x_cond_dev = sample["x_cond"].unsqueeze(0).to(device, dtype=torch.float32)
            x_unc_dev = sample["x_unc"].unsqueeze(0).to(device, dtype=torch.float32)
            acq_dev = sample["acq_config"].unsqueeze(0).to(device, dtype=torch.float32)

            if use_projector:
                true_sino_pass = (
                    torch.from_numpy(true_sino_np).unsqueeze(0).unsqueeze(0).to(device, dtype=torch.float32)
                    if use_gpu_physics
                    else true_sino_np
                )
            else:
                true_sino_pass = None

            # Paired deterministic noise seed per sample index
            set_deterministic_seed(base_seed + idx)

            x_recon_dev = diffusion.generate(
                model=unet,
                x_sirt=x_cond_dev,
                acq_config=acq_dev,
                uncertainty_map=x_unc_dev,
                true_sinogram=true_sino_pass,
                physics_op=physics_op if use_projector else None,
                angles=angles_deg if use_projector else None,
            )
            recon_01_np = unnormalize_to_01(x_recon_dev)

            # GT-derived ROI crop for PSNR & SSIM
            y0, y1, x0, x1 = compute_gt_roi_bbox(
                gt_01_np, threshold=roi_threshold, margin=roi_margin
            )
            gt_roi = gt_01_np[y0:y1, x0:x1]
            recon_roi = recon_01_np[y0:y1, x0:x1]

            psnr_roi = float(peak_signal_noise_ratio(gt_roi, recon_roi, data_range=1.0))
            ssim_roi = float(structural_similarity(gt_roi, recon_roi, data_range=1.0))

            # Full-frame PSNR & SSIM for reference
            psnr_full = float(peak_signal_noise_ratio(gt_01_np, recon_01_np, data_range=1.0))
            ssim_full = float(structural_similarity(gt_01_np, recon_01_np, data_range=1.0))

            if use_gpu_physics:
                recon_t = torch.from_numpy(recon_01_np).unsqueeze(0).unsqueeze(0).to(device, dtype=torch.float32)
                recon_sino_np = physics_op.forward_project(recon_t, angles_deg).squeeze().cpu().numpy()
            else:
                recon_sino_np = physics_op.forward_project(recon_01_np, angles_deg)

            r_factor = compute_r_factor(true_sino_np, recon_sino_np)

            records.append({
                "sample_idx": sample["sample_idx"],
                "file_name": sample["file_name"],
                "regime": regime_name,
                "max_tilt": float(sample["acq_config"][0].item()),
                "num_proj": int(round(sample["acq_config"][1].item())),
                "roi_h": y1 - y0,
                "roi_w": x1 - x0,
                "psnr": psnr_roi,
                "ssim": ssim_roi,
                "psnr_full": psnr_full,
                "ssim_full": ssim_full,
                "r_factor": r_factor,
            })

    df = pd.DataFrame(records)
    df.to_csv(per_sample_csv, index=False)
    print(f"--> Saved {len(df)} sample metrics to: {per_sample_csv}")
    return per_sample_csv


# =============================================================================
# CLI ENTRYPOINT
# =============================================================================
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Phase 1: Ablation Inference & Per-Sample Metric Computation")
    parser.add_argument(
        "--exp",
        nargs="+",
        default=None,
        help="Experiment name(s) from EXPERIMENTS to run (default: all).",
    )
    parser.add_argument(
        "--regime",
        nargs="+",
        default=["standard"],
        help=f"Data regime(s) to evaluate: {list(DATA_CONFIGURATIONS.keys())} or 'all' (default: standard).",
    )
    parser.add_argument(
        "--test-dir",
        type=str,
        default=None,
        help="Optional override for test_samples directory.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run inference even if <regime>_per_sample.csv already exists.",
    )
    parser.add_argument(
        "--sampler",
        type=str,
        default="ddim",
        choices=["ddim", "ddpm"],
        help="Diffusion sampler (default: ddim).",
    )
    parser.add_argument(
        "--ddim-steps",
        type=int,
        default=50,
        help="Number of DDIM steps (default: 50).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Cap number of test samples (useful for quick smoke tests).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base seed for paired deterministic noise priors (default: 42).",
    )
    parser.add_argument(
        "--roi-threshold",
        type=float,
        default=0.05,
        help="GT foreground threshold for ROI crop; set <= 0 for Otsu (default: 0.05).",
    )
    parser.add_argument(
        "--roi-margin",
        type=int,
        default=12,
        help="Pixel margin added around the GT bounding box (default: 12).",
    )
    return parser.parse_args(argv)


def main(cli_args=None):

    if isinstance(cli_args, str):
        cli_args = shlex.split(cli_args)

    args = parse_args(cli_args)
    device = get_device()
    print(f"Evaluation device: {device}")

    # Resolve regimes
    if "all" in args.regime:
        regimes = list(DATA_CONFIGURATIONS.keys())
    else:
        unknown_regimes = set(args.regime) - set(DATA_CONFIGURATIONS.keys())
        if unknown_regimes:
            raise ValueError(f"Unknown regime(s): {unknown_regimes}. Valid: {list(DATA_CONFIGURATIONS.keys())}")
        regimes = args.regime

    # Resolve experiments
    if args.exp is not None:
        valid_names = {e["name"] for e in EXPERIMENTS}
        unknown_exps = set(args.exp) - valid_names
        if unknown_exps:
            raise ValueError(f"Unknown experiment(s): {unknown_exps}. Valid: {sorted(valid_names)}")
        targets = [e for e in EXPERIMENTS if e["name"] in args.exp]
    else:
        targets = EXPERIMENTS

    dataset_cache = {}
    for regime_name in regimes:
        for exp_entry in targets:
            evaluate_experiment(
                exp_entry=exp_entry,
                regime_name=regime_name,
                device=device,
                dataset_cache=dataset_cache,
                test_dir=args.test_dir,
                base_seed=args.seed,
                sampler=args.sampler,
                ddim_steps=args.ddim_steps,
                max_samples=args.max_samples,
                roi_threshold=args.roi_threshold,
                roi_margin=args.roi_margin,
                overwrite=args.overwrite,
            )


if __name__ == "__main__":

    #"experiment_name" : "01_minimal_baseline",
    #"experiment_name" : "02_plus_sirt",
    #"experiment_name" : "03_plus_acq_config",
    #"experiment_name" : "04_plus_uncertainty",
    #"experiment_name" : "05_plus_l1_tv",
    #"experiment_name" : "06_plus_cfg",
    #"experiment_name" : "07_full_system_projector"

    main("""
        --exp 01_minimal_baseline 02_plus_sirt 03_plus_acq_config
              04_plus_uncertainty 05_plus_l1_tv 06_plus_cfg
              07_full_system_projector
        --regime all
        --overwrite
        --max-samples 5
        --sampler ddim
        --ddim-steps 50
        --seed 42
        --roi-threshold 0
        --roi-margin 15
        """)