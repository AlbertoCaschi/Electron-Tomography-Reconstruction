import os
import sys
import copy
import time
import shlex
import argparse
import pandas as pd
import torch
from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from cDDPM_v2.config import CONFIG, get_ablation_config
from cDDPM_v2.models.unet import ConditionalUNet
from cDDPM_v2.models.diffusion import GaussianDiffusion
from cDDPM_v2.physics.operators import TomographyOperator, PyTorchTomographyOperator
from cDDPM_v2.ablations.ablation_dataset import (
    AblationTestDataset,
    DATA_CONFIGURATIONS,
    get_device,
)
from cDDPM_v2.ablations.run_evaluation import (
    set_deterministic_seed,
    unnormalize_to_01,
    apply_nested_overrides,
    compute_gt_roi_bbox,
    compute_r_factor,
)


# =============================================================================
# PATHS & SENSITIVITY STUDY REGISTRY
# =============================================================================
ABLATIONS_ROOT = CONFIG["ablations"]["ablations_dir"]
SENSITIVITY_ROOT = os.path.join(os.path.dirname(ABLATIONS_ROOT), "sensitivity")

# !! CHECK CORRECT PATH (Trained with the ablations train data)
FULL_CKPT = r"C:\Users\alberto.caschi\Desktop\Electron-Tomography-Reconstruction\cDDPM_v2\checkpoints\unet_checkpoint_best.pt"
# FULL_CKPT = os.path.join(
#    ABLATIONS_ROOT, "05_plus_l1_tv", "checkpoints", "unet_checkpoint_best.pt"
#)

SENSITIVITY_STUDIES = {
    # -------------------------------------------------------------------------
    # Study 1: Sampler & Step Count (Inference-time)
    # -------------------------------------------------------------------------
    "01_sampler": {
        "default_regimes": ["standard"],
        "reference": "ddpm_1000",
        "measure_time": True,
        "measure_vram": False,
        "variants": [
            {
                "name": "ddpm_1000",
                "checkpoint": FULL_CKPT,
                "overrides": {
                    "inference.sampler": "ddpm",
                    "ablations.CFG_guidance_scale": 1.5,
                    "ablations.projector_guidance_lambda": 0.5,
                },
            },
            *[
                {
                    "name": f"ddim_{steps}",
                    "checkpoint": FULL_CKPT,
                    "overrides": {
                        "inference.sampler": "ddim",
                        "inference.ddim_steps": steps,
                        "ablations.CFG_guidance_scale": 1.5,
                        "ablations.projector_guidance_lambda": 0.5,
                    },
                }
                for steps in [500, 250, 100, 50, 25, 10]
            ],
        ],
    },
    # -------------------------------------------------------------------------
    # Study 2: Network Size / Base Channels (Training-time)
    # -------------------------------------------------------------------------
    "02_network_size": {
        "default_regimes": ["standard", "sparse_view", "degraded", "extreme_wedge", "worst_case"],
        "reference": "ch_64",
        "measure_time": True,
        "measure_vram": True,
        "variants": [ # Change checkpoints when performing this
            {
                "name": "ch_32",
                "checkpoint": os.path.join(SENSITIVITY_ROOT, "02_network_size", "ch_32", "checkpoints", "unet_checkpoint_best.pt"),
                "overrides": {"ablations.CFG_guidance_scale": 1.5, "ablations.projector_guidance_lambda": 0.5},
            },
            {
                "name": "ch_64",
                "checkpoint": FULL_CKPT,
                "overrides": {"ablations.CFG_guidance_scale": 1.5, "ablations.projector_guidance_lambda": 0.5},
            },
            {
                "name": "ch_96",
                "checkpoint": os.path.join(SENSITIVITY_ROOT, "02_network_size", "ch_96", "checkpoints", "unet_checkpoint_best.pt"),
                "overrides": {"ablations.CFG_guidance_scale": 1.5, "ablations.projector_guidance_lambda": 0.5},
            },
        ],
    },
    # -------------------------------------------------------------------------
    # Study 3: Total Variation (TV) Loss Weight (Training-time)
    # -------------------------------------------------------------------------
    "03_tv_weight": {
        "default_regimes": ["standard", "sparse_view", "degraded", "extreme_wedge", "worst_case"],
        "reference": "tv_1e-3",
        "measure_time": False,
        "measure_vram": False,
        "variants": [ # Change checkpoints
            {
                "name": label,
                "checkpoint": os.path.join(SENSITIVITY_ROOT, "03_tv_weight", label, "checkpoints", "unet_checkpoint_best.pt"),
                "overrides": {"ablations.CFG_guidance_scale": 1.5, "ablations.projector_guidance_lambda": 0.5},
            }
            for label in ["tv_0.0", "tv_1e-4", "tv_1e-3", "tv_1e-2"]
        ],
    },
    # -------------------------------------------------------------------------
    # Study 4: CFG Guidance Scale (Inference-time, projector off to isolate CFG)
    # -------------------------------------------------------------------------
    "04_cfg_scale": {
        "default_regimes": ["standard", "sparse_view", "degraded", "extreme_wedge", "worst_case"],
        "reference": "cfg_1.5",
        "measure_time": False,
        "measure_vram": False,
        "variants": [
            {
                "name": f"cfg_{scale}",
                "checkpoint": FULL_CKPT,
                "overrides": {
                    "ablations.CFG_guidance_scale": scale,
                    "ablations.projector_guidance_lambda": 0.0,
                },
            }
            for scale in [1.0, 1.25, 1.5, 2.0, 3.0, 4.0]
        ],
    },
    # -------------------------------------------------------------------------
    # Study 5: Projector Guidance Scale Lambda (Inference-time)
    # -------------------------------------------------------------------------
    "05_projector_lambda": {
        "default_regimes": ["standard", "sparse_view", "degraded", "extreme_wedge", "worst_case"],
        "reference": "proj_0.5",
        "measure_time": False,
        "measure_vram": False,
        "variants": [
            {
                "name": f"proj_{lam}",
                "checkpoint": FULL_CKPT,
                "overrides": {
                    "ablations.CFG_guidance_scale": 1.5,
                    "ablations.projector_guidance_lambda": lam,
                },
            }
            for lam in [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]
        ],
    },
}


# =============================================================================
# PHASE 1: PER-VARIANT, PER-REGIME SENSITIVITY EVALUATION
# =============================================================================
def evaluate_variant(
    study_name,
    study_cfg,
    variant_entry,
    regime_name,
    device,
    dataset_cache,
    test_dir=None,
    base_seed=42,
    default_sampler="ddim",
    default_ddim_steps=50,
    max_samples=None,
    roi_threshold=0.05,
    roi_margin=12,
    overwrite=False,
):
    variant_name = variant_entry["name"]
    ckpt_path = variant_entry["checkpoint"]
    eval_dir = os.path.join(SENSITIVITY_ROOT, study_name, "eval")
    per_sample_csv = os.path.join(eval_dir, f"{variant_name}_{regime_name}_per_sample.csv")

    if os.path.exists(per_sample_csv) and not overwrite:
        print(f"[Skip] {study_name}/{variant_name} ({regime_name}): found {per_sample_csv}")
        return per_sample_csv

    if not os.path.exists(ckpt_path):
        print(f"[Missing] {study_name}/{variant_name}: checkpoint not found at {ckpt_path}. Skipping.")
        return None

    os.makedirs(eval_dir, exist_ok=True)
    measure_time = study_cfg.get("measure_time", False)
    measure_vram = study_cfg.get("measure_vram", False)

    print(f"\n============================================================")
    print(f"Study: {study_name} | Variant: {variant_name} | Regime: {regime_name}")
    print(f"Checkpoint: {ckpt_path}")
    print(f"============================================================")

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    exp_config = copy.deepcopy(checkpoint["config"]) if "config" in checkpoint else copy.deepcopy(CONFIG)

    # Apply default sampler settings first, then let variant overrides take precedence
    eval_overrides = {
        "DO_ABLATIONS": True,
        "inference.sampler": default_sampler,
        "inference.ddim_steps": default_ddim_steps,
    }
    eval_overrides.update(variant_entry.get("overrides", {}))
    exp_config = apply_nested_overrides(exp_config, eval_overrides)

    abl = get_ablation_config(exp_config)
    use_gpu_physics = exp_config["physics"].get("use_gpu", False)
    use_projector = abl["projector_guidance_lambda"] > 0.0

    # Shared dataset cache keyed by (regime, conditioning_type, use_uncertainty_map)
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

    num_params_m = sum(p.numel() for p in unet.parameters()) / 1e6
    diffusion = GaussianDiffusion(exp_config).to(device)

    if use_gpu_physics:
        physics_op = PyTorchTomographyOperator(exp_config["physics"]["detector_pixels"], device)
    else:
        physics_op = TomographyOperator(exp_config["physics"])

    print(
        f"  Config -> params={num_params_m:.2f}M | sampler={exp_config['inference']['sampler']} "
        f"({exp_config['inference']['ddim_steps']} steps) | CFG={abl['CFG_guidance_scale']} | "
        f"proj_lambda={abl['projector_guidance_lambda']}"
    )

    total_samples = len(test_dataset)
    if max_samples is not None:
        total_samples = min(total_samples, max_samples)

    # Untimed GPU warm-up pass so CUDA kernel compilation doesn't skew sample_idx=0
    if (measure_time or measure_vram) and total_samples > 0:
        with torch.no_grad():
            s0 = test_dataset[0]
            sino0 = (
                torch.from_numpy(s0["true_sinogram"]).unsqueeze(0).unsqueeze(0).to(device, dtype=torch.float32)
                if (use_projector and use_gpu_physics)
                else (s0["true_sinogram"] if use_projector else None)
            )
            _ = diffusion.generate(
                model=unet,
                x_sirt=s0["x_cond"].unsqueeze(0).to(device, dtype=torch.float32),
                acq_config=s0["acq_config"].unsqueeze(0).to(device, dtype=torch.float32),
                uncertainty_map=s0["x_unc"].unsqueeze(0).to(device, dtype=torch.float32),
                true_sinogram=sino0,
                physics_op=physics_op if use_projector else None,
                angles=s0["angles_deg"] if use_projector else None,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()

    records = []
    with torch.no_grad():
        for idx in tqdm(range(total_samples), desc=f"{study_name}/{variant_name} [{regime_name}]"):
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

            set_deterministic_seed(base_seed + idx)

            # Reset peak VRAM stats & sync before timed inference
            if measure_vram and device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            if measure_time and device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            x_recon_dev = diffusion.generate(
                model=unet,
                x_sirt=x_cond_dev,
                acq_config=acq_dev,
                uncertainty_map=x_unc_dev,
                true_sinogram=true_sino_pass,
                physics_op=physics_op if use_projector else None,
                angles=angles_deg if use_projector else None,
            )

            if (measure_time or measure_vram) and device.type == "cuda":
                torch.cuda.synchronize()
            elapsed_sec = time.perf_counter() - t0
            peak_vram_mb = (
                torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                if (measure_vram and device.type == "cuda")
                else 0.0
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
            psnr_full = float(peak_signal_noise_ratio(gt_01_np, recon_01_np, data_range=1.0))
            ssim_full = float(structural_similarity(gt_01_np, recon_01_np, data_range=1.0))

            if use_gpu_physics:
                recon_t = torch.from_numpy(recon_01_np).unsqueeze(0).unsqueeze(0).to(device, dtype=torch.float32)
                recon_sino_np = physics_op.forward_project(recon_t, angles_deg).squeeze().cpu().numpy()
            else:
                recon_sino_np = physics_op.forward_project(recon_01_np, angles_deg)

            r_factor = compute_r_factor(true_sino_np, recon_sino_np)

            row = {
                "sample_idx": sample["sample_idx"],
                "file_name": sample["file_name"],
                "study": study_name,
                "variant": variant_name,
                "regime": regime_name,
                "roi_h": y1 - y0,
                "roi_w": x1 - x0,
                "psnr": psnr_roi,
                "ssim": ssim_roi,
                "psnr_full": psnr_full,
                "ssim_full": ssim_full,
                "r_factor": r_factor,
            }
            if measure_time:
                row["inference_time_sec"] = float(elapsed_sec)
            if measure_vram:
                row["peak_vram_mb"] = float(peak_vram_mb)
                row["num_params_m"] = float(num_params_m)

            records.append(row)

    df = pd.DataFrame(records)
    df.to_csv(per_sample_csv, index=False)

    msg = f"--> Saved {len(df)} samples to: {per_sample_csv}"
    if measure_time:
        msg += f" | Mean time: {df['inference_time_sec'].mean():.3f}s"
    if measure_vram:
        msg += f" | Peak VRAM: {df['peak_vram_mb'].max():.1f} MB"
    print(msg)

    # Free GPU memory cleanly before the next variant (crucial for network_size VRAM stats)
    del unet, diffusion
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return per_sample_csv


# =============================================================================
# CLI ENTRYPOINT
# =============================================================================
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Phase 1: Sensitivity Study Inference & Metrics")
    parser.add_argument(
        "--study",
        nargs="+",
        required=True,
        help=f"Study name(s) to run: {list(SENSITIVITY_STUDIES.keys())} or 'all'.",
    )
    parser.add_argument(
        "--variant",
        nargs="+",
        default=None,
        help="Optional subset of variant name(s) within the selected study.",
    )
    parser.add_argument(
        "--regime",
        nargs="+",
        default=None,
        help=f"Override default regime(s): {list(DATA_CONFIGURATIONS.keys())} or 'all'.",
    )
    parser.add_argument("--test-dir", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--sampler", type=str, default="ddim", choices=["ddim", "ddpm"])
    parser.add_argument("--ddim-steps", type=int, default=50)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--roi-threshold", type=float, default=0.05)
    parser.add_argument("--roi-margin", type=int, default=12)
    return parser.parse_args(argv)


def main(cli_args=None):
    if isinstance(cli_args, str):
        cli_args = shlex.split(cli_args)

    args = parse_args(cli_args)
    device = get_device()
    print(f"Sensitivity evaluation device: {device}")

    if "all" in args.study:
        target_studies = list(SENSITIVITY_STUDIES.keys())
    else:
        unknown = set(args.study) - set(SENSITIVITY_STUDIES.keys())
        if unknown:
            raise ValueError(f"Unknown study(ies): {unknown}. Valid: {list(SENSITIVITY_STUDIES.keys())}")
        target_studies = args.study

    dataset_cache = {}
    for study_name in target_studies:
        study_cfg = SENSITIVITY_STUDIES[study_name]

        if args.regime is None:
            regimes = study_cfg["default_regimes"]
        elif "all" in args.regime:
            regimes = list(DATA_CONFIGURATIONS.keys())
        else:
            unknown_r = set(args.regime) - set(DATA_CONFIGURATIONS.keys())
            if unknown_r:
                raise ValueError(f"Unknown regime(s): {unknown_r}. Valid: {list(DATA_CONFIGURATIONS.keys())}")
            regimes = args.regime

        variants = study_cfg["variants"]
        if args.variant is not None:
            valid_v = {v["name"] for v in variants}
            unknown_v = set(args.variant) - valid_v
            if unknown_v:
                raise ValueError(f"Unknown variant(s) for '{study_name}': {unknown_v}. Valid: {sorted(valid_v)}")
            variants = [v for v in variants if v["name"] in args.variant]

        for regime_name in regimes:
            for variant_entry in variants:
                evaluate_variant(
                    study_name=study_name,
                    study_cfg=study_cfg,
                    variant_entry=variant_entry,
                    regime_name=regime_name,
                    device=device,
                    dataset_cache=dataset_cache,
                    test_dir=args.test_dir,
                    base_seed=args.seed,
                    default_sampler=args.sampler,
                    default_ddim_steps=args.ddim_steps,
                    max_samples=args.max_samples,
                    roi_threshold=args.roi_threshold,
                    roi_margin=args.roi_margin,
                    overwrite=args.overwrite,
                )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main()
    else:

        # STUDY:
        # 01_sampler
        # 02_network_size
        # 03_tv_weight
        # 04_cfg_scale
        # 05_projector_lambda

        # best order: sampler -> cfg_scale -> projector_lambda ->
        # network_size -> tv_weight

        main("""
            --study 01_sampler
            --max-samples 5
            --roi-threshold 0
            --roi-margin 15
            --overwrite
        """)