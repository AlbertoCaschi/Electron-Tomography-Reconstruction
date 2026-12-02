import torch
import torch.nn as nn
import numpy as np
import math

from cDDPM_v2.config import CONFIG, get_ablation_config


def apply_projector_guidance(x_0_pred, true_sinogram, physics_op, angles, lambda_step=0.1):
    """
    Enforces measurement consistency strictly on the measured angles Theta_measured
    using fully batched, GPU-native PyTorch operations OR CPU-bound skimage operations.
    """
    target_h, target_w = x_0_pred.shape[2], x_0_pred.shape[3]
    x_0_tensor = (x_0_pred + 1.0) / 2.0
    device = x_0_tensor.device

    if hasattr(physics_op, 'device'):
        sim_sinogram = physics_op.forward_project(x_0_tensor, angles)
        error_sinogram = true_sinogram - sim_sinogram
        error_img_padded = physics_op.back_project(error_sinogram, angles)
        
        B, C, H, W = error_img_padded.shape
        if H > target_h or W > target_w:
            start_y, start_x = (H - target_h) // 2, (W - target_w) // 2
            error_img = error_img_padded[:, :, start_y:start_y+target_h, start_x:start_x+target_w]
        else:
            error_img = error_img_padded

        error_img = error_img / len(angles)
        x_0_projected = torch.clamp(x_0_tensor + (lambda_step * error_img), 0.0, 1.0)
        
    else:
        # CPU skimage Path
        batch_size = x_0_tensor.shape[0]
        updated_batch = []
        
        for b in range(batch_size):
            x_0_np = x_0_tensor[b].squeeze().cpu().numpy()
            sim_sinogram = physics_op.forward_project(x_0_np, angles)
            
            # Format ground truth target for numpy subtraction
            if torch.is_tensor(true_sinogram):
                ts_np = true_sinogram[b].squeeze().cpu().numpy()
            else:
                ts_np = true_sinogram if true_sinogram.ndim == 2 else true_sinogram[b].squeeze()
            
            error_sinogram = ts_np - sim_sinogram
            error_img_padded = physics_op.back_project(error_sinogram, angles)
            
            H, W = error_img_padded.shape
            if H > target_h or W > target_w:
                start_y, start_x = (H - target_h) // 2, (W - target_w) // 2
                error_img = error_img_padded[start_y:start_y+target_h, start_x:start_x+target_w]
            else:
                error_img = error_img_padded
                
            error_img = error_img / len(angles)
            x_0_projected_np = np.clip(x_0_np + (lambda_step * error_img), 0.0, 1.0)
            updated_batch.append(torch.from_numpy(x_0_projected_np).unsqueeze(0).unsqueeze(0))
            
        x_0_projected = torch.cat(updated_batch, dim=0).to(device)

    # Convert back to [-1, 1] scale for DDPM
    x_0_updated = (x_0_projected * 2.0) - 1.0
    return x_0_updated.to(dtype=torch.float32)


def _extract(a, t, x_shape):
    """
    Extracts values from a 1D tensor 'a' at given indices 't' and reshapes them 
    for broadcasting across the batch tensor 'x'.
    """
    batch_size = t.shape[0]
    out = a.gather(-1, t)
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))


class GaussianDiffusion(nn.Module):
    def __init__(self, config):
        """
        Initializes the DDPM noise schedules and variance buffers.
        """
        super().__init__()
        self.config = config
        diff_cfg = config["diffusion"]
        self.num_timesteps = diff_cfg.get("num_timesteps", 1000)
        schedule = diff_cfg.get("schedule", "cosine")
        beta_start = diff_cfg.get("beta_start", 1e-4)
        beta_end = diff_cfg.get("beta_end", 0.02)
        
        if schedule == "linear":
            betas = torch.linspace(beta_start, beta_end, self.num_timesteps, dtype=torch.float32)
        elif schedule == "cosine":
            steps = self.num_timesteps + 1
            x = torch.linspace(0, self.num_timesteps, steps, dtype=torch.float32)
            
            s = 0.008
            f_t = torch.cos(((x / self.num_timesteps) + s) / (1.0 + s) * math.pi * 0.5) ** 2
            
            alphas_cumprod = f_t / f_t[0]
            betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            betas = torch.clip(betas, 0.0001, 0.999)
        else:
            raise ValueError(f"Unknown diffusion schedule: {schedule}")
            
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, axis=0)
        alphas_cumprod_prev = torch.cat([torch.tensor([1.0]), alphas_cumprod[:-1]])
        
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))
        
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer("posterior_variance", torch.clamp(posterior_variance, min=1e-20))

        # Coefficients for posterior mean calculation (DDPM only)
        self.register_buffer("posterior_mean_coef1", betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod))
        self.register_buffer("posterior_mean_coef2", (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod))

    def q_sample(self, x_0, t, noise=None):
        """The Forward Process: Add noise to the clean image x_0 at timestep t."""
        if noise is None:
            noise = torch.randn_like(x_0)
            
        sqrt_alpha_bar_t = _extract(self.sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_one_minus_alpha_bar_t = _extract(self.sqrt_one_minus_alphas_cumprod, t, x_0.shape)
        
        return sqrt_alpha_bar_t * x_0 + sqrt_one_minus_alpha_bar_t * noise

    # ==========================================
    # DDPM SAMPLING METHODS (Markovian)
    # ==========================================
    @torch.no_grad()
    def p_sample(self, model, x_t, x_sirt, acq_config, t, t_index, uncertainty_map, true_sinogram=None, physics_op=None, angles=None, guidance_scale=2.0, projector_guidance_lambda=0.0):
        """Standard DDPM Single Reverse Step"""
        x_0_cond = model(x_t, x_sirt, uncertainty_map, t, acq_config)

        if guidance_scale > 1.0:
            x_sirt_null = torch.full_like(x_sirt, -1.0)
            acq_config_null = torch.zeros_like(acq_config)
            x_unc_null = torch.full_like(uncertainty_map, -1.0)

            x_0_uncond = model(x_t, x_sirt_null, x_unc_null, t, acq_config_null)
            x_0_pred = x_0_uncond + guidance_scale * (x_0_cond - x_0_uncond)
        else:
            x_0_pred = x_0_cond
        
        x_0_pred = torch.clamp(x_0_pred, min=-1.0, max=1.0)

        if (
            true_sinogram is not None
            and physics_op is not None
            and angles is not None
            and projector_guidance_lambda > 0.0
            ):
            x_0_pred = apply_projector_guidance(x_0_pred, true_sinogram, physics_op, angles, lambda_step=CONFIG["inference"]["projector_guidance_lambda"])
        
        posterior_mean_coef1_t = _extract(self.posterior_mean_coef1, t, x_t.shape)
        posterior_mean_coef2_t = _extract(self.posterior_mean_coef2, t, x_t.shape)
        model_mean = posterior_mean_coef1_t * x_0_pred + posterior_mean_coef2_t * x_t
        
        if t_index == 0:
            return model_mean
        else:
            posterior_variance_t = _extract(self.posterior_variance, t, x_t.shape)
            noise = torch.randn_like(x_t)
            return model_mean + torch.sqrt(posterior_variance_t) * noise

    @torch.no_grad()
    def p_sample_loop(self, model, x_sirt, acq_config, uncertainty_map, true_sinogram=None, physics_op=None, angles=None, guidance_scale=2.0, projector_guidance_lambda=0.0):
        """Standard 1000-step DDPM Loop"""
        device = x_sirt.device
        b, c, h, w = x_sirt.shape
        x_t = torch.randn((b, c, h, w), device=device)
        
        for i in reversed(range(self.num_timesteps)):
            t = torch.full((b,), i, device=device, dtype=torch.long)
            x_t = self.p_sample(
                model=model, x_t=x_t, x_sirt=x_sirt, acq_config=acq_config, t=t, t_index=i, 
                uncertainty_map=uncertainty_map, true_sinogram=true_sinogram, physics_op=physics_op, 
                angles=angles, guidance_scale=guidance_scale, projector_guidance_lambda=projector_guidance_lambda
            )
        return x_t

    # ==========================================
    # DDIM SAMPLING METHODS (Non-Markovian)
    # ==========================================
    @torch.no_grad()
    def ddim_sample(self, model, x_t, x_sirt, acq_config, t, t_prev, uncertainty_map, true_sinogram=None, physics_op=None, angles=None, guidance_scale=2.0, projector_guidance_lambda=0.0, eta=0.0):
        """DDIM Single Step with step-skipping mathematics."""
        # 1. CFG and x_0 Prediction
        x_0_cond = model(x_t, x_sirt, uncertainty_map, t, acq_config)

        if guidance_scale > 1.0:
            x_sirt_null = torch.full_like(x_sirt, -1.0)
            acq_config_null = torch.zeros_like(acq_config)
            x_unc_null = torch.full_like(uncertainty_map, -1.0)
            
            x_0_uncond = model(x_t, x_sirt_null, x_unc_null, t, acq_config_null)
            x_0_pred = x_0_uncond + guidance_scale * (x_0_cond - x_0_uncond)
        else:
            x_0_pred = x_0_cond
            
        x_0_pred = torch.clamp(x_0_pred, min=-1.0, max=1.0)
        
        # Apply Physics Guidance
        if (true_sinogram is not None
            and physics_op is not None
            and angles is not None
            and projector_guidance_lambda > 0.0
            ):
            x_0_pred = apply_projector_guidance(x_0_pred, true_sinogram, physics_op, angles, lambda_step=CONFIG["inference"]["projector_guidance_lambda"])
            
        # Extract correct cumulative alpha products for step t and t_prev
        alpha_bar_t = _extract(self.alphas_cumprod, t, x_t.shape)
        if t_prev[0] >= 0:
            alpha_bar_prev = _extract(self.alphas_cumprod, t_prev, x_t.shape)
        else:
            alpha_bar_prev = torch.ones_like(alpha_bar_t)
            
        # Derive implied epsilon (since the model predicts x_0 directly)
        eps_implied = (x_t - torch.sqrt(alpha_bar_t) * x_0_pred) / torch.sqrt(1.0 - alpha_bar_t)
        
        # Calculate variance (sigma_t) driven by the eta hyperparameter
        sigma_t = eta * torch.sqrt((1 - alpha_bar_prev) / (1 - alpha_bar_t)) * torch.sqrt(1 - (alpha_bar_t / alpha_bar_prev))
        
        # Compute direction pointing to x_{t_prev}
        dir_xt = torch.sqrt(1.0 - alpha_bar_prev - sigma_t**2) * eps_implied
        
        # Add controlled variance
        noise = torch.randn_like(x_t) if t_prev[0] >= 0 else torch.zeros_like(x_t)
        
        x_prev = torch.sqrt(alpha_bar_prev) * x_0_pred + dir_xt + sigma_t * noise
        return x_prev

    @torch.no_grad()
    def ddim_sample_loop(self, model, x_sirt, acq_config, uncertainty_map, true_sinogram=None, physics_op=None, angles=None, guidance_scale=1.5, ddim_steps=50, eta=0.0, projector_guidance_lambda=0.0):
        """DDIM Loop for rapid generation by skipping timesteps."""
        device = x_sirt.device
        b, c, h, w = x_sirt.shape
        
        # Generate the sub-sequence of timesteps to sample
        step_size = self.num_timesteps // ddim_steps
        timesteps = list(range(0, self.num_timesteps, step_size))[::-1]
        
        x_t = torch.randn((b, c, h, w), device=device)
        
        for i, step in enumerate(timesteps):
            t = torch.full((b,), step, device=device, dtype=torch.long)
            
            # Identify the next step to jump to (or -1 to signify completion)
            prev_step = timesteps[i + 1] if i < len(timesteps) - 1 else -1
            t_prev = torch.full((b,), prev_step, device=device, dtype=torch.long)
            
            x_t = self.ddim_sample(
                model=model, x_t=x_t, x_sirt=x_sirt, acq_config=acq_config, 
                t=t, t_prev=t_prev, uncertainty_map=uncertainty_map, 
                true_sinogram=true_sinogram, physics_op=physics_op, angles=angles, 
                guidance_scale=guidance_scale, projector_guidance_lambda=projector_guidance_lambda, eta=eta
            )
            
        return x_t

    # ==========================================
    # UNIFIED GENERATOR
    # ==========================================
    @torch.no_grad()
    def generate(self, model, x_sirt, acq_config, uncertainty_map, true_sinogram=None, physics_op=None, angles=None):
        """
        Unified sampling router
        """
        abl = get_ablation_config(self.config)
        guidance_scale = abl["CFG_guidance_scale"]
        proj_lambda = abl["projector_guidance_lambda"]

        inference_cfg = self.config.get("inference", {})
        sampler = inference_cfg.get("sampler", "ddpm")

        if sampler == "ddim":
            ddim_steps = inference_cfg.get("ddim_steps", 50)
            eta = inference_cfg.get("ddim_eta", 0.0)
            return self.ddim_sample_loop(
                model, x_sirt, acq_config, uncertainty_map, true_sinogram, physics_op, angles,
                guidance_scale=guidance_scale, ddim_steps=ddim_steps, eta=eta,
                projector_guidance_lambda=proj_lambda,
            )
        elif sampler == "ddpm":
            return self.p_sample_loop(
                model, x_sirt, acq_config, uncertainty_map, true_sinogram, physics_op, angles,
                guidance_scale=guidance_scale,
                projector_guidance_lambda=proj_lambda,
            )