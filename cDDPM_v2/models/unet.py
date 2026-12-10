import torch
import torch.nn as nn
from diffusers import UNet2DConditionModel
from cDDPM_v2.config import get_ablation_config


class ConditionalUNet(nn.Module):
    def __init__(self, config):
        """
        Initializes the Measurement-Conditioned U-Net for early fusion.
        """
        super().__init__()

        abl = get_ablation_config(config)
        self.use_acq_configs = abl["use_acq_configs"]
        self.use_uncertainty_map = abl["use_uncertainty_map"]
        self.base_channels = abl["base_channels"]

        model_cfg = config["model"]
        in_channels = model_cfg.get("in_channels", 3) if self.use_uncertainty_map else model_cfg.get("in_channels", 3)-1
        out_channels = model_cfg.get("out_channels", 1)
        channel_multipliers = model_cfg.get("channel_multipliers", (1, 2, 4, 8))

        self.max_tilt = float(config["acquisition"]["tilt_bounds"][1])
        self.max_proj = float(config["acquisition"]["projection_bounds"][1])

        block_out_channels = tuple([self.base_channels * m for m in channel_multipliers])

        # the internal time embedding dimension is base_channels * 4
        time_embed_dim = self.base_channels * 4

        # For ablations
        if self.use_acq_configs:
            self.acq_embedder = nn.Sequential(
                nn.Linear(2, 64),
                nn.SiLU(),
                nn.Linear(64, time_embed_dim)
            )
        else:
            self.acq_embedder = None

        down_block_types = (
            "DownBlock2D",
            "DownBlock2D",
            "DownBlock2D",
            "DownBlock2D"
            )
        
        up_block_types = (
            "UpBlock2D",
            "UpBlock2D",
            "UpBlock2D",
            "UpBlock2D"
            )

        self.unet = UNet2DConditionModel(
            sample_size=config["data"]["image_dims"],
            in_channels=in_channels,
            out_channels=out_channels,
            layers_per_block=2,
            block_out_channels=block_out_channels,
            down_block_types=down_block_types,
            up_block_types=up_block_types,
            mid_block_type="UNetMidBlock2D",
            class_embed_type="identity" if self.use_acq_configs else None,
        )

    def forward(self, x_t, x_sirt, x_unc, timestep, acq_config):
        """
        The forward pass executing the early fusion conditioning.
        """
        if self.use_uncertainty_map:
            if x_unc is None or x_unc.shape[1] != 1:
                raise ValueError("Expected a 1-channel x_unc tensor when use_uncertainty_map=True.")
            fused_input = torch.cat([x_t, x_sirt, x_unc], dim=1)
        else:
            fused_input = torch.cat([x_t, x_sirt], dim=1)

        if self.use_acq_configs:
            acq_config_normalized = acq_config.clone()
            acq_config_normalized[:, 0] = acq_config[:, 0] / self.max_tilt
            acq_config_normalized[:, 1] = acq_config[:, 1] / self.max_proj
            cond_embeds = self.acq_embedder(acq_config_normalized)
        else:
            cond_embeds = None

        x_0_pred = self.unet(
            fused_input,
            timestep,
            encoder_hidden_states=None,
            class_labels=cond_embeds
        ).sample

        return x_0_pred