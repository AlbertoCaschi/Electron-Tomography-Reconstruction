import os

CONFIG = {
    "data": {
        "dataset_path": "./cDDPM_v2/dataset/synthetic_raw/",
        "noise_threshold" : 0.0,
        "image_dims": (368, 368),                          # 362x362 -> 368x368: the model can reduce dimensions properly (padding)
        "train_samples": 4, #10000,
        "val_samples": 1 #2500
    },

    "acquisition": {
        "tilt_bounds": (10, 50),                             # sample a max tilt between +/- 8 and 40
        "projection_bounds": (5, 21),                       # sample between 8 and 20 total views
        "max_step": 10,                                     # at least one projection each 10 degrees
        "min_step": 2,                                      # at most one projection each 2 degrees
        "views_per_object": 2                               # the model is trained on each object 3 times per epoch (with different configurations)
    },

    "physics": {
        "detector_pixels": 362,                             # actual width of the spatial slice
        "geometry_type": "parallel",                        # standard 2D ET
        "backend": "skimage",           
        "raw_angles" : (-90, 90, 1),                        # sinogram angles and step
        "SIRT_iterations" : 50,
        "use_gpu" : True
    },          

    "model": {          
        "in_channels": 3,                                   # 1 noisy latent (x_t) + 1 conditioning image (FBP)
        "out_channels": 1,                                  # model predicts the single-channel final image
        "base_channels": 64,                                # feature map resolution
        "channel_multipliers": (1, 2, 4, 8),                # multipliers for U-Net downsampling blocks
        #"attention_resolutions": (16, 8),                   # spatial resolutions at which cross-attention is applied
    },

    "diffusion": {
        "num_timesteps": 1000,
        "schedule": "cosine",
    },

    "training": {
        "num_workers" : 4,
        "epochs": 4,
        "batch_size": 1,
        "gradient_accumulation_steps": 4,                  # effective batch size = batch_size * grad. accumulation steps
        "use_gradient_clipping" : True,                     # avoid exploding gradients
        "lr_schedule" : "linear",
        "tv_weight" : 0.03,
        "learning_rate": 1e-4,  
        "warmup_epochs": 1, 
        "min_lr": 1e-6,                                     # minimum LR at the end of decay
        "cfg_prob": 0.1,
        "guidance_scale": 1.5,
        "save_frequency": 1,
        "vis_frequency" : 1,
        "output_dir": "./cDDPM_v2/checkpoints/",
        "log_dir": "./cDDPM_v2/logs/",
        "resume_checkpoint": None
    },

    "inference" : {
        "use_projector_guidance" : True,
        "projector_guidance_lambda" : 0.5,
        "sampler" : "ddim", #ddpm
        "ddim_steps" : 50,
        "ddim_eta" : 0.0
    },


    "DO_ABLATIONS" : True,

    "ablations" : {                                 # FIRST OPTION: FULL SYSTEM
        "ablations_dir" : "./cDDPM_v2/ablations/",
        #"experiment_name" : "01_minimal_baseline",
        #"experiment_name" : "02_plus_sirt",
        #"experiment_name" : "03_plus_acq_config",
        #"experiment_name" : "04_plus_uncertainty",
        "experiment_name" : "05_plus_l1_tv",
        
        # TRAINING NOT NEEDED
        #"experiment_name" : "06_plus_cfg",
        #"experiment_name" : "07_full_system_projector",
        "conditioning_type" : "sirt",                     # "sirt"  |   "fbp"
        "use_acq_configs" : True,                         #  True   |   False
        "use_uncertainty_map" : True,                     #  True   |   False
        "loss_type" : "mse",                              # "l1+tv" |   "mse"
        "CFG_guidance_scale" : 1.0,                       #   1.5   |   1.0
        "projector_guidance_lambda" : 0.0,                #   0.5   |   0.0

         
        # SENSITIVITY
        "base_channels" : 64,
        "tv_weight" : 0.03
    }
}


def get_ablation_config(config):
    
    """Returns active ablation settings, or full-system defaults if DO_ABLATIONS is False."""

    if config.get("DO_ABLATIONS", False):
        abl = config["ablations"].copy()
        exp_root = os.path.join(abl["ablations_dir"], abl["experiment_name"])
        abl["output_dir"] = os.path.join(exp_root, "checkpoints")
        abl["log_dir"] = os.path.join(exp_root, "logs")
        return abl

    return {
        "experiment_name": "full_system",
        "conditioning_type": "sirt",
        "use_acq_configs": True,
        "use_uncertainty_map": True,
        "loss_type": "l1+tv",
        "CFG_guidance_scale": config["training"].get("guidance_scale", 1.5),
        "projector_guidance_lambda": (
            config["inference"].get("projector_guidance_lambda", 0.5)
            if config["inference"].get("use_projector_guidance", False)
            else 0.0
        ),
        "tv_weight" : config["training"]["tv_weight"],
        "base_channels" : config["model"]["base_channels"],
        "output_dir": config["training"]["output_dir"],
        "log_dir": config["training"]["log_dir"],
    }



if __name__ == "__main__":

    from cDDPM_v2.train import train_model

    print("Initializing 2D ET Diffusion Pipeline")
    print(f"Dataset Path: {CONFIG['data']['dataset_path']}")
    print(f"Model Input Channels: {CONFIG['model']['in_channels']}")
    
    os.makedirs(CONFIG["training"]["output_dir"], exist_ok=True)
    os.makedirs(CONFIG["training"]["log_dir"], exist_ok=True)

    print("\nStarting training process...")
    train_model(CONFIG)
