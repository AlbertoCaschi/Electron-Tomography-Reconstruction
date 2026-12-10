import os
import glob
import csv
import torch
import numpy as np
import mrcfile
from tqdm import tqdm

from cDDPM_v2.config import CONFIG
from cDDPM_v2.physics.operators import PyTorchTomographyOperator, TomographyOperator

def get_device():
    """Returns the optimal available PyTorch device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def generate_limited_sirt_dataset(
    input_dir=CONFIG["data"]["dataset_path"], # complete sinograms folder
    sirt_output_dir="./cDDPM_v2/dataset/SIRT_dataset", # output incomplete SIRT dataset
    csv_path="./cDDPM_v2/dataset/sirt_configurations.csv", # path of the CSV containing the data configs
    iterations=CONFIG["physics"]["SIRT_iterations"] # number of SIRT iterations
):
    os.makedirs(sirt_output_dir, exist_ok=True)
    
    use_gpu = CONFIG["physics"].get("use_gpu", False)
    
    # Force CPU device if use_gpu is False, otherwise get the best available GPU
    if use_gpu:
        device = get_device()
    else:
        device = torch.device("cpu")
        
    print(f"Generating dataset using device: {device}")
    
    # Initialize the new GPU-native physics operator or CPU operator based on config
    if use_gpu:
        physics_operator = PyTorchTomographyOperator(CONFIG["physics"]["detector_pixels"], device)
    else:
        physics_operator = TomographyOperator(CONFIG["physics"])
    
    raw_start, raw_end, raw_step = CONFIG["physics"]["raw_angles"] # in this context: -90 +90 1
    raw_angles = np.arange(raw_start, raw_end + raw_step, raw_step) # e.g. -90 -89 ... 89 90
    target_h, target_w = CONFIG["data"]["image_dims"] # padded image dimensions
    
    configs = []
    with open(csv_path, mode='r') as f:
        reader = csv.reader(f)
        next(reader)  # Skip header
        for row in reader:
            # saves all the configs in an array of the form:
            # [ [cfg_1.1, cfg_1.2, cfg_1.3, ... ], ..., [cfg_200.1, ...], ...]
            configs.append(row[1:])

    # list of all mrc paths sorted:
    # [synthetic_sino_0000.mrc, synthetic_sino_0001.mrc, ...]        
    mrc_files = sorted(glob.glob(os.path.join(input_dir, "*.mrc")))
    
    if len(mrc_files) != len(configs):
        print(f"Warning: Found {len(mrc_files)} MRC files but {len(configs)} CSV rows.")

    # let's consider one object at a time
    for idx, file_path in tqdm(enumerate(mrc_files), total=len(mrc_files), desc=f"Generating SIRT & Uncertainty map files"):
        filename = os.path.basename(file_path)
        base_name = filename.replace('.mrc', '')
        cfgs = configs[idx]
        
        # Load raw sinogram as a numpy array
        with mrcfile.open(file_path, permissive=True) as mrc:
            raw_sinogram = np.squeeze(mrc.data).astype(np.float32).copy()

        # The final sinogram will have shape [detector_pixels (column), angles (row)]    
        if raw_sinogram.shape[0] == len(raw_angles):
            raw_sinogram = raw_sinogram.T
            
        num_angles = raw_sinogram.shape[1] # 181
        if len(raw_angles) != num_angles:
            print(f"The specified number of angles in CONFIG is different from the actual data")
            raw_angles = np.linspace(raw_start, raw_end, num_angles)
            
        if use_gpu:
            # Convert to Tensor (B, C, W, num_angles) for PyTorch FBP
            raw_sino_tensor = torch.from_numpy(raw_sinogram).unsqueeze(0).unsqueeze(0).to(device)
            
            # Ground Truth FBP natively on GPU
            x_0_tensor = physics_operator.filtered_back_project(raw_sino_tensor, raw_angles)
            
            # Drop back to numpy for padding and thresholding
            x_0_np = x_0_tensor.squeeze().cpu().numpy()
        else:
            # Ground Truth FBP natively on CPU
            x_0_np = physics_operator.filtered_back_project(raw_sinogram, raw_angles)
            
        x_0_np = np.clip(x_0_np, a_min=0.0, a_max=None)
        
        pad_h = max(0, target_h - x_0_np.shape[0])
        pad_w = max(0, target_w - x_0_np.shape[1])
        if pad_h != 6 or pad_w != 6:
            print("Raw data shape different from expected")
        pad_top, pad_left = pad_h // 2, pad_w // 2
        
        # padded image with values of 0
        x_0_padded = np.pad(
            x_0_np, 
            ((pad_top, pad_h - pad_top), (pad_left, pad_w - pad_left)), 
            mode='constant', 
            constant_values=0.0
        )
        
        threshold = CONFIG["data"]["noise_threshold"]
        # The final image will have values in [0,1]
        x_0_normalized = (x_0_padded - x_0_padded.min()) / (x_0_padded.max() - x_0_padded.min() + 1e-8)
        # Brings to 0.0 values below the threshold
        x_0_standardized = np.where(x_0_normalized < threshold, 0.0, x_0_normalized)
        
        if use_gpu:
            # Convert the clean, thresholded [0, 1] GT back to a GPU Tensor
            x_0_standardized_tensor = torch.from_numpy(x_0_standardized).unsqueeze(0).unsqueeze(0).to(device, dtype=torch.float32)
        
        # Generate the limited-angle SIRT reconstructions and Uncertainty Maps from the CSV data
        for cfg_idx, cfg_str in enumerate(cfgs):
            max_tilt, num_proj = map(float, cfg_str.split('_'))
            num_proj = int(num_proj)
            
            # Creates the exact array with the angle of each projection e.g. [-60, -57, ..., 60]
            angles_deg = np.linspace(-max_tilt, max_tilt, num_proj)
            
            # Forward Project & Compute SIRT Reconstruction
            if use_gpu:
                limited_sinogram_tensor = physics_operator.forward_project(x_0_standardized_tensor, angles_deg)
                reconstruction = (
                    physics_operator.sirt(
                        limited_sinogram_tensor,
                        angles_deg,
                        num_iterations=iterations
                    )
                    .squeeze()
                    .cpu()
                    .numpy()
                )
            else:
                limited_sinogram = physics_operator.forward_project(x_0_standardized, angles_deg)
                reconstruction = physics_operator.sirt(
                    limited_sinogram,
                    angles_deg,
                    num_iterations=iterations
                )
                
            ## Compute the uncertainty map
            b_maps = []
            
            if use_gpu:
                # OPTIMIZATION: Move the angles tensor to the GPU ONCE, outside the loop
                angles_tensor = torch.tensor(angles_deg, device=device, dtype=torch.float32)
                
                for i in range(num_proj):
                    # Slice directly from the pre-allocated GPU tensor, zero CPU/GPU syncs
                    angle = angles_tensor[i:i+1]
                    sino_slice = limited_sinogram_tensor[:, :, :, i:i+1]
                    
                    # Raw unfiltered back projection of a single projection
                    b_i = physics_operator.back_project(sino_slice, angle)
                    b_maps.append(b_i)
                    
                # Stack and compute variance entirely on GPU
                b_maps_tensor = torch.cat(b_maps, dim=0)
                variance_map_tensor = torch.var(b_maps_tensor, dim=0, keepdim=True)
                
                # Normalize the variance to [0, 1] on the GPU before CPU transfer
                var_min = variance_map_tensor.min()
                var_max = variance_map_tensor.max()
                if var_max - var_min > 1e-8:
                    u_map_tensor = (variance_map_tensor - var_min) / (var_max - var_min)
                else:
                    u_map_tensor = torch.zeros_like(variance_map_tensor)
                    
                u_map = u_map_tensor.squeeze().cpu().numpy()
                
            else:
                for i in range(num_proj):
                    angle = np.array([angles_deg[i]])
                    sino_slice = limited_sinogram[:, i:i+1]
                    # Raw unfiltered back projection of a single projection
                    b_i = physics_operator.back_project(sino_slice, angle)
                    b_maps.append(b_i)
                    
                # Stack and compute variance
                b_maps = np.stack(b_maps, axis=0)
                variance_map = np.var(b_maps, axis=0)
            
                # normalize the variance to [0, 1]
                var_min, var_max = variance_map.min(), variance_map.max()
                if var_max - var_min > 1e-8:
                    u_map = (variance_map - var_min) / (var_max - var_min)
                else:
                    u_map = np.zeros_like(variance_map)
                
            # crop to target dims
            H, W = reconstruction.shape
            if H > target_h or W > target_w:
                print(f"SIRT reconstruction dimensions different from expected: {H}, {W} instead of {target_h}, {target_w}")
                start_y = (H - target_h) // 2
                start_x = (W - target_w) // 2
                reconstruction = reconstruction[start_y:start_y+target_h, start_x:start_x+target_w]
                u_map = u_map[start_y:start_y+target_h, start_x:start_x+target_w]
            
            # Force contiguous memory
            reconstruction = np.ascontiguousarray(reconstruction, dtype=np.float32)
            u_map = np.ascontiguousarray(u_map, dtype=np.float32)
            
            # Save SIRT
            out_name_sirt = f"{base_name}_cfg_{cfg_idx}.mrc"
            out_path_sirt = os.path.join(sirt_output_dir, out_name_sirt)
            with mrcfile.new(out_path_sirt, overwrite=True) as mrc_out:
                mrc_out.set_data(reconstruction)
                
            # Save Uncertainty Map
            out_name_unc = f"{base_name}_cfg_{cfg_idx}_unc.mrc"
            out_path_unc = os.path.join(sirt_output_dir, out_name_unc)
            with mrcfile.new(out_path_unc, overwrite=True) as mrc_out:
                mrc_out.set_data(u_map)

if __name__ == "__main__":
    generate_limited_sirt_dataset()