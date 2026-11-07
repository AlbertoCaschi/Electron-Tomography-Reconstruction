import os
import csv
import random
import math
from cDDPM_v2.config import CONFIG

def generate_acquisition_configs(
    output_csv_path="./cDDPM_v2/dataset/sirt_configurations.csv", 
    num_objects=CONFIG["data"]["train_samples"] + CONFIG["data"]["val_samples"], 
    views_per_object=CONFIG["acquisition"]["views_per_object"],
    tilt_bounds=CONFIG["acquisition"]["tilt_bounds"],
    proj_bounds=CONFIG["acquisition"]["projection_bounds"],
    max_step=CONFIG["acquisition"].get("max_step", 10.0),
    min_step=CONFIG["acquisition"].get("min_step", 2.0)
):
    # CSV header: object_id, cfg_0, cfg_1, ...
    header = ["object_id"] + [f"cfg_{i}" for i in range(views_per_object)]
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
    
    with open(output_csv_path, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        
        for obj_idx in range(num_objects):
            cfgs = []
            
            for _ in range(views_per_object):
                while True:
                    # Sample a random tilt
                    t_val = round(random.uniform(tilt_bounds[0], tilt_bounds[1]), 2)
                    total_angle = 2 * t_val
                    
                    # Derive required projections to satisfy the step constraints:
                    # step = total_angle / (p_val - 1)
                    min_allowed_p = math.ceil((total_angle / max_step) + 1)
                    max_allowed_p = math.floor((total_angle / min_step) + 1)
                    
                    # Intersect with the global projection bounds (4 to 20)
                    valid_p_min = max(proj_bounds[0], min_allowed_p)
                    valid_p_max = min(proj_bounds[1], max_allowed_p)
                    
                    # If a valid configuration exists, sample it and break the loop
                    if valid_p_min <= valid_p_max:
                        p_val = random.randint(valid_p_min, valid_p_max)
                        break
                
                cfgs.append(f"{t_val}_{p_val}")
            
            row = [f"sino_{obj_idx:04d}"] + cfgs
            writer.writerow(row)
            
    print(f"--> Saved {output_csv_path}")
    print(f"--> Total Objects: {num_objects} | Configurations per object: {views_per_object}")

if __name__ == "__main__":
    generate_acquisition_configs()