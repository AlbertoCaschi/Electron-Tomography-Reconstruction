import os
import csv
import random
from cDDPM_v2.config import CONFIG

def generate_acquisition_configs(
    output_csv_path="./cDDPM_v2/dataset/sirt_configurations.csv", 
    num_objects=CONFIG["data"]["train_samples"] + CONFIG["data"]["val_samples"], 
    views_per_object=CONFIG["acquisition"]["views_per_object"],
    tilt_bounds=CONFIG["acquisition"]["tilt_bounds"],
    proj_bounds=CONFIG["acquisition"]["projection_bounds"]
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
            
            # Random sampling across all views based on the config bounds
            for _ in range(views_per_object):
                # random wedge (+-) in [tilt_bounds[0], tilt_bounds[1]]. E.g. +-10.67°
                t_val = round(random.uniform(tilt_bounds[0], tilt_bounds[1]), 2)
                # random number of projections in [proj_bounds[0], proj_bounds[1]]. E.g. 9
                p_val = random.randint(proj_bounds[0], proj_bounds[1])
                # string containing the config e.g. "10.67_9"
                cfgs.append(f"{t_val}_{p_val}")
            
            # Write each config of an object to a row of the CSV
            row = [f"sino_{obj_idx:04d}"] + cfgs
            writer.writerow(row)
            
    print(f"--> Saved {output_csv_path}")
    print(f"--> Total Objects: {num_objects} | Configurations per object: {views_per_object}")

if __name__ == "__main__":
    generate_acquisition_configs()