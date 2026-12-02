import os
import numpy as np
import mrcfile
from skimage.transform import radon
from skimage.draw import disk, polygon, ellipse
from scipy.interpolate import splprep, splev
from tqdm import tqdm


'''
SYNTHETIC DATA GENERATION:
- rotated_rect: a rotated rectangle
- blob: an oval generated with B-Spline to have a random rounded shape
- wavy_oval: a rotated oval whose perimeter is modulated by 2-3 random sinusoidal harmonics, creating the smooth, multi-lobed/scalloped boundary seen in your reference
- chamfered_rect: a rotated rectangle with 1 to 3 randomly sliced (chamfered) corners, along with optional bright or medium-intensity circular features placed on the edges or interior
- porous_object: a rotated ellipse containing 2-5 internal circular cavities (dark voids) or dense inclusions (bright spots), which helps neural networks learn internal density variations
- concave_block: rotated L-shaped and U-shaped polygons to introduce sharp 90-degree concave corners
- core_shell: multi-layered regular polygons (pentagons, hexagons, or octagons) with a slightly off-center inner core of a different intensity

These objects are then transformed into a sinogram
'''



def rotate_coords(dr, dc, center_r, center_c, angle):
    """Rotates local (dr, dc) coordinates around (center_r, center_c) by angle (radians)."""
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    rr = center_r + dr * cos_a - dc * sin_a
    cc = center_c + dr * sin_a + dc * cos_a
    return rr, cc


def create_phantom(size=362):
    """
    Creates a 2D phantom with 1 or 2 objects of varying complexity:
    - Original shapes: rotated_rect, blob
    - New shapes: wavy_oval, chamfered_rect, porous_object, concave_block, core_shell
    """
    image = np.zeros((size, size), dtype=np.float32)

    # Limit to 1 or 2 objects per image
    num_objects = np.random.randint(1, 3)

    shape_choices = [
        'rotated_rect',
        'blob',
        'wavy_oval',
        'chamfered_rect',
        'porous_object',
        'concave_block',
        'core_shell'
    ]

    for _ in range(num_objects):
        shape_type = np.random.choice(shape_choices)

        # Random center of the object in the image
        center_r = np.random.randint(size // 4, size * 3 // 4)
        center_c = np.random.randint(size // 4, size * 3 // 4)
        intensity = np.random.uniform(0.4, 1.0)

        if shape_type == 'rotated_rect':
            # --- Original: Rotated Rectangle/Square ---
            width = np.random.randint(size // 6, size // 3)
            height = np.random.randint(size // 6, size // 3)
            angle = np.random.uniform(0, 2 * np.pi)

            dr = np.array([-height / 2, height / 2, height / 2, -height / 2])
            dc = np.array([-width / 2, -width / 2, width / 2, width / 2])

            rr_coords, cc_coords = rotate_coords(dr, dc, center_r, center_c, angle)
            rr, cc = polygon(rr_coords, cc_coords, shape=(size, size))
            image[rr, cc] = intensity

            if np.random.rand() > 0.5:
                num_satellites = np.random.randint(1, 4)
                for _ in range(num_satellites):
                    sat_r = center_r + np.random.randint(-height, height)
                    sat_c = center_c + np.random.randint(-width, width)
                    sat_radius = np.random.randint(8, 20)
                    sat_intensity = np.random.uniform(0.5, 1.0)

                    rr_sat, cc_sat = disk((sat_r, sat_c), sat_radius, shape=(size, size))
                    image[rr_sat, cc_sat] = sat_intensity

        elif shape_type == 'blob':
            # --- Original: Smooth Irregular Blob ---
            base_radius = np.random.randint(size // 6, size // 3)
            num_points = 8
            angles = np.linspace(0, 2 * np.pi, num_points, endpoint=False)
            radii = base_radius * np.random.uniform(0.75, 1.25, len(angles))

            r = np.append(center_r + radii * np.sin(angles), center_r + radii[0] * np.sin(angles[0]))
            c = np.append(center_c + radii * np.cos(angles), center_c + radii[0] * np.cos(angles[0]))

            tck, _ = splprep([r, c], s=0, per=True)
            unew = np.linspace(0, 1, 200)
            out = splev(unew, tck)

            rr, cc = polygon(out[0], out[1], shape=(size, size))
            image[rr, cc] = intensity

        elif shape_type == 'wavy_oval':
            # --- New (Image 1 style): Detailed Wavy / Scalloped Oval ---
            a = np.random.randint(size // 6, size // 3)
            b = np.random.randint(int(a * 0.7), a)
            angle = np.random.uniform(0, 2 * np.pi)

            theta = np.linspace(0, 2 * np.pi, 300, endpoint=False)

            # Sum 2-3 sinusoidal harmonics to create organic, multi-lobed edges
            modulation = np.ones_like(theta)
            num_harmonics = np.random.randint(2, 4)
            for _ in range(num_harmonics):
                freq = np.random.randint(5, 14)
                amp = np.random.uniform(0.03, 0.08)
                phase = np.random.uniform(0, 2 * np.pi)
                modulation += amp * np.sin(freq * theta + phase)

            dr = a * modulation * np.sin(theta)
            dc = b * modulation * np.cos(theta)

            rr_coords, cc_coords = rotate_coords(dr, dc, center_r, center_c, angle)
            rr, cc = polygon(rr_coords, cc_coords, shape=(size, size))
            image[rr, cc] = intensity

        elif shape_type == 'chamfered_rect':
            # --- New (Image 2 style): Rectangle with Cut Corners + Edge/Internal Circles ---
            width = np.random.randint(size // 5, int(size * 0.4))
            height = np.random.randint(size // 5, int(size * 0.4))
            angle = np.random.uniform(0, 2 * np.pi)

            corners = np.array([
                [-height / 2, -width / 2],
                [height / 2, -width / 2],
                [height / 2, width / 2],
                [-height / 2, width / 2]
            ], dtype=np.float32)

            # Randomly cut 1 to 3 corners
            num_cuts = np.random.randint(1, 4)
            cut_indices = np.random.choice(4, size=num_cuts, replace=False)
            max_cut = min(width, height) * 0.35

            new_vertices = []
            for i in range(4):
                curr_pt = corners[i]
                if i in cut_indices:
                    prev_pt = corners[(i - 1) % 4]
                    next_pt = corners[(i + 1) % 4]

                    v_prev = prev_pt - curr_pt
                    v_next = next_pt - curr_pt
                    v_prev /= np.linalg.norm(v_prev)
                    v_next /= np.linalg.norm(v_next)

                    cut_dist = np.random.uniform(max_cut * 0.3, max_cut)
                    new_vertices.append(curr_pt + cut_dist * v_prev)
                    new_vertices.append(curr_pt + cut_dist * v_next)
                else:
                    new_vertices.append(curr_pt)

            new_vertices = np.array(new_vertices)
            rr_coords, cc_coords = rotate_coords(
                new_vertices[:, 0], new_vertices[:, 1], center_r, center_c, angle
            )
            rr, cc = polygon(rr_coords, cc_coords, shape=(size, size))
            image[rr, cc] = intensity

            # Add bright/medium circular features along edges or inside
            if np.random.rand() > 0.3:
                num_circles = np.random.randint(1, 5)
                for _ in range(num_circles):
                    local_r = np.random.uniform(-height / 2, height / 2)
                    local_c = np.random.uniform(-width / 2, width / 2)
                    circ_r, circ_c = rotate_coords(local_r, local_c, center_r, center_c, angle)
                    circ_radius = np.random.randint(6, 22)
                    circ_intensity = np.random.uniform(0.5, 1.0)

                    rr_c, cc_c = disk((circ_r, circ_c), circ_radius, shape=(size, size))
                    image[rr_c, cc_c] = circ_intensity

        elif shape_type == 'porous_object':
            # --- New: Object with Internal Cavities (Voids) or Dense Inclusions ---
            r_rad = np.random.randint(size // 6, size // 3)
            c_rad = np.random.randint(size // 6, size // 3)
            angle = np.random.uniform(0, 2 * np.pi)

            rr, cc = ellipse(center_r, center_c, r_rad, c_rad, shape=(size, size), rotation=angle)
            image[rr, cc] = intensity

            num_pores = np.random.randint(2, 6)
            for _ in range(num_pores):
                # Keep pores mostly inside the parent ellipse
                offset_r = np.random.uniform(-r_rad * 0.5, r_rad * 0.5)
                offset_c = np.random.uniform(-c_rad * 0.5, c_rad * 0.5)
                pr, pc = rotate_coords(offset_r, offset_c, center_r, center_c, angle)
                p_radius = np.random.randint(6, max(8, min(r_rad, c_rad) // 3))

                # 70% chance of a dark cavity/void, 30% chance of a bright inclusion
                if np.random.rand() < 0.7:
                    pore_intensity = np.random.uniform(0.0, intensity * 0.3)
                else:
                    pore_intensity = np.random.uniform(min(1.0, intensity + 0.15), 1.0)

                rr_p, cc_p = disk((pr, pc), p_radius, shape=(size, size))
                image[rr_p, cc_p] = pore_intensity

        elif shape_type == 'concave_block':
            # --- New: Concave L-Shape or U-Shape Block ---
            w = np.random.randint(size // 5, int(size * 0.35))
            h = np.random.randint(size // 5, int(size * 0.35))
            angle = np.random.uniform(0, 2 * np.pi)

            if np.random.rand() > 0.5:
                # L-shape
                t_w = w * np.random.uniform(0.3, 0.5)
                t_h = h * np.random.uniform(0.3, 0.5)
                pts = np.array([
                    [-h / 2, -w / 2],
                    [h / 2, -w / 2],
                    [h / 2, w / 2],
                    [h / 2 - t_h, w / 2],
                    [h / 2 - t_h, -w / 2 + t_w],
                    [-h / 2, -w / 2 + t_w]
                ])
            else:
                # U-shape
                t_w = w * np.random.uniform(0.22, 0.35)
                t_h = h * np.random.uniform(0.25, 0.45)
                pts = np.array([
                    [-h / 2, -w / 2],
                    [h / 2, -w / 2],
                    [h / 2, w / 2],
                    [-h / 2, w / 2],
                    [-h / 2, w / 2 - t_w],
                    [h / 2 - t_h, w / 2 - t_w],
                    [h / 2 - t_h, -w / 2 + t_w],
                    [-h / 2, -w / 2 + t_w]
                ])

            rr_coords, cc_coords = rotate_coords(pts[:, 0], pts[:, 1], center_r, center_c, angle)
            rr, cc = polygon(rr_coords, cc_coords, shape=(size, size))
            image[rr, cc] = intensity

        elif shape_type == 'core_shell':
            # --- New: Multi-Layered Core-Shell Polygon (e.g., Hexagon/Octagon) ---
            num_sides = np.random.choice([5, 6, 8])
            outer_radius = np.random.randint(size // 6, size // 3)
            angle = np.random.uniform(0, 2 * np.pi)

            angles = np.linspace(0, 2 * np.pi, num_sides, endpoint=False) + angle
            outer_r = center_r + outer_radius * np.sin(angles)
            outer_c = center_c + outer_radius * np.cos(angles)
            rr, cc = polygon(outer_r, outer_c, shape=(size, size))
            image[rr, cc] = intensity

            # Inner core (slightly off-center with different intensity)
            inner_radius = outer_radius * np.random.uniform(0.4, 0.7)
            shift_r = np.random.uniform(-outer_radius * 0.1, outer_radius * 0.1)
            shift_c = np.random.uniform(-outer_radius * 0.1, outer_radius * 0.1)
            inner_r = (center_r + shift_r) + inner_radius * np.sin(angles)
            inner_c = (center_c + shift_c) + inner_radius * np.cos(angles)
            core_intensity = np.random.uniform(0.1, 1.0)

            rr_in, cc_in = polygon(inner_r, inner_c, shape=(size, size))
            image[rr_in, cc_in] = core_intensity

    # Normalize to [0, 1]
    image = np.clip(image, 0.0, 1.0)
    return image


def generate_dataset(output_dir="./cDDPM_v2/dataset/synthetic_raw", num_samples=10, target_size=(181, 362)):
    """
    Generates phantoms, performs forward projection, and saves as MRC.
    """
    os.makedirs(output_dir, exist_ok=True)
    print(f"Generating {num_samples} synthetic sinograms...")

    num_angles = target_size[0]
    angles_deg = np.linspace(-90, 90, num_angles)
    detector_size = target_size[1]

    for i in tqdm(range(num_samples)):
        phantom = create_phantom(size=detector_size)
        sinogram = radon(phantom, theta=angles_deg, circle=True)
        sinogram = sinogram.astype(np.float32)

        sino_min, sino_max = sinogram.min(), sinogram.max()
        if sino_max - sino_min > 1e-6:
            sinogram = (sinogram - sino_min) / (sino_max - sino_min)

        file_path = os.path.join(output_dir, f"synthetic_sino_{i:04d}.mrc")
        with mrcfile.new(file_path, overwrite=True) as mrc:
            mrc.set_data(sinogram)


if __name__ == "__main__":
    generate_dataset(num_samples=10000)
    print("Synthetic dataset generation complete!")