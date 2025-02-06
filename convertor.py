import json
import os
import pickle
from collections import defaultdict
import math

import numpy as np
import torch

DATASET_ROOT = "./kitti-data"
LEFT_IMAGES_DIR = os.path.join(DATASET_ROOT, "data_2d_raw/2013_05_28_drive_0009_sync/image_00/data_rect")
RIGHT_IMAGES_DIR = os.path.join(DATASET_ROOT, "data_2d_raw/2013_05_28_drive_0009_sync/image_01/data_rect")
POSES_FILE = os.path.join(DATASET_ROOT, "data_poses/2013_05_28_drive_0009_sync/cam0_to_world.txt")
CALIBRATION_FILE = os.path.join(DATASET_ROOT, "calibration/perspective.txt")
POINT_CLOUD_FILE = "0000002826_0000003034_pruned.ply"
OUTPUT_FILE = "./transforms.json"

STARTING_FRAME = 2854
ENDING_FRAME = 2932
AABB_SCALE = 16

with open("config.json") as config_file:
    config = json.load(config_file)

error_config = config['error_config']

def load_intrinsics(calibration_file: str) -> dict[str, dict[str, float]]:
    intrinsics = defaultdict(dict)
    with open(calibration_file, "r") as f:
        for line in f:
            if line.startswith("P_rect_00"):
                values = [float(x) for x in line.split()[1:]]
                intrinsics["left"].update(
                    {
                        "fl_x": values[0],
                        "fl_y": values[5],
                        "cx": values[2],
                        "cy": values[6],
                    }
                )
            if line.startswith("P_rect_01"):
                values = [float(x) for x in line.split()[1:]]
                intrinsics["right"].update(
                    {
                        "fl_x": values[0],
                        "fl_y": values[5],
                        "cx": values[2],
                        "cy": values[6],
                        "tx": values[3] / values[0],  # Translation in x direction (normalized by focal length)
                    }
                )
            if line.startswith("S_rect_00"):
                values = [float(x) for x in line.split()[1:]]
                intrinsics["left"].update(
                    {
                        "w": values[0],
                        "h": values[1],
                    }
                )
            if line.startswith("S_rect_01"):
                values = [float(x) for x in line.split()[1:]]
                intrinsics["right"].update(
                    {
                        "w": values[0],
                        "h": values[1],
                    }
                )
    return dict(intrinsics)


def load_poses(poses_file: str) -> dict[int, list[list[float]]]:
    poses = {}
    with open(poses_file, "r") as f:
        for line in f:
            parts = line.strip().split()
            frame_id = int(parts[0])
            matrix = np.array([float(x) for x in parts[1:]]).reshape(4, 4)
            poses[frame_id] = matrix.tolist()
    return poses


def rotate_camera_origin(transform_matrix):
    conversion = np.array(
        [
            [1, 0, 0, 0],
            [0, -1, 0, 0],  # Flip Y
            [0, 0, -1, 0],  # Flip Z
            [0, 0, 0, 1],
        ],
        dtype=float,
    )
    new_transform = np.array(transform_matrix) @ conversion
    return new_transform.tolist()


def move_transform_matrix(transform_matrix, tx):
    shift = np.eye(4)
    shift[0, 3] = -tx
    adjusted_matrix = np.array(transform_matrix) @ shift
    return adjusted_matrix.tolist()


def calculate_transform_error(target_transform, current_transform):
    target = np.array(target_transform)
    current = np.array(current_transform)
    rotation_error = np.sum(np.abs(target[:3, :3] - current[:3, :3]))
    translation_error = np.sum(np.abs(target[:3, 3] - current[:3, 3]))
    return rotation_error, translation_error


def skew_symmetric(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def rodrigues(rotation_vector):
    theta = np.linalg.norm(rotation_vector)
    if theta < 1e-8:
        return np.eye(3)
    k = rotation_vector / theta
    K = skew_symmetric(k)
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)


def apply_fixed_error(transform_matrix, error_config):
    # Ensure transform_matrix is a NumPy array
    transform_matrix = np.array(transform_matrix)
    
    # Convert cm to meters and degrees to radians
    translation_error = np.array([
        error_config['translation']['x_cm'] / 100,
        error_config['translation']['y_cm'] / 100,
        error_config['translation']['z_cm'] / 100
    ])
    
    rotation_error = np.radians([
        error_config['rotation']['x_deg'],
        error_config['rotation']['y_deg'],
        error_config['rotation']['z_deg']
    ])
    
    # Create rotation matrix from Euler angles
    R_x = np.array([[1, 0, 0],
                   [0, np.cos(rotation_error[0]), -np.sin(rotation_error[0])],
                   [0, np.sin(rotation_error[0]), np.cos(rotation_error[0])]])
    
    R_y = np.array([[np.cos(rotation_error[1]), 0, np.sin(rotation_error[1])],
                   [0, 1, 0],
                   [-np.sin(rotation_error[1]), 0, np.cos(rotation_error[1])]])
    
    R_z = np.array([[np.cos(rotation_error[2]), -np.sin(rotation_error[2]), 0],
                   [np.sin(rotation_error[2]), np.cos(rotation_error[2]), 0],
                   [0, 0, 1]])
    
    rotation_matrix = R_z @ R_y @ R_x
    
    # Apply translation and rotation to transform matrix
    transform_matrix[:3, 3] += translation_error
    transform_matrix[:3, :3] = rotation_matrix @ transform_matrix[:3, :3]
    
    return transform_matrix


def generate_transforms(
    left_images_dir: str,
    right_images_dir: str,
    intrinsics: dict[str, dict[str, float]],
    poses: dict[int, list[list[float]]],
    point_cloud_file: str,
    output_file: str,
) -> None:
    frames = []
    left_image_files = sorted(os.listdir(left_images_dir))
    right_image_files = sorted(os.listdir(right_images_dir))

    adjusted_transforms = []
    processed_frames = 0
    skipped_frames = 0
    left_camera_indices = []

    for image_file in left_image_files:
        frame_id = int(image_file.split(".")[0])
        if STARTING_FRAME <= frame_id <= ENDING_FRAME:
            if frame_id not in poses:
                skipped_frames += 1
                continue

            adjusted_transform = rotate_camera_origin(poses[frame_id])
            adjusted_transforms.append(adjusted_transform)

            frame_data = {
                "file_path": os.path.join(left_images_dir, image_file),
                "transform_matrix": adjusted_transform,
                **intrinsics["left"],
                "k1": 0.0,
                "k2": 0.0,
                "p1": 0.0,
                "p2": 0.0,
            }
            frames.append(frame_data)
            left_camera_indices.append(processed_frames)
            processed_frames += 1

    total_rotation_error = 0
    total_translation_error = 0
    right_frames_count = 0

    for image_file in right_image_files:
        frame_id = int(image_file.split(".")[0])
        if STARTING_FRAME <= frame_id <= ENDING_FRAME:
            if frame_id not in poses:
                skipped_frames += 1
                continue

            adjusted_transform = move_transform_matrix(poses[frame_id], intrinsics["right"].get("tx", 0))
            adjusted_transform = rotate_camera_origin(adjusted_transform)
            adjusted_transforms.append(adjusted_transform)

            # Apply the fixed error using post-multiplication
            transform_matrix = apply_fixed_error(adjusted_transform, error_config)

            rotation_error, translation_error = calculate_transform_error(adjusted_transform, transform_matrix)
            total_rotation_error += rotation_error
            total_translation_error += translation_error
            right_frames_count += 1

            frame_data = {
                "file_path": os.path.join(right_images_dir, image_file),
                "transform_matrix": transform_matrix.tolist(),
                **intrinsics["right"],
                "k1": 0.0,
                "k2": 0.0,
                "p1": 0.0,
                "p2": 0.0,
            }
            frames.append(frame_data)
            processed_frames += 1

    if right_frames_count > 0:
        print(
            f"\nAverage rotation error across all right camera frames: {total_rotation_error / right_frames_count:.6f}"
        )
        print(
            f"Average translation error across all right camera frames: "
            f"{total_translation_error / right_frames_count:.6f}"
        )

    with open("target_transforms.pkl", "wb") as f:
        pickle.dump(torch.tensor(adjusted_transforms), f)

    print(f"Processed {processed_frames} frames, skipped {skipped_frames} frames due to missing poses.")
    print(f"Number of left camera frames (non-trainable): {len(left_camera_indices)}")
    print(f"Number of right camera frames (trainable): {processed_frames - len(left_camera_indices)}")

    data = {
        "camera_model": "OPENCV",
        "aabb_scale": AABB_SCALE,
        "frames": frames,
        "ply_file_path": point_cloud_file,
        "non_trainable_cameras": left_camera_indices,
    }

    with open(output_file, "w") as f:
        json.dump(data, f, indent=4)


def main():
    intrinsics = load_intrinsics(CALIBRATION_FILE)
    poses = load_poses(POSES_FILE)
    
    # Calculate initial error magnitudes
    translation_magnitude = math.sqrt(
        config['error_config']['translation']['x_cm']**2 +
        config['error_config']['translation']['y_cm']**2 +
        config['error_config']['translation']['z_cm']**2
    )
    
    rotation_magnitude = math.sqrt(
        config['error_config']['rotation']['x_deg']**2 +
        config['error_config']['rotation']['y_deg']**2 +
        config['error_config']['rotation']['z_deg']**2
    )

    with open("error-track.txt", "w") as f:
        f.write(f"Initial Errors || Translation: {translation_magnitude:.2f} cm | Rotation: {rotation_magnitude:.2f}°\n")
        f.write("="*50 + "\n")

    # Save initial errors as vectors
    initial_trans = np.array([
        config['error_config']['translation']['x_cm'],
        config['error_config']['translation']['y_cm'],
        config['error_config']['translation']['z_cm']
    ]) / 100  # Convert cm to meters
    
    initial_rot = np.radians([
        config['error_config']['rotation']['x_deg'],
        config['error_config']['rotation']['y_deg'],
        config['error_config']['rotation']['z_deg']
    ])
    
    with open('initial_errors.pkl', 'wb') as f:
        pickle.dump({
            'translation': initial_trans,
            'rotation': initial_rot
        }, f)

    generate_transforms(LEFT_IMAGES_DIR, RIGHT_IMAGES_DIR, intrinsics, poses, POINT_CLOUD_FILE, OUTPUT_FILE)
    print(f"Transforms.json generated at {OUTPUT_FILE}\n")


if __name__ == "__main__":
    main()
