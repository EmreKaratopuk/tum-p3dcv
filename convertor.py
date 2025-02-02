import json
import os
from collections import defaultdict

import numpy as np
import pickle
import torch

DATASET_ROOT = "./kitti-data"
LEFT_IMAGES_DIR = os.path.join(DATASET_ROOT, "data_2d_raw/2013_05_28_drive_0009_sync/image_00/data_rect")
RIGHT_IMAGES_DIR = os.path.join(DATASET_ROOT, "data_2d_raw/2013_05_28_drive_0009_sync/image_01/data_rect")
POSES_FILE = os.path.join(DATASET_ROOT, "data_poses/2013_05_28_drive_0009_sync/cam0_to_world.txt")
CALIBRATION_FILE = os.path.join(DATASET_ROOT, "calibration/perspective.txt")
POINT_CLOUD_FILE = os.path.join(
    DATASET_ROOT, "data_3d_semantics/train/2013_05_28_drive_0009_sync/static/0000002826_0000003034.ply"
)
OUTPUT_FILE = "./transforms.json"

STARTING_FRAME = 2854
ENDING_FRAME = 2932
AABB_SCALE = 16

# Load configuration from config.json
with open('config.json') as config_file:
    config = json.load(config_file)

# Use parameters from config
rotation_noise_std = config['rotation_noise_std']
translation_noise_std = config['translation_noise_std']

print(f"rotation noise std: {rotation_noise_std}")
print(f"translation noise std: {translation_noise_std}")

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
    """
    Converts from KITTI convention (x=right, y=down, z=forward)
    to Nerfstudio convention (x=right, y=up, z=back).
    We need to:
    1. Flip Y (down to up)
    2. Flip Z (forward to back)

    Args:
        transform_matrix (list[list[float]]): Original 4x4 transform matrix.

    Returns:
        list[list[float]]: Transformed 4x4 matrix.
    """
    # This matrix flips Y and Z axes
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
    """
    Adjusts the camera extrinsics to account for the translation in the x direction.

    Args:
        transform_matrix (list[list[float]]): Original 4x4 transform matrix.
        tx (float): Translation in the x direction (normalized by focal length).

    Returns:
        list[list[float]]: Adjusted 4x4 transform matrix.
    """
    shift = np.eye(4)
    shift[0, 3] = -tx
    adjusted_matrix = np.array(transform_matrix) @ shift
    return adjusted_matrix.tolist()


def generate_pose_noise():
    matrix = np.eye(4)
    rotation_noise = np.random.normal(0, rotation_noise_std, size=(3, 3))
    translation_noise = np.random.normal(0, translation_noise_std, size=(3,))
    matrix[:3, :3] += rotation_noise
    matrix[:3, 3] += translation_noise

    return matrix, rotation_noise, translation_noise


def calculate_transform_error(target_transform, current_transform):
    target = np.array(target_transform)
    current = np.array(current_transform)

    # Calculate rotation and translation errors
    rotation_error = np.sum(np.abs(target[:3, :3] - current[:3, :3]))
    translation_error = np.sum(np.abs(target[:3, 3] - current[:3, 3]))

    return rotation_error, translation_error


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
    left_camera_indices = []  # Track indices of left camera frames
    for image_file in left_image_files:
        frame_id = int(image_file.split(".")[0])  # Extract frame ID from file name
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
            left_camera_indices.append(processed_frames)  # Store the index of this left camera frame
            processed_frames += 1

    # Generate a single noise transformation that will be applied to all right camera frames
    right_camera_noise, right_camera_rotation_noise, right_camera_translation_noise = generate_pose_noise()
    print(f"Initial right camera rotation noise to be applied: {right_camera_rotation_noise}")
    print(f"Initial right camera translation noise to be applied: {right_camera_translation_noise}")

    total_rotation_error = 0
    total_translation_error = 0
    right_frames_count = 0
    for image_file in right_image_files:
        frame_id = int(image_file.split(".")[0])  # Extract frame ID from file name
        if STARTING_FRAME <= frame_id <= ENDING_FRAME:
            if frame_id not in poses:
                skipped_frames += 1
                continue

            # Get original transform
            adjusted_transform = move_transform_matrix(poses[frame_id], intrinsics["right"].get("tx", 0))
            adjusted_transform = rotate_camera_origin(adjusted_transform)
            adjusted_transforms.append(adjusted_transform)

            # Apply noise to get noisy transform
            noisy_transform = right_camera_noise @ np.array(adjusted_transform)

            # Calculate error for this frame
            rotation_error, translation_error = calculate_transform_error(adjusted_transform, noisy_transform)
            total_rotation_error += rotation_error
            total_translation_error += translation_error
            right_frames_count += 1

            frame_data = {
                "file_path": os.path.join(right_images_dir, image_file),
                "transform_matrix": noisy_transform.tolist(),
                **intrinsics["right"],
                "k1": 0.0,
                "k2": 0.0,
                "p1": 0.0,
                "p2": 0.0,
            }
            frames.append(frame_data)
            processed_frames += 1

    if right_frames_count > 0:
        print(f"\nAverage rotation error across all right camera frames: {total_rotation_error / right_frames_count:.6f}")
        print(f"Average translation error across all right camera frames: {total_translation_error / right_frames_count:.6f}")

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
    generate_transforms(LEFT_IMAGES_DIR, RIGHT_IMAGES_DIR, intrinsics, poses, POINT_CLOUD_FILE, OUTPUT_FILE)

    print(f"Transforms.json generated at {OUTPUT_FILE}\n")


if __name__ == "__main__":
    main()
