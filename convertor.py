import json
import os
from collections import defaultdict

import numpy as np

DATASET_ROOT = "./kitti-data"
LEFT_IMAGES_DIR = os.path.join(DATASET_ROOT, "data_2d_raw/2013_05_28_drive_0009_sync/image_00/data_rect")
RIGHT_IMAGES_DIR = os.path.join(DATASET_ROOT, "data_2d_raw/2013_05_28_drive_0009_sync/image_01/data_rect")
POSES_FILE = os.path.join(DATASET_ROOT, "data_poses/2013_05_28_drive_0009_sync/cam0_to_world.txt")
CALIBRATION_FILE = os.path.join(DATASET_ROOT, "calibration/perspective.txt")
POINT_CLOUD_FILE = os.path.join(
    DATASET_ROOT, "data_3d_semantics/train/2013_05_28_drive_0009_sync/static/0000000778_0000001026.ply"
)
OUTPUT_FILE = "./transforms.json"

STARTING_FRAME = 980
ENDING_FRAME = 1058
AABB_SCALE = 16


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
    Rotates the camera 180 degrees around the Y-axis and then around the Z-axis.

    Args:
        transform_matrix (list[list[float]]): Original 4x4 transform matrix.

    Returns:
        list[list[float]]: Transformed 4x4 matrix.
    """
    rotate_180_y = np.array(
        [
            [-1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, -1, 0],
            [0, 0, 0, 1],
        ],
        dtype=float,
    )
    rotate_180_z = np.array(
        [
            [-1, 0, 0, 0],
            [0, -1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ],
        dtype=float,
    )
    new_transform = np.array(transform_matrix) @ rotate_180_y @ rotate_180_z
    return new_transform.tolist()


def adjust_transform_with_intrinsics(transform_matrix, tx):
    """
    Adjusts the camera extrinsics to account for the translation in the x direction.

    Args:
        transform_matrix (list[list[float]]): Original 4x4 transform matrix.
        tx (float): Translation in the x direction (normalized by focal length).

    Returns:
        list[list[float]]: Adjusted 4x4 transform matrix.
    """
    adjusted_matrix = np.array(transform_matrix)
    adjusted_matrix[0, 3] += tx  # Apply translation in the x direction
    return adjusted_matrix.tolist()


def generate_pose_noise(rotation_noise_std=0.001, translation_noise_std=0.0001):
    matrix = np.eye(4)

    matrix[:3, :3] += np.random.normal(0, rotation_noise_std, size=(3, 3))
    matrix[:3, 3] += np.random.normal(0, translation_noise_std, size=(3,))

    return matrix


def generate_transforms(
    left_images_dir: str,
    right_images_dir: str,
    intrinsics: dict[str, dict[str, float]],
    poses: dict[int, list[list[float]]],
    point_cloud_file: str,
    output_file: str,
) -> None:
    # TODO: right camera images might be wrong

    frames = []
    left_image_files = sorted(os.listdir(left_images_dir))
    right_image_files = sorted(os.listdir(right_images_dir))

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
    right_camera_noise = generate_pose_noise()
    for image_file in right_image_files:
        frame_id = int(image_file.split(".")[0])  # Extract frame ID from file name
        if STARTING_FRAME <= frame_id <= ENDING_FRAME:
            if frame_id not in poses:
                skipped_frames += 1
                continue

            adjusted_transform = adjust_transform_with_intrinsics(poses[frame_id], intrinsics["right"].get("tx", 0))
            adjusted_transform = rotate_camera_origin(adjusted_transform)

            # Apply the same noise transformation to all right camera frames
            noisy_transform = right_camera_noise @ np.array(adjusted_transform)  # Add noise to right camera poses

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

    print(f"Processed {processed_frames} frames, skipped {skipped_frames} frames due to missing poses.")
    print(f"Number of left camera frames (non-trainable): {len(left_camera_indices)}")
    print(f"Number of right camera frames (trainable): {processed_frames - len(left_camera_indices)}")

    data = {
        "camera_model": "OPENCV",
        "aabb_scale": AABB_SCALE,
        "frames": frames,
        "ply_file_path": point_cloud_file,
        "non_trainable_camera_indices": left_camera_indices,
    }

    with open(output_file, "w") as f:
        json.dump(data, f, indent=4)


def main():
    intrinsics = load_intrinsics(CALIBRATION_FILE)
    poses = load_poses(POSES_FILE)
    generate_transforms(LEFT_IMAGES_DIR, RIGHT_IMAGES_DIR, intrinsics, poses, POINT_CLOUD_FILE, OUTPUT_FILE)

    print(f"Transforms.json generated at {OUTPUT_FILE}\n")
    print("Next you will need to run the following command:")
    print(
        f"ns-train splatfacto --data {os.path.dirname(OUTPUT_FILE)} --pipeline.model.camera-optimizer.mode=SO3xR3 --start-paused True"
    )


if __name__ == "__main__":
    main()
