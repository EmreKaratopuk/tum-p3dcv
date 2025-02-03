# Installation Instructions

1. Go to https://master.garching.cluster.campar.in.tum.de/home.html
2. Click submit job, choose "Config Editor"
3. Copy and paste the contents of tum-cluster-config.yaml into the text box
4. Click submit
5. Wait for the job to start
6. Once the job is running, click on the job name to open the job details
7. Click "SSH Info" to get the ssh command to connect to the cluster
8. Connect to the cluster with VSCode
9. Once connected, install git and clone this repo: `git clone https://github.com/anilzeybek/tum-p3dcv.git`
10. cd into the repo: `cd tum-p3dcv`, and run the following command to download kitti data:
    ```
    ./quicksetup.sh
    ```
11. Run the following command to convert the kitti data to the format expected by the nerfstudio (transforms.json):
    ```
    python convertor.py
    ```
12. Last command will print the command to start the training with 3d-gs. Run it.

Ensure dataset is structured in the following manner:

tum-p3dcv/
├── kitti-data/
│   ├── calibration/
│   │   ├── calib_cam_to_pose.txt
│   │   ├── calib_cam_to_velo.txt
│   │   ├── calib_sick_to_velo.txt
│   │   ├── image_02.yaml
│   │   ├── image_03.yaml
│   │   └── perspective.txt
│   ├── data_2d_raw/
│   │   └── 2013_05_28_drive_0009_sync/
│   ├── data_3d_semantics/
│   │   └── train/
│   └── data_poses/
│       └── 2013_05_28_drive_0009_sync/
├── nerfstudio/
etc ├── ...
    etc
    
    
# Running Instructions

1. Select your calibration configuration in the config.json file
2. Ensure you have your nerfstudio conda environment activated
3. Simply run the launch_calibration.py file
4. While training, you can check the training at the viser link printed in the terminal.

# Configuration Parameters

## Algorithm
- The `algorithm` parameter specifies which algorithm to use during training.
- Acceptable values are:
  - `splatfacto`: Uses 3D Gaussian Splatting.
  - `nerfacto`: Uses NeRF.

Please ensure that the value is set correctly in the `config.json` file. The default is splatfacto due to higher reconstruction accuracy. 

(let's find out if one reconstruction algorithm is better than the other in terms of calibration accuracy!)

## Additional Parameters
- The `rotation_noise_std` parameter is in radians, where 0.01 ≈ 0.57°. 
- The `translation_noise_std` is in meters, where 0.01 = 1 cm. 
- 0.01 and 0.01 represent realistic miscalibration errors. 
- That level of error is unnoticable to the naked eye however, so set both values to 0.1 to see the noise working.

# Explanations

## Injecting noise

For now, we consider the LIDAR and left camera to be perfect and ground truth and only inject noise to the right camera. That noise is random, but consistent among all image pairs (i.e. the rotation and translation noise between two pairs of images - left and right - is consistent among all pairs of frames) 

(there is potentially a bug where the error is indeed the same for all frames, but relative to world reference, instead of relative to its left image counterpart, which would explain the drift during the right hand turn of the car that we were observing yesterday. However, today, no drift is noticeable and the noise seems to be applied correctly relative to the left image)

The strength of the noise can be changed in the config file.