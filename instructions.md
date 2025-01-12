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
13. While training, you can check the training at the viser link printed in the terminal.
