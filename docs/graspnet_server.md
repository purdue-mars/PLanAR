# Optional: run GraspNet as a server

By default, GraspNet runs inside the main program ([installation guide](graspnet_installation.md)). Use a server only if:

- the robot computer has no suitable GPU, or
- you want to keep the GraspNet packages in their own environment.

## 1. Start the server

On the GPU machine, complete the [installation guide](graspnet_installation.md), then run this from the repository root:

```bash
conda activate graspnet
python -m agenticlab.core.perception.graspnet_http --camera Kinect
```

Use `--camera RealSense` to load that checkpoint first. The server switches checkpoints if a request needs the other one. It handles one request at a time.

If the machine has no display, install `xvfb` and put `xvfb-run -a` in front of the `python` command. The server needs it to draw the grasp image that the VLM checks.

## 2. Connect to it

**Same machine:** nothing to do. The address is `http://127.0.0.1:8010`.

**Another machine:** the server has no password or encryption, so use an SSH tunnel. Keep this running on the robot computer:

```bash
ssh -N -L 8010:127.0.0.1:8010 user@gpu-machine
```

The address on the robot computer is then also `http://127.0.0.1:8010`. On a private lab network you can instead start the server with `--host 0.0.0.0`, but then anyone on that network can use it.

## 3. Turn it on

On the robot computer, install this project with `pip install -e .` and set this in `configs/grasp_planner_config.yaml`:

```yaml
  graspnet_server_url: "http://127.0.0.1:8010"
```

Set it back to `null` to use the local GPU again.

## What is different

- No 3D window opens, so you cannot check a grasp before the robot moves. The image is still saved in the grasp planner's output folder.
- The camera settings come from the robot computer. The gripper and network settings (`graspnet_config.yaml`) come from the server.
