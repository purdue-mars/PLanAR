# GraspNet installation (Linux, NVIDIA GPU)

This is the default setup: GraspNet runs on the same machine as the rest of the code. To run it on another machine, see [graspnet_server.md](graspnet_server.md).

It uses the open-source [graspness](https://github.com/graspnet/graspness_unofficial) network, not the licensed AnyGrasp SDK. Its license allows **noncommercial research use only** and does not allow redistribution, so you download it yourself in step 7.

The versions below are for Python 3.10, PyTorch 2.4.0, and CUDA 12.1 on an RTX 3080. Run every command in the same terminal, because step 4 sets variables that later steps need.

## 1. Create the environment

```bash
conda create -n graspnet python=3.10 -y
conda activate graspnet
python -m pip install --upgrade pip
```

## 2. Install PyTorch and build tools

```bash
pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
pip install --force-reinstall "setuptools<60" "numpy==1.26.4" wheel ninja cmake
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Expected: `2.4.0+cu121 True` and your GPU name. If it prints `False` or fails, fix the NVIDIA driver before you go on.

## 3. Install the compiler and CUDA toolchain

Take all of these from conda. Do not mix in a CUDA toolchain from pip or the system.

```bash
conda install -c conda-forge "gcc_linux-64=11.*" "gxx_linux-64=11.*" cuda-nvcc=12.1 -y
conda install -c anaconda openblas-devel -y
conda install -c conda-forge "cuda-version=12.1" cuda-nvcc cuda-cudart-dev cuda-nvrtc-dev \
  libcublas-dev libcusparse-dev libcurand-dev libcusolver-dev cuda-nvtx-dev -y
```

## 4. Set the build variables

```bash
conda activate graspnet
export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CUDA_HOME/bin:$PATH"
export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
export LDFLAGS="-Wl,-rpath,$CONDA_PREFIX/lib $LDFLAGS"
export MAX_JOBS=8
export TORCH_CUDA_ARCH_LIST="8.6"  # RTX 30 series; use 8.9 for RTX 40 series
nvcc --version                     # should say 12.1
```

## 5. Build MinkowskiEngine

This is the slowest and most fragile step. Run it outside this repository.

```bash
git clone --branch cuda-12-1 https://github.com/chenxi-wang/MinkowskiEngine.git
cd MinkowskiEngine
python setup.py install --blas=openblas \
  --blas_include_dirs="$CONDA_PREFIX/include" --blas_library_dirs="$CONDA_PREFIX/lib"
cd ..
python -c "import MinkowskiEngine as ME; print(ME.__version__)"
```

To retry after a failed build, first run `pip uninstall -y MinkowskiEngine` and `rm -rf build dist *.egg-info` inside the `MinkowskiEngine` folder.

## 6. Install the Python packages

```bash
pip install "numpy==1.26.4" scipy "transforms3d>=0.4.2" open3d trimesh tqdm Pillow \
  opencv-python matplotlib pywavefront scikit-image autolab_core autolab-perception \
  cvxopt dill h5py scikit-learn
pip install --no-deps graspnetAPI==1.2.11
python -c "from graspnetAPI import GraspGroup; print('graspnetAPI ok')"
```

Keep `--no-deps`: without it, graspnetAPI asks for `numpy==1.20.3`, which breaks this environment.

## 7. Get graspness and build its extensions

Run this from the root of this repository. The patch only changes `knn`, so that it compiles with PyTorch 2.

```bash
git clone https://github.com/graspnet/graspness_unofficial.git third_party/graspness_unofficial
cd third_party/graspness_unofficial
git checkout b5abf5aaaf3a797514f89161d8ccc8dfc2ec0eca
git apply ../graspness_knn_torch2.patch
(cd knn && python setup.py install)
(cd pointnet2 && python setup.py install)
cd ../..
```

## 8. Download the checkpoints

These are the weights linked in the graspness README. Get the one that matches your camera, or both. Loading a checkpoint can run code stored in the file, so only use files from a source you trust.

```bash
pip install gdown
mkdir -p data/checkpoints
gdown 10o5fc8LQsbI8H0pIC2RTJMNapW9eczqF -O data/checkpoints/minkuresunet_kinect.tar
gdown 1RfdpEM2y0x98rV28d7B2Dg8LLFKnBkfL -O data/checkpoints/minkuresunet_realsense.tar
```

## 9. Install this project

```bash
pip install -e .
python -c "import numpy; print(numpy.__version__)"  # should still be 1.26.4
```

Use this environment to run the whole pipeline.

## 10. Test it

This runs the Kinect checkpoint on a made-up scene: a 4 cm box on a flat table.

```bash
python - <<'PY'
import numpy as np
import yaml
from agenticlab.core.perception.graspnet_wrapper import GraspNetWrapper

config = yaml.safe_load(open("configs/graspnet_config.yaml"))
camera = yaml.safe_load(open("configs/camera_config.yaml"))["Kinect"]
depth = np.full((720, 1280), 600, dtype=np.uint16)
depth[340:384, 620:664] = 550
mask = np.zeros(depth.shape, dtype=bool)
mask[280:444, 560:724] = True
color = np.zeros((720, 1280, 3), dtype=np.uint8)

translation, rotation, width, _ = GraspNetWrapper(config).predict(
    color, depth, mask, camera, "Kinect", render=False
)
print("translation:", translation, "width:", width)
PY
```

It should print a translation in meters, with the last value around 0.55 to 0.6. `NoGraspError` means the installation works but this simple scene gave no usable grasp; try a real image instead.

When everything works, save the exact versions:

```bash
conda env export --no-builds > env_graspnet_working.yml
pip freeze > pip_graspnet_working.txt
```

## Settings to check before using a robot

- In `configs/graspnet_config.yaml`, measure `grasp_max_width`, `finger_width`, and `finger_length` for your gripper.
- `tcp_at_fingertips` in the same file: set it to `true` if your robot's TCP is at the fingertips. With `false`, such a robot grasps up to 4 cm too shallow.
- `angle_threshold`: grasps tilted further than this are refused.
- In `configs/camera_config.yaml`, use your own camera intrinsics, hand-eye calibration, and `factor_depth`. A wrong `factor_depth` gives wrong positions with no error.
- `visualize_grasp: True` in `configs/grasp_planner_config.yaml` shows every grasp and waits until you close the window. Keep it on for your first runs.

## Common problems

- **`Open3D could not open a window`**: the machine has no display. Set `visualize_grasp: False`, install `xvfb`, and start your program with `xvfb-run -a python ...`.
- **`no kernel image is available`**: `TORCH_CUDA_ARCH_LIST` did not match your GPU. Set it, then rebuild steps 5 and 7.
- **MinkowskiEngine warns about `OMP_NUM_THREADS`**: optional, run `export OMP_NUM_THREADS=12`.
