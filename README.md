# AgenticLab

## TODO LIST

## Quick start

Run the whole pipeline on a recorded picture, with no GPU, robot, or API key:

```bash
pip install -e .
python examples/replay_pipeline.py --mock
```

To use the real LLM and GraspNet (the robot is still a mock):

1. [Install GraspNet](docs/graspnet_installation.md) and run the rest in that environment.
2. Install the task planner, [Fast Downward](https://www.fast-downward.org):
   ```bash
   git clone --depth 1 --branch release-26.6.0 https://github.com/aibasel/downward third_party/downward
   python third_party/downward/build.py
   ```
3. Set your API key and run. The model is set in `configs/pipeline.yaml`.
   ```bash
   export ANTHROPIC_API_KEY=...
   python examples/replay_pipeline.py
   ```

To use your own picture, pass `--color`, `--depth`, `--task`, and `--camera-config`
(a copy of `configs/camera_config.yaml` with your calibration). A wrist camera also
needs `--camera RealSense` and `--tcp-pose`.

## Docs

- [Install GraspNet on a local GPU](docs/graspnet_installation.md) (default)
- [Run GraspNet as a server](docs/graspnet_server.md) (optional)
