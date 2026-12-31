"""Azure Kinect and RealSense camera adapters."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from agenticlab.core.hardware.base import BaseCamera


class KinectCamera(BaseCamera):
    def __init__(self):
        from pyk4a import PyK4A

        self.k4a = PyK4A()
        self.k4a.start()

    def capture(self) -> Tuple[np.ndarray, np.ndarray]:
        capture = self.k4a.get_capture()
        return capture.color[:, :, 2::-1].copy(), capture.transformed_depth  # BGRA

    def close(self) -> None:
        self.k4a.stop()


class RealSenseCamera(BaseCamera):
    def __init__(self):
        import pyrealsense2 as rs

        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
        config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
        self.pipeline.start(config)

        spatial_filter = rs.spatial_filter()
        spatial_filter.set_option(rs.option.filter_magnitude, 5)
        spatial_filter.set_option(rs.option.filter_smooth_alpha, 0.5)
        spatial_filter.set_option(rs.option.filter_smooth_delta, 20)
        temporal_filter = rs.temporal_filter()
        temporal_filter.set_option(rs.option.filter_smooth_alpha, 0.4)
        temporal_filter.set_option(rs.option.filter_smooth_delta, 20)
        # Spatial and temporal filtering run in disparity space.
        self.depth_filters = [
            rs.disparity_transform(True),
            spatial_filter,
            temporal_filter,
            rs.disparity_transform(False),
        ]
        self.align = rs.align(rs.stream.color)

        # Let auto-exposure settle.
        for _ in range(100):
            self.pipeline.wait_for_frames()

    def capture(self) -> Tuple[np.ndarray, np.ndarray]:
        frames = self.align.process(self.pipeline.wait_for_frames())
        depth_frame = frames.get_depth_frame()
        color_frame = frames.get_color_frame()
        if not depth_frame or not color_frame:
            raise RuntimeError("Could not acquire depth or color frames.")

        for depth_filter in self.depth_filters:
            depth_frame = depth_filter.process(depth_frame)
        color = np.asanyarray(color_frame.get_data())
        return color[:, :, ::-1].copy(), np.asanyarray(depth_frame.get_data())

    def close(self) -> None:
        self.pipeline.stop()
