"""Body pose extraction utility using MediaPipe."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

TRACKER_ASSET = Path(__file__).resolve().parent.parent / "assets" / "pose_landmarker_lite.task"
KEYPOINT_LABELS = [
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
]


@dataclass(slots=True)
class BodyKeypoint:
    x: float
    y: float
    z: float
    visibility: float


@dataclass(slots=True)
class ExtractedBodyPose:
    image_landmarks: dict[str, BodyKeypoint]
    world_landmarks: dict[str, BodyKeypoint]
    image_width: int
    image_height: int
    segmentation_mask: np.ndarray | None = None


@lru_cache(maxsize=1)
def _init_pose_tracker() -> Any:
    try:
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions
    except Exception as exc:
        raise RuntimeError(
            "Could not load MediaPipe inside the current environment."
        ) from exc

    if not TRACKER_ASSET.exists():
        raise RuntimeError(
            f"Required model asset not found at {TRACKER_ASSET}."
        )

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(TRACKER_ASSET)),
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=True,
    )
    return PoseLandmarker.create_from_options(options)


def extract_body_keypoints(frame: np.ndarray) -> ExtractedBodyPose | None:
    if frame is None or frame.size == 0:
        return None

    tracker = _init_pose_tracker()

    try:
        from mediapipe import Image as MPImage
        from mediapipe import ImageFormat
    except Exception as exc:
        raise RuntimeError(
            "Could not load MediaPipe image utilities."
        ) from exc

    rgb_array = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_img = MPImage(image_format=ImageFormat.SRGB, data=rgb_array)
    outcome = tracker.detect(mp_img)

    if not outcome.pose_landmarks:
        return None

    raw_pose = outcome.pose_landmarks[0]
    raw_world = outcome.pose_world_landmarks[0] if outcome.pose_world_landmarks else None

    mapped_image: dict[str, BodyKeypoint] = {}
    mapped_world: dict[str, BodyKeypoint] = {}

    for idx, label in enumerate(KEYPOINT_LABELS):
        img_kp = raw_pose[idx]
        mapped_image[label] = BodyKeypoint(
            x=float(img_kp.x),
            y=float(img_kp.y),
            z=float(img_kp.z),
            visibility=float(img_kp.visibility),
        )

        if raw_world is not None:
            w_kp = raw_world[idx]
            mapped_world[label] = BodyKeypoint(
                x=float(w_kp.x),
                y=float(w_kp.y),
                z=float(w_kp.z),
                visibility=float(w_kp.visibility),
            )

    h, w = frame.shape[:2]

    return ExtractedBodyPose(
        image_landmarks=mapped_image,
        world_landmarks=mapped_world,
        image_width=w,
        image_height=h,
        segmentation_mask=_get_body_mask(outcome),
    )


def _get_body_mask(outcome: Any) -> np.ndarray | None:
    seg_masks = getattr(outcome, "segmentation_masks", None)
    if not seg_masks:
        return None

    mask_arr = seg_masks[0].numpy_view()
    if mask_arr.ndim == 3 and mask_arr.shape[-1] == 1:
        return mask_arr[:, :, 0]
    return mask_arr


def check_keypoints_visibility(
    pose: ExtractedBodyPose | None,
    required_labels: list[str],
    threshold: float = 0.5,
) -> bool:
    if pose is None:
        return False

    for label in required_labels:
        kp = pose.image_landmarks.get(label)
        if kp is None or kp.visibility < threshold:
            return False

    return True
