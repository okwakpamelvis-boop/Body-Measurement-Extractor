"""Calculations converting keypoints into physical body metrics."""
from __future__ import annotations

import math

import numpy as np

from app.pose import BodyKeypoint, ExtractedBodyPose, check_keypoints_visibility


FALLBACK_HEIGHT_CM = 170.0
MANDATORY_KEYPOINTS = [
    "nose",
    "left_shoulder",
    "right_shoulder",
    "left_hip",
    "right_hip",
]


def convert_to_pixel_coords(
    kp: BodyKeypoint,
    img_w: int,
    img_h: int,
) -> tuple[int, int]:
    px_x = max(0, min(int(round(kp.x * img_w)), img_w - 1))
    px_y = max(0, min(int(round(kp.y * img_h)), img_h - 1))
    return px_x, px_y


def calc_dist(
    pt1: tuple[int, int],
    pt2: tuple[int, int],
) -> float:
    return math.dist(pt1, pt2)


def find_midpoint_y(*pts: tuple[int, int]) -> int:
    return int(round(sum(p[1] for p in pts) / len(pts)))


def approx_height_px(px_landmarks: dict[str, tuple[int, int]]) -> float | None:
    head_points = [
        px_landmarks[name][1]
        for name in ("nose", "left_eye", "right_eye", "left_ear", "right_ear")
        if name in px_landmarks
    ]
    feet_points = [
        px_landmarks[name][1]
        for name in ("left_ankle", "right_ankle", "left_heel", "right_heel")
        if name in px_landmarks
    ]

    if not head_points or not feet_points:
        return None

    highest_y = min(head_points)
    lowest_y = max(feet_points)
    total_px = float(lowest_y - highest_y)
    if total_px <= 0:
        return None
    return total_px


def determine_mask_span(
    seg_mask: np.ndarray | None,
    row_idx: int,
    thresh: float = 0.5,
) -> float | None:
    if seg_mask is None or seg_mask.size == 0:
        return None
    if row_idx < 0 or row_idx >= seg_mask.shape[0]:
        return None

    target_row = seg_mask[row_idx]
    active_px = np.where(target_row > thresh)[0]

    if active_px.size < 2:
        return None

    return float(active_px[-1] - active_px[0])


def convert_width_to_girth(span_cm: float, multiplier: float) -> float:
    return span_cm * multiplier


def compute_reliability(
    pose: ExtractedBodyPose,
    mask_utilized: bool,
    computed_metrics_cm: dict[str, float],
) -> float:
    visibilities = [
        pose.image_landmarks[n].visibility
        for n in MANDATORY_KEYPOINTS
        if n in pose.image_landmarks
    ]
    base_score = sum(visibilities) / len(visibilities)
    rel = 0.45 + (0.35 * base_score)
    if mask_utilized:
        rel += 0.15

    acceptable_bounds = {
        "shoulder_width_cm": (25.0, 65.0),
        "chest_cm": (60.0, 160.0),
        "waist_cm": (45.0, 150.0),
        "hip_cm": (60.0, 170.0),
    }
    out_of_bounds_count = sum(
        not (lower <= computed_metrics_cm[name] <= upper)
        for name, (lower, upper) in acceptable_bounds.items()
    )
    if out_of_bounds_count:
        rel -= 0.2 * out_of_bounds_count

    return round(min(rel, 0.95), 2)


def derive_body_metrics(
    img_frame: np.ndarray,
    pose_obj: ExtractedBodyPose,
    expected_height_cm: float = FALLBACK_HEIGHT_CM,
) -> dict[str, float] | None:
    if img_frame is None or img_frame.size == 0:
        return None

    if not check_keypoints_visibility(pose_obj, MANDATORY_KEYPOINTS, threshold=0.4):
        return None

    kp_pixels = {
        label: convert_to_pixel_coords(kp, pose_obj.image_width, pose_obj.image_height)
        for label, kp in pose_obj.image_landmarks.items()
    }

    person_height_px = approx_height_px(kp_pixels)
    if person_height_px is None:
        return None

    scale_ratio = expected_height_cm / person_height_px

    l_shoulder = kp_pixels["left_shoulder"]
    r_shoulder = kp_pixels["right_shoulder"]
    l_hip = kp_pixels["left_hip"]
    r_hip = kp_pixels["right_hip"]

    shoulder_span_cm = calc_dist(l_shoulder, r_shoulder) * scale_ratio

    sh_y = find_midpoint_y(l_shoulder, r_shoulder)
    hp_y = find_midpoint_y(l_hip, r_hip)
    torso_len = max(hp_y - sh_y, 1)

    chest_row = int(round(sh_y + (0.35 * torso_len)))
    waist_row = int(round(sh_y + (0.7 * torso_len)))

    ch_span_px = determine_mask_span(pose_obj.segmentation_mask, chest_row)
    ws_span_px = determine_mask_span(pose_obj.segmentation_mask, waist_row)
    hp_span_px = determine_mask_span(pose_obj.segmentation_mask, hp_y)

    mask_utilized = all(val is not None for val in (ch_span_px, ws_span_px, hp_span_px))

    if not mask_utilized:
        sh_span_px = calc_dist(l_shoulder, r_shoulder)
        hip_span_px = calc_dist(l_hip, r_hip)
        ch_span_px = ch_span_px or (sh_span_px * 0.95)
        ws_span_px = ws_span_px or ((sh_span_px + hip_span_px) / 2 * 0.82)
        hp_span_px = hp_span_px or (hip_span_px * 1.05)

    chest_girth_cm = convert_width_to_girth(ch_span_px * scale_ratio, multiplier=1.7)
    waist_girth_cm = convert_width_to_girth(ws_span_px * scale_ratio, multiplier=1.55)
    hip_girth_cm = convert_width_to_girth(hp_span_px * scale_ratio, multiplier=1.75)
    
    computed_metrics_cm = {
        "shoulder_width_cm": shoulder_span_cm,
        "chest_cm": chest_girth_cm,
        "waist_cm": waist_girth_cm,
        "hip_cm": hip_girth_cm,
    }

    return {
        "height_cm": round(expected_height_cm, 1),
        "shoulder_width_cm": round(shoulder_span_cm, 1),
        "chest_cm": round(chest_girth_cm, 1),
        "waist_cm": round(waist_girth_cm, 1),
        "hip_cm": round(hip_girth_cm, 1),
        "confidence": compute_reliability(
            pose_obj,
            mask_utilized=mask_utilized,
            computed_metrics_cm=computed_metrics_cm,
        ),
    }
