"""Orchestrates the media processing and extraction of attributes."""
from __future__ import annotations

from dataclasses import dataclass
from statistics import median
from tempfile import NamedTemporaryFile
from typing import Iterable

import cv2
import numpy as np
from fastapi import UploadFile

from app.measurements import derive_body_metrics
from app.pose import extract_body_keypoints
from app.schemas import MeasurementResponse


@dataclass(slots=True)
class ProcessedFrameData:
    height_cm: float
    shoulder_width_cm: float
    chest_cm: float
    waist_cm: float
    hip_cm: float
    confidence: float


class BodyMetricsProcessor:
    def __init__(self, sample_limit: int = 5) -> None:
        self.sample_limit = sample_limit

    async def execute(
        self,
        images_list: list[UploadFile] | None = None,
        video_file: UploadFile | None = None,
    ) -> MeasurementResponse:
        extracted_frames = await self._extract_media_frames(img_files=images_list, vid_file=video_file)

        if not extracted_frames:
            raise ValueError("No valid image frames could be extracted from the request.")

        frame_metrics: list[ProcessedFrameData] = []

        for f in extracted_frames:
            pose_obj = extract_body_keypoints(f)
            if pose_obj is None:
                continue

            derived = derive_body_metrics(f, pose_obj)
            if derived is None:
                continue

            frame_metrics.append(
                ProcessedFrameData(
                    height_cm=derived["height_cm"],
                    shoulder_width_cm=derived["shoulder_width_cm"],
                    chest_cm=derived["chest_cm"],
                    waist_cm=derived["waist_cm"],
                    hip_cm=derived["hip_cm"],
                    confidence=derived["confidence"],
                )
            )

        if not frame_metrics:
            raise ValueError("Failed to estimate body metrics from the given media set.")

        return self._compile_results(frame_metrics)

    async def _extract_media_frames(
        self,
        img_files: list[UploadFile] | None,
        vid_file: UploadFile | None,
    ) -> list[np.ndarray]:
        if img_files:
            return [await self._decode_image(img_file) for img_file in img_files]

        if vid_file:
            return await self._sample_video_frames(vid_file)

        raise ValueError("Must provide either a collection of images or a single video.")

    async def _decode_image(self, img_file: UploadFile) -> np.ndarray:
        file_bytes = await img_file.read()
        byte_arr = np.frombuffer(file_bytes, dtype=np.uint8)
        decoded_frame = cv2.imdecode(byte_arr, cv2.IMREAD_COLOR)

        if decoded_frame is None:
            raise ValueError(f"Unable to read or decode image file: {img_file.filename}")

        return decoded_frame

    async def _sample_video_frames(self, vid_file: UploadFile) -> list[np.ndarray]:
        file_bytes = await vid_file.read()
        ext = ""
        if vid_file.filename and "." in vid_file.filename:
            ext = "." + vid_file.filename.rsplit(".", maxsplit=1)[-1]

        with NamedTemporaryFile(delete=True, suffix=ext) as tmp:
            tmp.write(file_bytes)
            tmp.flush()

            cap = cv2.VideoCapture(tmp.name)
            collected_frames: list[np.ndarray] = []

            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
            if frame_count == 0:
                cap.release()
                return collected_frames

            indices = np.linspace(
                0,
                max(frame_count - 1, 0),
                num=min(self.sample_limit, frame_count),
                dtype=int,
            )

            for point in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(point))
                success, frm = cap.read()
                if success and frm is not None:
                    collected_frames.append(frm)

            cap.release()
            return collected_frames

    def _compile_results(self, iter_results: Iterable[ProcessedFrameData]) -> MeasurementResponse:
        results_list = list(iter_results)

        return MeasurementResponse(
            height_cm=round(median(item.height_cm for item in results_list), 1),
            shoulder_width_cm=round(median(item.shoulder_width_cm for item in results_list), 1),
            chest_cm=round(median(item.chest_cm for item in results_list), 1),
            waist_cm=round(median(item.waist_cm for item in results_list), 1),
            hip_cm=round(median(item.hip_cm for item in results_list), 1),
            confidence=round(median(item.confidence for item in results_list), 2),
            assumptions=[
                "Assumes exactly one person is fully visible",
                "Entire body fits inside the frame bounds",
                "Lens distortion may cause slight inaccuracies",
            ],
        )
