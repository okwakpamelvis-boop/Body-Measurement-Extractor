"""FastAPI service to handle extraction of body metrics."""
from __future__ import annotations

from fastapi import FastAPI, File, HTTPException, UploadFile

from app.pipeline import BodyMetricsProcessor
from app.schemas import ErrorResponse, HealthResponse, MeasurementResponse


app = FastAPI(
    title="Human Body Metrics API",
    version="1.0.0",
    description=(
        "Derive approximate body proportions using a brief video or 2-4 images.\n\n"
        "**Endpoint: POST /estimate**\n"
        "Submit one of the following:\n"
        "1. A short video clip (via the `video` parameter)\n"
        "2. Between 2 and 4 image files (via the `image_1`, `image_2` parameters, plus optional ones)\n\n"
        "Do not provide inputs for parameters you're not using."
    ),
)
metrics_processor = BodyMetricsProcessor()


async def _execute_estimation_flow(
    media_images: list[UploadFile] | None = None,
    media_video: UploadFile | None = None,
) -> MeasurementResponse:
    try:
        return await metrics_processor.execute(images_list=media_images, video_file=media_video)
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err)) from err
    except RuntimeError as err:
        raise HTTPException(status_code=500, detail=str(err)) from err


@app.get("/health", response_model=HealthResponse, tags=["Service State"])
async def ping() -> HealthResponse:
    return HealthResponse(status="active")


@app.post(
    "/estimate",
    response_model=MeasurementResponse,
    responses={400: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
    tags=["Core Extractor"],
    summary="Derive body sizes from visual media input",
)
async def calculate_proportions(
    video:   UploadFile | None = File(None, description="A video clip (e.g. mp4). Must be blank if submitting images."),
    image_1: UploadFile | None = File(None, description="The first required photo."),
    image_2: UploadFile | None = File(None, description="The second required photo."),
    image_3: UploadFile | None = File(None, description="An optional third photo."),
    image_4: UploadFile | None = File(None, description="An optional fourth photo."),
) -> MeasurementResponse:
    """
    Process either images or a video to extract details.

    **Video submission**: Supply ONLY the `video` parameter.
    **Images submission**: Supply at least `image_1` and `image_2` (and up to 4), keeping `video` blank.
    """
    is_video_provided = video is not None and (video.filename or "") != ""
    potential_images = [image_1, image_2, image_3, image_4]
    provided_images = [img for img in potential_images if img is not None and (img.filename or "") != ""]

    if not is_video_provided and not provided_images:
        raise HTTPException(
            status_code=400,
            detail="You must supply either a video or between 2 and 4 photos.",
        )

    if is_video_provided and provided_images:
        raise HTTPException(
            status_code=400,
            detail="Please provide a video OR images, but not both simultaneously.",
        )

    if is_video_provided:
        mime_type = video.content_type or ""
        if not mime_type.startswith("video/"):
            raise HTTPException(
                status_code=400,
                detail=f"Video parameter contains an invalid type '{mime_type}'. Expected a video format.",
            )
        return await _execute_estimation_flow(media_video=video)

    if len(provided_images) < 2:
        raise HTTPException(
            status_code=400,
            detail=f"At least 2 photos are required. Only {len(provided_images)} were provided.",
        )

    invalid_images = [img for img in provided_images if not (img.content_type or "").startswith("image/")]
    if invalid_images:
        raise HTTPException(
            status_code=400,
            detail="The image fields must contain valid image formats (e.g. JPEG, PNG).",
        )

    return await _execute_estimation_flow(media_images=provided_images)
