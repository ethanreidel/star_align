import base64
import mimetypes
import sys
from pathlib import Path

import cv2
import numpy as np

from nicegui import events, ui

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kabsch import align_images  # noqa: E402
from preprocess import preprocess  # noqa: E402


images: dict[str, str | None] = {"fixed": None, "moving": None}
image_arrays: dict[str, np.ndarray | None] = {"fixed": None, "moving": None}
processed_arrays: dict[str, np.ndarray | None] = {"fixed": None, "moving": None}
output_images: dict[str, str | None] = {"fixed": None, "moving": None}


def as_data_url(event: events.UploadEventArguments, content: bytes) -> str:
    """Convert an uploaded image into a browser-displayable data URL."""
    mime_type = event.file.content_type or mimetypes.guess_type(event.file.name)[0] or "application/octet-stream"
    encoded = base64.b64encode(content).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def array_to_data_url(image: np.ndarray) -> str:
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise ValueError("Could not encode the processed image")
    return f"data:image/png;base64,{base64.b64encode(encoded).decode('ascii')}"


async def store_image(kind: str, event: events.UploadEventArguments) -> None:
    content = await event.file.read()
    decoded = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if decoded is None:
        ui.notify(f"Could not read {event.file.name}.", type="negative")
        return

    images[kind] = as_data_url(event, content)
    image_arrays[kind] = decoded
    processed_arrays[kind] = None
    input_images[kind].set_source(images[kind])
    input_images[kind].set_visibility(True)
    input_names[kind].set_text(event.file.name)
    processed_image_elements[kind].set_visibility(False)
    status.set_text(f"Loaded {kind} image: {event.file.name}")


def preprocess_image(kind: str) -> np.ndarray:
    """Run preprocessing and retain the labels needed for structural registration."""
    image = image_arrays[kind]
    if image is None:
        raise ValueError(f"Upload the {kind} image first.")

    _, dilated, _, _ = preprocess(image)
    processed_arrays[kind] = dilated
    processed_image_elements[kind].set_source(array_to_data_url(dilated))
    processed_image_elements[kind].set_visibility(True)
    return dilated


def apply_preprocessing() -> None:
    available = [kind for kind in image_arrays if image_arrays[kind] is not None]
    if not available:
        ui.notify("Upload at least one image first.", type="warning")
        return

    try:
        for kind in available:
            preprocess_image(kind)
    except (TypeError, ValueError, cv2.error) as error:
        ui.notify(f"Preprocessing failed: {error}", type="negative")
        return

    status.set_text("Preprocessing applied. Registration will use the processed images.")


def apply_registration() -> None:
    if image_arrays["fixed"] is None or image_arrays["moving"] is None:
        ui.notify("Upload both a fixed image and a moving image first.", type="warning")
        return
    try:
        fixed = image_arrays["fixed"]
        moving = image_arrays["moving"]
        if fixed.shape != moving.shape:
            ui.notify("Fixed and moving images must have the same dimensions.", type="warning")
            return

        result = align_images(fixed, moving)
        parameters = result.parameters
        translation_x, translation_y, theta = parameters
        output_images["fixed"] = array_to_data_url(fixed)
        output_images["moving"] = array_to_data_url(result.registered_moving)
        for kind in ("fixed", "moving"):
            output_image_elements[kind].set_source(output_images[kind])
            output_image_elements[kind].set_visibility(True)
        status.set_text(
            f"Registration complete (x={translation_x:.2f}, y={translation_y:.2f}, "
            f"angle={np.degrees(theta):.2f} degrees)."
        )
    except (TypeError, ValueError, np.linalg.LinAlgError, cv2.error) as error:
        ui.notify(f"Registration failed: {error}", type="negative")


ui.page_title("Image Registration")
with ui.column().classes("w-full max-w-5xl mx-auto p-6 gap-4"):
    ui.label("Image registration").classes("text-2xl font-bold")
    ui.label("Upload images, preprocess them, then align the moving image with Kabsch corner-centroid registration.").classes("text-gray-600")

    with ui.row().classes("w-full items-stretch gap-4"):
        input_images: dict[str, ui.image] = {}
        input_names: dict[str, ui.label] = {}

        for kind in ("fixed", "moving"):
            with ui.card().classes("flex-1"):
                ui.label(kind.title()).classes("text-lg font-semibold")
                ui.upload(
                    label=f"Choose {kind} image",
                    on_upload=lambda event, image_kind=kind: store_image(image_kind, event),
                    auto_upload=True,
                    multiple=False,
                    on_rejected=lambda: ui.notify("Please choose an image file.", type="negative"),
                ).props("accept=image/*")
                input_names[kind] = ui.label("No image selected").classes("text-sm text-gray-500")
                input_images[kind] = ui.image().classes("w-full max-h-80 object-contain")
                input_images[kind].set_visibility(False)

    with ui.card().classes("w-full"):
        ui.label("Preprocessing").classes("text-xl font-semibold")
        ui.label("Run the thresholding and morphology pipeline from src/preprocess.py.").classes("text-gray-600")
        with ui.row().classes("w-full items-stretch gap-4"):
            processed_image_elements: dict[str, ui.image] = {}
            for kind in ("fixed", "moving"):
                with ui.card().classes("flex-1"):
                    ui.label(f"{kind.title()} preprocessed").classes("text-lg font-semibold")
                    processed_image_elements[kind] = ui.image().classes("w-full max-h-80 object-contain")
                    processed_image_elements[kind].set_visibility(False)
        ui.button("Apply preprocessing", on_click=apply_preprocessing).props("color=secondary")

    ui.button("Apply registration", on_click=apply_registration).props("color=primary")
    status = ui.label("Waiting for images.").classes("text-sm text-gray-600")

    ui.label("Output images").classes("text-xl font-semibold")
    with ui.row().classes("w-full items-stretch gap-4"):
        output_image_elements: dict[str, ui.image] = {}
        for kind in ("fixed", "moving"):
            with ui.card().classes("flex-1"):
                ui.label(f"{kind.title()} output").classes("text-lg font-semibold")
                output_image_elements[kind] = ui.image().classes("w-full max-h-80 object-contain")
                output_image_elements[kind].set_visibility(False)


if __name__ in {"__main__", "__mp_main__"}:
    ui.run(title="Image Registration")
