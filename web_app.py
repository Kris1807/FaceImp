import base64
import io
import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel
from torchvision import models as tv_models

from image_preprocessing import apply_crop_mode, build_inference_transform, detect_face_crop
from models import SimpleCNN


CLASS_NAMES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
EMOTION_COPY = {
    "angry": "Tighter brows and compressed lips are pushing the model toward a high-tension read.",
    "disgust": "The model is picking up facial cues that usually align with aversion or discomfort.",
    "fear": "Wide-eye tension and guarded expression signals are making fear the strongest match.",
    "happy": "The strongest cues suggest ease, warmth, or a smile-driven expression.",
    "neutral": "The face reads as comparatively balanced, with fewer strong emotion-specific cues.",
    "sad": "Lower facial energy and downward tension are pulling the result toward sadness.",
    "surprise": "Open-eye and open-mouth signals are making surprise the clearest match.",
}
DEFAULT_MODEL_NAME = os.getenv("MODEL_NAME", "resnet18")
DEFAULT_WEIGHTS_PATH = Path(os.getenv("MODEL_WEIGHTS", "best_resnet18.pt"))
DEFAULT_CROP_MODE = os.getenv("CROP_MODE", "face")
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="FaceImp Emotion Studio")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class PredictRequest(BaseModel):
    image: str
    crop_mode: str = DEFAULT_CROP_MODE
    top_k: int = 3
    browser_crop_strategy: Optional[str] = None


# Use the best available accelerator automatically, while still supporting plain CPU machines.
def resolve_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# Decode a browser data URL so webcam captures and uploaded images share the same server-side path.
def decode_data_url(data_url: str) -> Image.Image:
    if "," not in data_url:
        raise ValueError("Expected a data URL like data:image/jpeg;base64,...")

    _, encoded = data_url.split(",", 1)
    image_bytes = base64.b64decode(encoded)
    return Image.open(io.BytesIO(image_bytes)).convert("RGB")


# Convert a PIL image into a browser-safe data URL so the UI can display exactly what the model saw.
def encode_pil_to_data_url(image: Image.Image, image_format: str = "PNG") -> str:
    buffer = io.BytesIO()
    image.save(buffer, format=image_format)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/{image_format.lower()};base64,{encoded}"


# Keep the same face-first preprocessing logic used by the custom-image scripts.
def prepare_image(image: Image.Image, crop_mode: str):
    face_detected = False
    processed = image

    if crop_mode == "face":
        detected = detect_face_crop(image)
        if detected is not None:
            processed = detected
            face_detected = True
        else:
            processed = apply_crop_mode(image, "tight")
    else:
        processed = apply_crop_mode(image, crop_mode)

    return processed, face_detected


# Undo normalization so the browser can show a human-readable preview of the model input.
def denormalize_tensor(tensor: torch.Tensor) -> np.ndarray:
    image = tensor.detach().cpu().clone()
    if image.shape[0] == 1:
        image = image * 0.5 + 0.5
        image = image.clamp(0, 1).squeeze(0).numpy()
        return np.stack([image, image, image], axis=-1)

    mean = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    std = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    image = image * std + mean
    return image.clamp(0, 1).permute(1, 2, 0).numpy()


# Use a small NumPy-based colormap so the deployment does not need a heavier plotting stack.
def apply_turbo_colormap(cam_map: np.ndarray) -> np.ndarray:
    cam = np.clip(cam_map, 0.0, 1.0)
    red = np.clip(1.5 - np.abs(4.0 * cam - 3.0), 0.0, 1.0)
    green = np.clip(1.5 - np.abs(4.0 * cam - 2.0), 0.0, 1.0)
    blue = np.clip(1.5 - np.abs(4.0 * cam - 1.0), 0.0, 1.0)
    return np.stack([red, green, blue], axis=-1)


# Blend the normalized Grad-CAM map onto the model input image so the result is easy to interpret in the UI.
def build_overlay_image(display_image: np.ndarray, cam_map: np.ndarray) -> Image.Image:
    heat = apply_turbo_colormap(cam_map)
    overlay = np.clip(0.58 * display_image + 0.42 * heat, 0, 1)
    return Image.fromarray((overlay * 255).astype("uint8"))


class WebEmotionRuntime:
    """Load the trained model once and reuse it for browser predictions and Grad-CAM."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME, weights_path: Path = DEFAULT_WEIGHTS_PATH):
        self.model_name = model_name
        self.weights_path = Path(weights_path)
        self.device = resolve_device()
        self.activations = None
        self.gradients = None
        self.model, self.transform, self.target_layer = self._load_model_and_transform()
        self._register_hooks()

    def _load_model_and_transform(self):
        if not self.weights_path.is_file():
            raise FileNotFoundError(
                f"Could not find checkpoint: {self.weights_path}. Place the trained .pt file next to "
                "web_app.py or set the MODEL_WEIGHTS environment variable."
            )

        if self.model_name == "cnn":
            model = SimpleCNN()
            target_layer = model.features[-2]
        else:
            model = tv_models.resnet18(weights=None)
            model.fc = torch.nn.Linear(model.fc.in_features, len(CLASS_NAMES))
            target_layer = model.layer4[-1].conv2

        model.load_state_dict(torch.load(self.weights_path, map_location=self.device))
        model = model.to(self.device)
        model.eval()
        transform = build_inference_transform(self.model_name)
        return model, transform, target_layer

    # Hooks capture the feature maps and gradients required to compute Grad-CAM for the predicted class.
    def _register_hooks(self):
        def forward_hook(_, __, output):
            self.activations = output

        def backward_hook(_, __, grad_output):
            self.gradients = grad_output[0]

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def predict_with_gradcam(
        self,
        image: Image.Image,
        crop_mode: str = DEFAULT_CROP_MODE,
        top_k: int = 3,
        browser_crop_strategy: Optional[str] = None,
    ):
        processed_image, face_detected = prepare_image(image, crop_mode)
        tensor = self.transform(processed_image).unsqueeze(0).to(self.device)

        logits = self.model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        confidence, class_index = probabilities.max(dim=0)
        top_count = min(max(top_k, 1), len(CLASS_NAMES))
        top_values, top_indices = probabilities.topk(top_count)

        score = logits[0, class_index]
        self.model.zero_grad(set_to_none=True)
        score.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=tensor.shape[-2:], mode="bilinear", align_corners=False)

        cam_map = cam[0, 0]
        cam_map = cam_map - cam_map.min()
        cam_map = cam_map / (cam_map.max() + 1e-8)
        cam_map = cam_map.detach().cpu().numpy()

        display_image = denormalize_tensor(tensor[0])
        model_input_image = Image.fromarray((display_image * 255).astype("uint8"))
        overlay_image = build_overlay_image(display_image, cam_map)

        return {
            "predicted_emotion": CLASS_NAMES[int(class_index.item())],
            "confidence": float(confidence.item()),
            "emotion_copy": EMOTION_COPY[CLASS_NAMES[int(class_index.item())]],
            "top_predictions": [
                {
                    "emotion": CLASS_NAMES[int(index.item())],
                    "confidence": float(value.item()),
                }
                for value, index in zip(top_values, top_indices)
            ],
            "crop_mode": crop_mode,
            "face_detected": face_detected,
            "browser_crop_strategy": browser_crop_strategy,
            "model": self.model_name,
            "device": self.device,
            "model_input_image": encode_pil_to_data_url(model_input_image),
            "grad_cam_overlay": encode_pil_to_data_url(overlay_image),
        }


# Load the checkpoint once per process so browser predictions stay responsive.
@lru_cache(maxsize=1)
def load_runtime(model_name: str = DEFAULT_MODEL_NAME, weights_path: str = str(DEFAULT_WEIGHTS_PATH)):
    return WebEmotionRuntime(model_name=model_name, weights_path=Path(weights_path))


@app.get("/", response_class=FileResponse)
def index():
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(payload: PredictRequest):
    try:
        image = decode_data_url(payload.image)
        runtime = load_runtime(DEFAULT_MODEL_NAME, str(DEFAULT_WEIGHTS_PATH))
        return runtime.predict_with_gradcam(
            image,
            crop_mode=payload.crop_mode,
            top_k=payload.top_k,
            browser_crop_strategy=payload.browser_crop_strategy,
        )
    except FileNotFoundError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:  # pragma: no cover - keep browser responses readable during demo debugging.
        raise HTTPException(status_code=500, detail=f"Unexpected prediction error: {error}") from error
