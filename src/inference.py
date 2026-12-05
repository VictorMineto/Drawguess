"""Shared preprocessing and CPU inference for the DrawGuess demos."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.model import TinyCNN


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "drawguess_cnn.pth"


def prepare_drawing(image: Image.Image) -> Image.Image | None:
    """Center a white-on-black sketch in a 28×28 image, preserving aspect ratio."""
    image = image.convert("L")
    bounds = image.getbbox()
    if bounds is None:
        return None

    cropped = image.crop(bounds)
    width, height = cropped.size
    scale = 20 / max(width, height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = cropped.resize(size, Image.Resampling.LANCZOS)
    prepared = Image.new("L", (28, 28), 0)
    prepared.paste(resized, ((28 - size[0]) // 2, (28 - size[1]) // 2))
    return prepared


class Predictor:
    def __init__(self, path: Path = MODEL_PATH):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.class_names = checkpoint["class_names"]
        self.model = TinyCNN(num_classes=len(self.class_names))
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    @torch.inference_mode()
    def predict(self, image: Image.Image, top_k: int = 3) -> list[tuple[str, float]]:
        prepared = prepare_drawing(image)
        if prepared is None:
            return []
        pixels = np.array(prepared, dtype=np.float32)
        tensor = torch.from_numpy(pixels)[None, None] / 255.0
        scores = torch.softmax(self.model(tensor), dim=1)[0]
        top = scores.topk(min(top_k, len(self.class_names)))
        return [(self.class_names[i], score) for i, score in
                zip(top.indices.tolist(), top.values.tolist())]
