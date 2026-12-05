"""Export the trained TinyCNN parameters to the browser's float32 format."""
from pathlib import Path

import torch

from src.model import TinyCNN


def export():
    root = Path(__file__).resolve().parents[1]
    checkpoint = torch.load(root / "models/drawguess_cnn.pth", map_location="cpu", weights_only=True)
    if checkpoint["class_names"] != ["airplane", "apple", "cat", "star", "tree"]:
        raise ValueError("Update the browser's label order before exporting this checkpoint.")
    model = TinyCNN()
    model.load_state_dict(checkpoint["model_state_dict"])
    data = b"".join(p.detach().numpy().astype("<f4").tobytes() for p in model.parameters())
    (root / "demo/weights.bin").write_bytes(data)


if __name__ == "__main__":
    export()
