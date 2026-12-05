import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader

from src.model import TinyCNN
from src.train import load_dataset


@torch.inference_mode()
def evaluate_model(checkpoint_path, data_dir, split="test", batch_size=128, device=None):
    """Évalue un checkpoint TinyCNN sur le jeu de validation ou de test."""
    if split not in {"val", "test"}:
        raise ValueError("split doit être 'val' ou 'test'.")

    data_dir = Path(data_dir)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    # Le checkpoint contient les poids et l'ordre des classes appris.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    classes = checkpoint["class_names"]
    data_classes = json.loads((data_dir / "classes.json").read_text(encoding="utf-8"))

    if classes != data_classes:
        raise ValueError("Les classes du checkpoint et du jeu de données diffèrent.")

    model = TinyCNN(num_classes=len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()

    # On réutilise le même chargement que dans train.py.
    # Les images sont encore en uint8 à ce stade.
    dataset = load_dataset(data_dir / f"{split}.npz", num_classes=len(classes))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    targets = []
    predictions = []
    top3_correct = 0

    for images, labels in loader:
        images = images.to(device, dtype=torch.float32).div_(255)
        logits = model(images)

        # Pour le top 3, seuls les rangs comptent : le softmax est inutile.
        top_indices = logits.topk(k=min(3, len(classes)), dim=1).indices.cpu()
        top3_correct += top_indices.eq(labels[:, None]).any(dim=1).sum().item()

        targets.extend(labels.tolist())
        predictions.extend(logits.argmax(dim=1).cpu().tolist())

    targets = np.asarray(targets)
    predictions = np.asarray(predictions)

    report = classification_report(
        targets,
        predictions,
        labels=list(range(len(classes))),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )

    return {
        "n_images": len(dataset),
        "top1": float((predictions == targets).mean()),
        "top3": top3_correct / len(dataset),
        "macro_f1": report["macro avg"]["f1-score"],
        "report": report,
    }