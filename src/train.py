"""Train TinyCNN from a notebook or with python -m src.train."""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.model import TinyCNN


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "processed"
DEFAULT_RUNS = ROOT / "outputs" / "runs"


def load_dataset(path, num_classes):
    """Keep pixels in uint8 until each batch is sent to the device."""
    with np.load(path, allow_pickle=False) as data:
        images, labels = data["images"], data["labels"]
    if images.dtype != np.uint8 or images.shape != (len(labels), 28, 28):
        raise ValueError(f"{path}: expected uint8 images of shape (N, 28, 28)")
    if (labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer)
            or not len(labels) or labels.min() < 0 or labels.max() >= num_classes):
        raise ValueError(f"{path}: invalid labels")
    return TensorDataset(torch.from_numpy(images).unsqueeze(1),
                         torch.from_numpy(labels.astype(np.int64, copy=False)))


def run_epoch(model, loader, criterion, device, optimizer=None):
    """One training epoch if an optimizer is supplied, otherwise validation."""
    training = optimizer is not None
    model.train(training)
    total_loss = correct = top3 = count = 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device, dtype=torch.float32).div_(255)
            labels = labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

            count += len(labels)
            total_loss += loss.item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
            choices = logits.topk(min(3, logits.shape[1]), dim=1).indices
            top3 += choices.eq(labels[:, None]).any(dim=1).sum().item()
    return total_loss / count, correct / count, top3 / count


def save_checkpoint(path, checkpoint):
    """Keep the previous checkpoint readable if writing is interrupted."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        torch.save(checkpoint, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def train_model(data_dir=DEFAULT_DATA, output_dir=DEFAULT_RUNS, *,
                epochs=20, batch_size=32, learning_rate=0.001, seed=42,
                device=None, resume_from=None):
    """Return the run directory. On resume, epochs is the total target."""
    if epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("epochs, batch_size and learning_rate must be positive")
    data_dir = Path(data_dir)
    classes = json.loads((data_dir / "classes.json").read_text(encoding="utf-8"))
    if not isinstance(classes, list) or not classes or len(set(classes)) != len(classes):
        raise ValueError("Expected distinct class names in classes.json")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    train_data = load_dataset(data_dir / "train.npz", len(classes))
    val_data = load_dataset(data_dir / "val.npz", len(classes))
    generator = torch.Generator()
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_data, batch_size=batch_size)

    model = TinyCNN(num_classes=len(classes)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    config = dict(architecture="TinyCNN", class_names=classes, seed=seed,
                  batch_size=batch_size, learning_rate=learning_rate,
                  optimizer="Adam", loss_function="CrossEntropyLoss",
                  train_size=len(train_data), val_size=len(val_data))
    keys = ("epoch", "train_loss", "train_accuracy", "train_top3",
            "val_loss", "val_accuracy", "val_top3")
    history = {key: [] for key in keys}
    start, best_epoch, best_accuracy = 1, 0, -1.0

    if resume_from is None:
        run_dir = Path(output_dir) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        run_dir.mkdir(parents=True)
    else:
        resume_from = Path(resume_from)
        state = torch.load(resume_from, map_location="cpu", weights_only=True)
        if "optimizer_state_dict" not in state:
            raise ValueError("Resume from last.pt")
        if any(state["config"].get(k) != v for k, v in config.items()):
            raise ValueError("Dataset or training settings differ from the checkpoint")
        run_dir = resume_from.parent
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        history = state["history"]
        start = state["epoch"] + 1
        best_epoch, best_accuracy = state["best_epoch"], state["best_val_accuracy"]
        if epochs < state["epoch"]:
            raise ValueError("epochs must be at least the number already completed")

    config["epochs"] = epochs
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"{len(classes)} classes | {device} | {run_dir}")
    for epoch in range(start, epochs + 1):
        # The same epoch gets the same shuffle after a notebook restart.
        generator.manual_seed(seed + epoch)
        train = run_epoch(model, train_loader, criterion, device, optimizer)
        val = run_epoch(model, val_loader, criterion, device)
        for key, value in zip(keys, (epoch, *train, *val)):
            history[key].append(value)
        improved = val[1] > best_accuracy
        if improved:
            best_epoch, best_accuracy = epoch, val[1]
        state = dict(model_state_dict=model.state_dict(), epoch=epoch, config=config,
                     class_names=classes, history=history, best_epoch=best_epoch,
                     best_val_accuracy=best_accuracy)
        if improved:
            save_checkpoint(run_dir / "best.pt", state)
        save_checkpoint(run_dir / "last.pt", dict(state, optimizer_state_dict=optimizer.state_dict()))
        print(f"{epoch}/{epochs} | val loss {val[0]:.4f} | top-1 {val[1]:.1%} | top-3 {val[2]:.1%}")

    with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(keys)
        writer.writerows(zip(*(history[key] for key in keys)))

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5))
    for split in ("train", "val"):
        ax.plot(history["epoch"], history[f"{split}_loss"], label=split)
    ax.set(xlabel="Epoch", ylabel="Loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(run_dir / "training_curves.png")
    plt.close(fig)
    return run_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default=None)
    parser.add_argument("--resume-from", type=Path)
    args = parser.parse_args()
    run = train_model(**vars(args))
    # Preserve the original five-class CLI workflow for the desktop application.
    if args.data_dir.resolve() == DEFAULT_DATA and args.resume_from is None:
        best = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
        if best["class_names"] == ["airplane", "apple", "cat", "star", "tree"]:
            save_checkpoint(ROOT / "models" / "drawguess_cnn.pth", best)
