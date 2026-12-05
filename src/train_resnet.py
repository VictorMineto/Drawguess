"""Fine-tuning des réseaux résiduels depuis le notebook DrawGuess."""
import json
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.resnet import build_resnet
from src.train import load_dataset, run_epoch, save_checkpoint


def train_resnet(data_dir, output_dir, architecture="resnet18", epochs=30,
                 batch_size=128, seed=42, pretrained=True, resume_from=None,
                 device=None, backbone_lr=3e-4, head_lr=1e-3):
    data_dir = Path(data_dir).resolve()
    classes = json.loads((data_dir / "classes.json").read_text(encoding="utf-8"))
    if len(classes) != 345 or len(set(classes)) != 345:
        raise ValueError("345 catégories distinctes sont attendues.")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    generator = torch.Generator()
    train = load_dataset(data_dir / "train.npz", len(classes))
    val = load_dataset(data_dir / "val.npz", len(classes))
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val, batch_size=batch_size)
    config = dict(architecture=architecture, pretrained=pretrained, seed=seed,
                  batch_size=batch_size, epochs=epochs, backbone_lr=backbone_lr,
                  head_lr=head_lr, data_dir=data_dir.name, train_size=len(train),
                  val_size=len(val))
    if epochs < 1:
        raise ValueError("epochs doit être positif.")
    state = None
    if resume_from is not None:
        resume_from = Path(resume_from)
        state = torch.load(resume_from, map_location="cpu", weights_only=True)
        if ("optimizer_state_dict" not in state or state["config"] != config
                or state["class_names"] != classes):
            raise ValueError("Reprendre avec last.pt et les réglages du run initial.")
        run = resume_from.parent
    else:
        run = Path(output_dir) / datetime.now().strftime(f"{architecture}_%Y%m%d_%H%M%S_%f")
        run.mkdir(parents=True)
    model = build_resnet(architecture, len(classes), pretrained and state is None).to(device)
    backbone = [p for name, p in model.named_parameters() if not name.startswith("fc.")]
    optimizer = torch.optim.AdamW([
        {"params": backbone, "lr": backbone_lr},
        {"params": model.fc.parameters(), "lr": head_lr},
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()
    history, best, best_epoch, start = [], -1.0, 0, 1
    if state is not None:
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        history, best = state["history"], state["best_val_accuracy"]
        best_epoch, start = state["best_epoch"], state["epoch"] + 1
        del state
    print(f"{device} | dossier : {run}", flush=True)
    for epoch in range(start, epochs + 1):
        generator.manual_seed(seed + epoch)
        tr = run_epoch(model, train_loader, criterion, device, optimizer)
        va = run_epoch(model, val_loader, criterion, device)
        history.append(dict(epoch=epoch, train_loss=tr[0], train_top1=tr[1],
                            val_loss=va[0], val_top1=va[1], val_top3=va[2]))
        scheduler.step()
        improved = va[1] > best
        if improved:
            best, best_epoch = va[1], epoch
        checkpoint = dict(config=config, class_names=classes, epoch=epoch,
                          model_state_dict=model.state_dict(), history=history,
                          best_val_accuracy=best, best_epoch=best_epoch)
        if improved:
            save_checkpoint(run / "best.pt", checkpoint)
        save_checkpoint(run / "last.pt", dict(checkpoint,
                        optimizer_state_dict=optimizer.state_dict(),
                        scheduler_state_dict=scheduler.state_dict()))
        print(f"{epoch}/{epochs} | val loss {va[0]:.3f} | top-1 {va[1]:.1%} | top-3 {va[2]:.1%}",
              flush=True)
    return run
