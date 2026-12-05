"""Fine-tuning des réseaux résiduels depuis le notebook DrawGuess."""
import json
import math
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.resnet import build_resnet
from src.train import load_dataset, run_epoch, save_checkpoint


def augment_batch(images):
    """Affine légère, différente pour chaque dessin, sur le périphérique du batch."""
    n = images.shape[0]
    # Les matrices de affine_grid transforment les coordonnées de sortie en
    # coordonnées d'entrée. Le padding à zéro conserve le fond noir.
    r = torch.rand((n, 6), device=images.device, dtype=images.dtype)
    angle = (2 * r[:, 0] - 1) * (15 * math.pi / 180)
    shear = torch.tan((2 * r[:, 1] - 1) * (5 * math.pi / 180))
    scale = 0.85 + 0.30 * r[:, 2]
    tx = (2 * r[:, 3] - 1) * 0.20
    ty = (2 * r[:, 4] - 1) * 0.20
    c, s = angle.cos(), angle.sin()
    theta = torch.stack((c / scale, (-s + c * shear) / scale, tx,
                         s / scale, (c + s * shear) / scale, ty), dim=1)
    theta = theta.reshape(n, 2, 3)
    grid = F.affine_grid(theta, images.shape, align_corners=False)
    transformed = F.grid_sample(images, grid, mode="bilinear",
                                padding_mode="zeros", align_corners=False)
    # Une partie des images conserve son rendu d'origine.
    return torch.where((r[:, 5] < 0.8).view(n, 1, 1, 1), transformed, images)


def train_epoch(model, loader, criterion, device, optimizer, augmentation):
    model.train()
    total_loss = correct = top3 = count = 0
    for images, labels in loader:
        images = images.to(device, dtype=torch.float32).div_(255)
        labels = labels.to(device)
        if augmentation:
            images = augment_batch(images)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            count += len(labels)
            total_loss += loss.item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
            choices = logits.topk(min(3, logits.shape[1]), dim=1).indices
            top3 += choices.eq(labels[:, None]).any(dim=1).sum().item()
    return total_loss / count, correct / count, top3 / count


def train_resnet(data_dir, output_dir, architecture="resnet18", epochs=30,
                 batch_size=128, seed=42, pretrained=True, resume_from=None,
                 device=None, backbone_lr=3e-4, head_lr=1e-3,
                 augmentation=False, weight_decay=1e-4, label_smoothing=0.0,
                 dropout=0.0, patience=None):
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs et batch_size doivent être positifs.")
    if patience is not None and patience < 1:
        raise ValueError("patience doit être positive ou None.")
    if weight_decay < 0 or not 0 <= label_smoothing < 1 or not 0 <= dropout < 1:
        raise ValueError("Paramètres de régularisation invalides.")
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
                  val_size=len(val), augmentation=augmentation, weight_decay=weight_decay,
                  label_smoothing=label_smoothing, dropout=dropout, patience=patience)
    state = None
    if resume_from is not None:
        resume_from = Path(resume_from)
        state = torch.load(resume_from, map_location="cpu", weights_only=True)
        old_config = dict(augmentation=False, weight_decay=1e-4, label_smoothing=0.0,
                          dropout=0.0, patience=None)
        old_config.update(state["config"])
        if ("optimizer_state_dict" not in state or old_config != config
                or state["class_names"] != classes):
            raise ValueError("Reprendre avec last.pt et les réglages du run initial.")
        run = resume_from.parent
    else:
        run = Path(output_dir) / datetime.now().strftime(f"{architecture}_%Y%m%d_%H%M%S_%f")
        run.mkdir(parents=True)
    model = build_resnet(architecture, len(classes), pretrained and state is None,
                         dropout=dropout).to(device)
    backbone = [p for name, p in model.named_parameters() if not name.startswith("fc.")]
    optimizer = torch.optim.AdamW([
        {"params": backbone, "lr": backbone_lr},
        {"params": model.fc.parameters(), "lr": head_lr},
    ], weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    train_criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    # La validation conserve la cross-entropy classique, comparable aux anciens runs.
    val_criterion = nn.CrossEntropyLoss()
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
        if patience is not None and epoch - 1 - best_epoch >= patience:
            print(f"Early stopping | meilleur top-1 : {best:.2%} (époque {best_epoch})",
                  flush=True)
            break
        generator.manual_seed(seed + epoch)
        torch.manual_seed(seed + epoch)
        tr = train_epoch(model, train_loader, train_criterion, device, optimizer, augmentation)
        va = run_epoch(model, val_loader, val_criterion, device)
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
        print(f"{epoch}/{epochs} | train loss {tr[0]:.3f} | train top-1 {tr[1]:.1%} | "
              f"val loss {va[0]:.3f} | top-1 {va[1]:.1%} | top-3 {va[2]:.1%}",
              flush=True)
        if patience is not None and epoch - best_epoch >= patience:
            print(f"Early stopping | meilleur top-1 : {best:.2%} (époque {best_epoch})",
                  flush=True)
            break
    return run
