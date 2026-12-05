"""ResNet pour les bitmaps Quick, Draw! et lecture des checkpoints DrawGuess."""
from torch import nn

from src.model import TinyCNN


def build_resnet(architecture, num_classes, pretrained=False):
    from torchvision.models import (
        ResNet18_Weights, ResNet34_Weights, resnet18, resnet34,
    )

    variants = {
        "resnet18": (resnet18, ResNet18_Weights.DEFAULT),
        "resnet34": (resnet34, ResNet34_Weights.DEFAULT),
    }
    constructor, weights = variants[architecture]
    model = constructor(weights=weights if pretrained else None)
    # Additionner les filtres RVB équivaut à répéter le canal gris trois fois
    # pour cette convolution. Les pixels restent dans [0, 1] comme pour TinyCNN.
    conv = nn.Conv2d(1, 64, kernel_size=7, stride=1, padding=3, bias=False)
    if pretrained:
        conv.weight.data.copy_(model.conv1.weight.detach().sum(dim=1, keepdim=True))
    model.conv1 = conv
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def model_from_checkpoint(checkpoint):
    architecture = checkpoint.get("config", {}).get("architecture", "TinyCNN")
    n_classes = len(checkpoint["class_names"])
    if architecture == "TinyCNN":
        model = TinyCNN(num_classes=n_classes)
    elif architecture in ("resnet18", "resnet34"):
        model = build_resnet(architecture, n_classes)
    else:
        raise ValueError(f"Architecture inconnue : {architecture}")
    model.load_state_dict(checkpoint["model_state_dict"])
    return model
