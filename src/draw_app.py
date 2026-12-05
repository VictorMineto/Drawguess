import argparse
import tkinter as tk
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageTk

from src.model import TinyCNN


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "models" / "drawguess_cnn.pth"
PREVIEW_PATH = ROOT / "outputs" / "gui_preprocessed.png"

CANVAS_SIZE = 300
STROKE_WIDTH = 10


def load_model(checkpoint_path: Path):
    """Charge sur CPU un TinyCNN entraîné, même si l'entraînement a utilisé un GPU."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint introuvable : {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    # L'ordre de cette liste est celui des sorties du réseau.
    class_names = checkpoint["class_names"]
    model = TinyCNN(num_classes=len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, class_names


def prepare_drawing(image: Image.Image) -> Image.Image | None:
    """Recadre le trait, conserve ses proportions et le centre sur 28 × 28 pixels."""
    bounds = image.getbbox()
    if bounds is None:
        return None

    cropped = image.crop(bounds)
    width, height = cropped.size

    # Comme dans la version initiale, le côté le plus long occupe 20 pixels.
    scale = 20 / max(width, height)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))

    resized = cropped.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS,
    )

    prepared = Image.new("L", (28, 28), color=0)
    left = (28 - new_width) // 2
    top = (28 - new_height) // 2
    prepared.paste(resized, (left, top))

    return prepared


@torch.inference_mode()
def predict(model, class_names, prepared: Image.Image):
    """Renvoie les trois meilleures propositions, triées par score décroissant."""
    pixels = np.array(prepared, dtype=np.float32) / 255.0

    # (28, 28) -> (1 image, 1 canal, 28 pixels, 28 pixels)
    inputs = torch.from_numpy(pixels).unsqueeze(0).unsqueeze(0)
    probabilities = model(inputs).softmax(dim=1)[0]

    scores, indices = probabilities.topk(min(3, len(class_names)))
    return [
        (class_names[index], score)
        for index, score in zip(indices.tolist(), scores.tolist())
    ]


def launch_app(model, class_names):
    window = tk.Tk()
    window.title(f"DrawGuess · {len(class_names)} catégories")

    # Une seule image sert à la fois à l'affichage et à la prédiction.
    drawing = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
    pen = ImageDraw.Draw(drawing)
    display_image = ImageTk.PhotoImage(drawing)

    canvas = tk.Canvas(
        window,
        width=CANVAS_SIZE,
        height=CANVAS_SIZE,
        bg="black",
        highlightthickness=0,
        cursor="crosshair",
    )
    canvas.pack(padx=12, pady=12)
    canvas.create_image(0, 0, anchor="nw", image=display_image)

    instruction = "Dessine un objet, puis clique sur Deviner."
    result = tk.StringVar(value=instruction)
    last_point = None

    def draw_point(x, y):
        radius = STROKE_WIDTH // 2
        pen.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            fill=255,
        )

    def start_draw(event):
        nonlocal last_point
        last_point = (event.x, event.y)
        draw_point(event.x, event.y)
        display_image.paste(drawing)
        result.set(instruction)

    def continue_draw(event):
        nonlocal last_point
        if last_point is None:
            return

        next_point = (event.x, event.y)
        pen.line([last_point, next_point], fill=255, width=STROKE_WIDTH)
        draw_point(*next_point)
        last_point = next_point
        display_image.paste(drawing)

    def end_draw(_event):
        nonlocal last_point
        last_point = None

    def clear():
        nonlocal last_point
        drawing.paste(0, (0, 0, CANVAS_SIZE, CANVAS_SIZE))
        display_image.paste(drawing)
        last_point = None
        result.set(instruction)

    def guess():
        prepared = prepare_drawing(drawing)
        if prepared is None:
            result.set("Dessine d’abord quelque chose.")
            return

        # Cette image permet d'inspecter exactement ce que reçoit le CNN.
        PREVIEW_PATH.parent.mkdir(parents=True, exist_ok=True)
        prepared.save(PREVIEW_PATH)

        predictions = predict(model, class_names, prepared)
        lines = [
            f"{rank}. {name} : {score:.1%}"
            for rank, (name, score) in enumerate(predictions, start=1)
        ]
        result.set("\n".join(lines))

    canvas.bind("<Button-1>", start_draw)
    canvas.bind("<B1-Motion>", continue_draw)
    canvas.bind("<ButtonRelease-1>", end_draw)

    buttons = tk.Frame(window)
    buttons.pack()
    tk.Button(buttons, text="Deviner", command=guess).pack(side="left", padx=5)
    tk.Button(buttons, text="Effacer", command=clear).pack(side="left", padx=5)
    tk.Label(window, textvariable=result, height=3).pack(padx=12, pady=10)

    window.mainloop()


def main():
    parser = argparse.ArgumentParser(description="Reconnaître un dessin avec DrawGuess.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Chemin du checkpoint TinyCNN à utiliser.",
    )
    args = parser.parse_args()

    torch.set_num_threads(1)
    model, class_names = load_model(args.checkpoint)
    print(f"Modèle chargé : {args.checkpoint} ({len(class_names)} catégories)")
    launch_app(model, class_names)


if __name__ == "__main__":
    main()