"""Run the browser demo locally: python -m src.web_app."""
import argparse
import io
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import torch
from PIL import Image, UnidentifiedImageError

from src.inference import Predictor, MODEL_PATH, RESNET_PATH


MAX_BODY_BYTES = 256 * 1024
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
WEB_DIR = Path(__file__).with_name("web")


def make_handler(predictor, top_k=3):
    class DrawHandler(BaseHTTPRequestHandler):
        def reply(self, status, content_type, body):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def json_reply(self, status, value):
            self.reply(status, "application/json; charset=utf-8",
                       json.dumps(value, ensure_ascii=False).encode("utf-8"))

        def do_GET(self):
            if self.path == "/model":
                self.json_reply(200, {"architecture": predictor.architecture,
                                      "categories": len(predictor.class_names),
                                      "top_k": min(top_k, len(predictor.class_names))})
                return
            if self.path not in ASSETS:
                self.send_error(404)
                return
            name, content_type = ASSETS[self.path]
            self.reply(200, content_type, (WEB_DIR / name).read_bytes())

        def do_POST(self):
            if self.path != "/predict":
                self.send_error(404)
                return
            if self.headers.get_content_type() != "image/png":
                self.json_reply(415, {"error": "Le format attendu est PNG."})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            if length <= 0 or length > MAX_BODY_BYTES:
                self.json_reply(400, {"error": "Taille du dessin invalide."})
                return
            try:
                with Image.open(io.BytesIO(self.rfile.read(length)), formats=["PNG"]) as image:
                    if image.size != (320, 320):
                        self.json_reply(400, {"error": "Le dessin doit faire 320 × 320 pixels."})
                        return
                    predictions = predictor.predict(image, top_k=top_k)
            except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
                self.json_reply(400, {"error": "Ce dessin PNG est illisible."})
                return
            if not predictions:
                self.json_reply(422, {"error": "Dessine d’abord quelque chose."})
                return
            self.json_reply(200, {"predictions": [
                {"label": label, "score": score} for label, score in predictions
            ]})

    return DrawHandler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", choices=("resnet18", "tinycnn"), default="resnet18")
    args = parser.parse_args()
    torch.set_num_threads(1)
    predictor = Predictor(RESNET_PATH if args.model == "resnet18" else MODEL_PATH)
    handler = make_handler(predictor, top_k=5 if args.model == "resnet18" else 3)
    with HTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"DrawGuess : http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
