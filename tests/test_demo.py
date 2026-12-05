import http.client
import io
import json
import threading
import unittest
from http.server import HTTPServer

import torch
from PIL import Image, ImageDraw

from src.inference import Predictor, prepare_drawing, RESNET_PATH
from src.web_app import make_handler


def sample_image():
    image = Image.new("L", (320, 320), 0)
    ImageDraw.Draw(image).line((20, 40, 120, 40), fill=255, width=5)
    return image


def png(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class PreprocessingTests(unittest.TestCase):
    def test_blank(self):
        self.assertIsNone(prepare_drawing(Image.new("L", (320, 320))))

    def test_centers_without_squashing(self):
        prepared = prepare_drawing(sample_image())
        self.assertEqual(prepared.size, (28, 28))
        left, top, right, bottom = prepared.getbbox()
        self.assertEqual((left, right), (4, 24))
        self.assertLessEqual(abs(top + bottom - 28), 1)
        self.assertLessEqual(bottom - top, 2)


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.predictor = Predictor()
        cls.server = HTTPServer(("127.0.0.1", 0), make_handler(cls.predictor))
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join()
        cls.server.server_close()

    def request(self, method, path, body=None, headers=None):
        with_connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        try:
            with_connection.request(method, path, body=body, headers=headers or {})
            response = with_connection.getresponse()
            return response.status, response.read()
        finally:
            with_connection.close()

    def post_image(self, image):
        return self.request("POST", "/predict", png(image), {"Content-Type": "image/png"})

    def test_home_and_assets(self):
        for path in ("/", "/app.js", "/style.css"):
            status, body = self.request("GET", path)
            self.assertEqual(status, 200)
            self.assertTrue(body)

    def test_real_checkpoint_returns_three_sorted_class_scores(self):
        status, body = self.post_image(sample_image())
        self.assertEqual(status, 200)
        result = json.loads(body)["predictions"]
        self.assertEqual(len(result), 3)
        scores = [row["score"] for row in result]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(all(0 <= score <= 1 for score in scores))
        self.assertTrue({row["label"] for row in result} <= set(self.predictor.class_names))

    def test_model_metadata(self):
        status, body = self.request("GET", "/model")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["categories"], len(self.predictor.class_names))

    def test_rejects_empty_sketch(self):
        self.assertEqual(self.post_image(Image.new("L", (320, 320)))[0], 422)

    def test_rejects_bad_image(self):
        self.assertEqual(self.post_image(Image.new("L", (40, 40)))[0], 400)
        self.assertEqual(self.request("POST", "/predict", b"bad png", {"Content-Type": "image/png"})[0], 400)


class ResNetTests(unittest.TestCase):
    def test_real_checkpoint_returns_five_sorted_scores(self):
        torch.set_num_threads(1)
        predictor = Predictor(RESNET_PATH)
        self.assertEqual(len(predictor.class_names), 345)
        result = predictor.predict(sample_image(), top_k=5)
        self.assertEqual(len(result), 5)
        scores = [score for _, score in result]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(all(0 <= score <= 1 for score in scores))


if __name__ == "__main__":
    unittest.main()
