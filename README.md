# DrawGuess

Sketch recognition across all 345 categories of Google's [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset), using a fine-tuned ResNet-18 and a local web application.

<p align="center">
  <img src="assets/demo.gif" width="660" alt="Animated illustration of a sketch being drawn, resized and processed by ResNet">
</p>
<p align="center"><sub>Illustration of the inference pipeline.</sub></p>

## Results

| Model | Validation top-1 | Final validation top-3 |
| :--- | ---: | ---: |
| TinyCNN | 49.1% | 68.7% |
| ResNet-18 | **73.09%** | **87.8%** |

ResNet improves top-1 accuracy by 24 percentage points over the TinyCNN baseline. Top-1 is the best validation accuracy; top-3 is from the final epoch. The held-out test set has not been evaluated.

<p align="center">
  <img src="assets/learning_curves.svg" width="850" alt="Measured accuracy and loss over 15 training epochs">
</p>

## Architecture

<p align="center">
  <img src="assets/architecture.svg" width="850" alt="Adapted ResNet-18 architecture and residual building block">
</p>

<sub>Residual block adapted from Figure 2 of [He et al., Deep Residual Learning for Image Recognition (CVPR 2016)](https://arxiv.org/abs/1512.03385).</sub>

The ImageNet-pretrained network uses a grayscale stem, no initial max-pooling and a 345-class head. Fine-tuning uses affine augmentation, AdamW, label smoothing and dropout. The trained model has 11.35 million parameters.

[Training notebook](notebooks/train_ResNet.ipynb) / [Training details and data provenance](docs/experiments.md) / [Class list](config/quickdraw_345.txt)

## Run locally

```bash
git clone https://github.com/VictorMineto/Drawguess.git
cd Drawguess
python -m pip install -r requirements.txt
python -m src.web_app
```

Open [localhost:8000](http://127.0.0.1:8000), draw a sketch and click **Predict**. The included ResNet checkpoint runs on CPU and returns the five highest-scoring categories. No training or dataset download is required.

For the original five-class CNN demo, use `python -m src.web_app --model tinycnn`. Automated tests: `python -m unittest discover -s tests -v`.
