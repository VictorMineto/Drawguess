# DrawGuess — Sketch recognition with deep learning

<p align="center">
  <img src="assets/overview.svg" alt="DrawGuess: 345 categories, 73.09% best validation top-1, 87.8% final validation top-3" width="100%">
</p>

**Draw an object with your mouse or touchscreen and let a neural network guess what it is.** DrawGuess is an end-to-end computer vision project: reproducible data preparation, a compact CNN baseline, ImageNet transfer learning, GPU training, checkpoint selection and interactive CPU inference.

[Try locally](#quick-start) · [Results](#experimental-results) · [Architecture](#model-architecture) · [Training notebook](notebooks/train_ResNet.ipynb) · [Class list](config/quickdraw_345.txt)

## Quick start

The pretrained ResNet-18 checkpoint is included in the repository. No dataset download or retraining is required for inference.

```bash
git clone https://github.com/VictorMineto/Drawguess.git
cd Drawguess
python -m venv .venv
```

Activate the environment: `.venv\Scripts\Activate.ps1` on Windows PowerShell, or `source .venv/bin/activate` on macOS/Linux. Then:

```bash
python -m pip install -r requirements.txt
python -m src.web_app
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Draw on the canvas, then select **Predict** to see the top five classes. The browser sends the sketch to a local Python server; inference runs on CPU.

For the original five-class demo, run `python -m src.web_app --model tinycnn`. The desktop version is available with `python -m src.draw_app` (requires Tkinter); use `--checkpoint models/drawguess_cnn.pth` for the legacy model. Use `--port 8001` if port 8000 is occupied.

## Experimental results

| Experiment | Categories | Training drawings / class | Best validation top-1 |
|:--|--:|--:|--:|
| TinyCNN, baseline | 345 | 350 | 44.8% |
| TinyCNN, larger training set | 345 | 1,000 | 49.1% |
| ResNet-18, regularized fine-tuning | 345 | 1,000* | **73.09%** |

**+24.0 percentage points** versus the 1,000-drawing TinyCNN baseline. The final ResNet epoch reports **87.8% top-3** and **1.165 validation cross-entropy**.

<p align="center"><img src="assets/learning_curves.svg" width="100%" alt="Actual logged training and validation accuracy and loss over 15 epochs"></p>

The recorded experiment uses a Tesla T4 GPU, 15 epochs, AdamW, cosine learning-rate decay, affine sketch augmentation, label smoothing (0.1), dropout (0.2), weight decay (0.01), and validation-based checkpoint selection. The best validation top-1 occurs at epoch 15.

*Dataset provenance: the executed notebook prepares 5,000 training drawings per class in an earlier cell, but a subsequent executed cell sets the training path to `n1150_seed42` (1,000 training drawings per class). The table follows that later path; checkpoint metadata should be checked to confirm the exact training-set size. The larger dataset is available for future experiments, not claimed as the source of the reported score.*

These are **validation**, not test or real-world canvas accuracy scores. The test set remains unevaluated in the published ResNet notebook. Training loss uses label smoothing whereas validation loss uses standard cross-entropy, so their absolute values are not directly comparable.

Sources: [executed ResNet notebook](notebooks/train_ResNet.ipynb), [extracted epoch logs](assets/resnet_training_log.csv), [TinyCNN run 1](outputs/runs/20261205_114934_429357/history.csv), [TinyCNN run 2](outputs/runs/20261205_133915_911956/history.csv).

## Model architecture

<p align="center"><img src="assets/architecture.svg" width="100%" alt="ResNet-18 architecture from 1 by 28 by 28 input to 345 logits"></p>

The torchvision ResNet-18 is adapted to small monochrome images: its first convolution accepts one channel with stride 1, the initial max-pool is removed, and the final classification head outputs 345 logits. ImageNet RGB filters are summed across channels to initialize the grayscale stem. The notebook reports 11,347,225 parameters. The original TinyCNN provides a lightweight baseline.

## Data and training

The [Google Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset) contains bitmap sketches covering 345 categories. The preparation pipeline samples each class reproducibly using seed 42, reserves 75 validation and 75 test sketches per class, and assigns the remainder to training. This keeps the evaluation subsets fixed when increasing the number of training sketches, provided the source files and seed remain unchanged.

| Split | Reference configuration | Expanded configuration |
|:--|--:|--:|
| Training | 345,000 | 1,725,000 |
| Validation | 25,875 | 25,875 |
| Test | 25,875 | 25,875 |

To reproduce the reference configuration locally from the repository root (GPU recommended):

```bash
python -m pip install -r requirements-train.txt
python -c "from src.prepare_data import prepare_data; prepare_data(samples_per_class=1150, seed=42)"
```

Use the [ResNet notebook](notebooks/train_ResNet.ipynb) as the experiment record, or run the following Python code from the project root. For a local machine, replace the Colab setup and Drive paths with local paths.

```python
from pathlib import Path
from src.train_resnet import train_resnet

run = train_resnet(
    data_dir=Path("data/processed/quickdraw345/n1150_seed42"),
    output_dir=Path("outputs/runs"),
    architecture="resnet18", epochs=15, batch_size=128,
    pretrained=True, seed=42, backbone_lr=1e-4, head_lr=1e-3,
    augmentation=True, weight_decay=1e-2, label_smoothing=0.1,
    dropout=0.2, patience=5,
)
```

To prepare the expanded dataset, call `prepare_data(samples_per_class=5150, seed=42)` and point the training call at `n5150_seed42`.

## Repository map

| Path | Purpose |
|:--|:--|
| [src/prepare_data.py](src/prepare_data.py) | Download, stratified sampling and cached datasets |
| [src/model.py](src/model.py) / [src/resnet.py](src/resnet.py) | TinyCNN and grayscale residual models |
| [src/train.py](src/train.py) / [src/train_resnet.py](src/train_resnet.py) | Training, validation, checkpointing |
| [src/evaluate.py](src/evaluate.py) | Held-out evaluation and macro F1 |
| [src/inference.py](src/inference.py) | Shared preprocessing and CPU inference |
| [src/web_app.py](src/web_app.py) / [src/web/](src/web/) | Browser demo |
| [models/](models/) | Pretrained checkpoints |
| [notebooks/](notebooks/) | Executed experiments |

Run automated tests with `python -m unittest discover -s tests -v`.

## Limitations

DrawGuess is a closed-set classifier: it always ranks known categories, even when a sketch is ambiguous or outside the vocabulary. Softmax scores are not calibrated confidence estimates. Browser sketches can differ from dataset images because of stroke thickness, centering and drawing style. A held-out test evaluation and a browser-specific benchmark are necessary before claiming real-world accuracy.

Data credit: Google Quick, Draw! ([dataset and terms](https://github.com/googlecreativelab/quickdraw-dataset)).
