# CNN From Scratch (Pure NumPy)

[Try the live demo in your browser](https://app-mgzmfbeqvhqtfxzf2wuv6c.streamlit.app/)

A complete, educational **Convolutional Neural Network (CNN)** implemented from scratch using only **NumPy**—no PyTorch, TensorFlow, or JAX. Every forward pass, backward gradient, weight initialization, loss function, pooling operator, and Adam parameter update is written transparently so you can inspect and understand how modern deep learning frameworks work under the hood.

---

## Table of Contents

- [Highlights](#highlights)
- [Results & Screenshots](#results--screenshots)
- [Network Architecture](#network-architecture)
- [Mathematical Walkthrough](#mathematical-walkthrough)
  - [1. 2D Convolution via `im2col` + BLAS](#1-2d-convolution-via-im2col--blas)
  - [2. 2D Max Pooling (`MaxPool2d`)](#2-2d-max-pooling-maxpool2d)
  - [3. Activation Functions](#3-activation-functions)
  - [4. Dense (`Linear`) Layers & Regularization](#4-dense-linear-layers--regularization)
  - [5. Softmax + Cross-Entropy Combined Gradient](#5-softmax--cross-entropy-combined-gradient)
  - [6. Adam Optimizer](#6-adam-optimizer)
- [Project Layout](#project-layout)
- [Quick Start](#quick-start)
- [Dataset Preparation](#dataset-preparation)
- [Training CLI Reference](#training-cli-reference)
- [Python Model API](#python-model-api)
- [Troubleshooting & Design Notes](#troubleshooting--design-notes)
- [License](#license)

---

## Highlights

- **100% Pure-NumPy Autograd Mechanics**: Explicit `forward`, `backward`, and `step` methods on every layer (`Convolution`, `MaxPool2d`, `Flatten`, `Linear`, activations, and losses).
- **Fast Vectorized Convolutions**: Uses `numpy.lib.stride_tricks.sliding_window_view` (`im2col`) and BLAS matrix multiplication (`@`) with support for **padding**, **stride**, **dilation**, and **He initialization**.
- **Exact Softmax + Cross-Entropy Backprop**: Passes the numerically stable combined logit gradient $(p - y) / N$ directly to the final dense layer (`skip_last_softmax=True` in `MLP.backward`).
- **Built-in Adam Optimizer**: Maintains per-parameter first/second moment estimates ($m_t, v_t$) with bias correction inside `Linear` and `Convolution`.
- **End-to-End CLI & Visual Diagnostics**: `scripts/train.py` loads image folders, trains the network, prints per-epoch loss/accuracy, and saves training curves, a confusion matrix, and sample validation predictions.

---

## Results & Screenshots

Trained from scratch on **3,000 grayscale MNIST digit images** (`300` images per class across digits `0`–`9`, `80/20` train/validation split = `2,400` train / `600` validation) using the default CLI configuration (`28x28`, 10 epochs, batch size `64`, Adam `lr=0.003`):

| Metric | Value |
| :--- | :--- |
| **Dataset** | MNIST (`0`–`9`, 300 images/class) |
| **Train / Validation Split** | 2,400 train / 600 val (`--train-split 0.8`) |
| **Epochs** | 10 (`~2.7s` / epoch on CPU) |
| **Final Train Loss / Accuracy** | `0.0047` / **99.96%** |
| **Final Validation Loss / Accuracy** | `0.0998` / **97.17%** |
| **Peak Validation Accuracy** | **97.67%** (Epoch 8, `val_loss=0.0782`) |

### Training & Validation Curves

![Training Loss and Accuracy Curves](assets/loss_curve.png)

<details>
<summary>Per-epoch training log (click to expand)</summary>

```text
Epoch 01/10 | train_loss=0.3035 train_acc=89.92% | val_loss=0.2816 val_acc=91.17%
Epoch 02/10 | train_loss=0.1703 train_acc=94.88% | val_loss=0.1944 val_acc=94.67%
Epoch 03/10 | train_loss=0.1058 train_acc=97.25% | val_loss=0.1130 val_acc=97.00%
Epoch 04/10 | train_loss=0.0859 train_acc=97.04% | val_loss=0.1672 val_acc=94.17%
Epoch 05/10 | train_loss=0.0364 train_acc=99.04% | val_loss=0.0944 val_acc=96.67%
Epoch 06/10 | train_loss=0.0226 train_acc=99.42% | val_loss=0.1050 val_acc=97.00%
Epoch 07/10 | train_loss=0.0200 train_acc=99.42% | val_loss=0.1124 val_acc=96.50%
Epoch 08/10 | train_loss=0.0067 train_acc=100.00% | val_loss=0.0782 val_acc=97.67%
Epoch 09/10 | train_loss=0.0205 train_acc=99.54% | val_loss=0.1059 val_acc=96.17%
Epoch 10/10 | train_loss=0.0047 train_acc=99.96% | val_loss=0.0998 val_acc=97.17%
Validation accuracy: 97.17%
```

</details>

### Validation Confusion Matrix

![Validation Confusion Matrix](assets/confusion_matrix.png)

### Sample Validation Predictions

Green titles indicate correct predictions (`T:<true> P:<pred> (<confidence>)`); red titles highlight misclassifications:

![Sample Validation Predictions](assets/sample_predictions.png)

---

## Network Architecture

By default, `scripts/train.py` constructs a compact LeNet-style CNN for `28x28` images:

```mermaid
flowchart LR
    In["Input (B, C, 28, 28)"] --> C1["Conv2d 3x3, pad=1, 16 filters -> (B, 16, 28, 28)"]
    C1 --> R1["ReLU"]
    R1 --> P1["MaxPool2d 2x2, stride=2 -> (B, 16, 14, 14)"]
    P1 --> C2["Conv2d 3x3, pad=1, 32 filters -> (B, 32, 14, 14)"]
    C2 --> R2["ReLU"]
    R2 --> P2["MaxPool2d 2x2, stride=2 -> (B, 32, 7, 7)"]
    P2 --> F["Flatten -> (B, 1568)"]
    F --> L1["Linear 1568 -> 64 + ReLU"]
    L1 --> L2["Linear 64 -> K + Softmax"]
    L2 --> Loss["CrossEntropyLoss"]
```

---

## Mathematical Walkthrough

### 1. 2D Convolution via `im2col` + BLAS

For an input tensor of spatial size $H \times W$, kernel size $K$, padding $P$, stride $S$, and dilation $D$, the effective kernel span and output spatial dimension $H_{\text{out}}$ are:

$$
K_{\text{eff}} = K + (K - 1)(D - 1), \qquad H_{\text{out}} = \left\lfloor \frac{H + 2P - K_{\text{eff}}}{S} \right\rfloor + 1
$$

1. **Initialization (He Normal)**: To keep activation variance stable across `ReLU` layers, filters are initialized from:
   ```math
   W \sim \mathcal{N}\!\left(0,\; \sqrt{\frac{2}{C_{\text{in}} \cdot K^2}}\right), \qquad b = \mathbf{0}
   ```
2. **Forward Pass (`im2col`)**: Instead of four nested Python loops over `(batch, filter, row, col)`, `Convolution.forward` extracts all receptive-field patches with `sliding_window_view` and reshapes them into a 2D matrix $X_{\text{col}} \in \mathbb{R}^{(B \cdot H_{\text{out}} \cdot W_{\text{out}}) \times (C_{\text{in}} K^2)}$. The entire convolution reduces to a single BLAS matrix multiplication:
   ```math
   Y_{\text{flat}} = X_{\text{col}} W_{\text{flat}}^{\top} + b
   ```
3. **Backward Pass**: Given upstream gradient $\nabla Y_{\text{flat}} = \frac{\partial L}{\partial Y_{\text{flat}}}$:
   ```math
   \nabla W_{\text{flat}} = \frac{1}{B} (\nabla Y_{\text{flat}})^{\top} X_{\text{col}}, \qquad \nabla b = \frac{1}{B} \sum \nabla Y_{\text{flat}}, \qquad \nabla X_{\text{col}} = \nabla Y_{\text{flat}} W_{\text{flat}}
   ```
   $\nabla X_{\text{col}}$ is then accumulated back onto the padded input grid across the $K \times K$ kernel offsets (only 9 vectorized slice additions for a $3\times 3$ kernel).

### 2. 2D Max Pooling (`MaxPool2d`)

Downsamples feature maps by selecting the maximum activation in each $P \times P$ window and caching its index (`argmax`). During backpropagation, `MaxPool2d.backward` routes each gradient value exclusively to the winning spatial position that produced the maximum in the forward pass (zero elsewhere).

### 3. Activation Functions

Implemented in `src/cnn_from_scratch/activations.py`:

| Class | Forward $f(x)$ | Backward $\frac{\partial L}{\partial x}$ |
| :--- | :--- | :--- |
| `ReLU` | $\max(0, x)$ | $\nabla y \odot \mathbb{I}(x > 0)$ |
| `Sigmoid` | $\sigma(x) = \frac{1}{1 + e^{-x}}$ | $\nabla y \odot \sigma(x)(1 - \sigma(x))$ |
| `Tanh` | $\tanh(x)$ | $\nabla y \odot (1 - \tanh^2(x))$ |
| `Softmax` | $\frac{e^{x_i - \max(x)}}{\sum_j e^{x_j - \max(x)}}$ | $J_{\text{softmax}} \nabla y$ (skipped when fused with `CrossEntropyLoss`) |

### 4. Dense (`Linear`) Layers & Regularization

`Linear` uses Xavier/Glorot uniform initialization:

$$
W \sim \mathcal{U}(-a, a), \qquad a = \sqrt{\frac{6}{d_{\text{in}} + d_{\text{out}}}}
$$

Optional weight regularization is supported via `regularisation` (`"l1"`, `"l2"`, or `"elastic"`) with `reg_strength=(lambda_1, lambda_2)`:
- **L1**: adds $\lambda_1 \operatorname{sign}(W)$ to $\nabla W$
- **L2**: adds $\lambda_2 W$ to $\nabla W$
- **Elastic Net**: adds $\lambda_1 \operatorname{sign}(W) + \lambda_2 W$ to $\nabla W$

### 5. Softmax + Cross-Entropy Combined Gradient

For predicted probabilities $p = \operatorname{Softmax}(z)$ and one-hot target $y$, the cross-entropy loss is:

$$
L = -\frac{1}{N} \sum_{i=1}^{N} \log \left(\max(p_{i, y_i},\, 10^{-12})\right)
$$

Differentiating $L$ directly with respect to the pre-softmax logits $z$ yields the clean, numerically stable expression:

$$
\frac{\partial L}{\partial z} = \frac{p - y_{\text{one-hot}}}{N}
$$

`CrossEntropyLoss.backward` computes this logit gradient, and `CNNClassifier.backward` passes `skip_last_softmax=True` to `MLP.backward` so the Softmax Jacobian is not applied a second time.

### 6. Adam Optimizer

Both `Convolution` and `Linear` maintain per-parameter moment buffers $(m, v)$ and update weights in `step()` with bias-corrected Adam ($\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$):

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2
$$
$$

$$
\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}, \qquad \theta_t = \theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}
$$

---

## Project Layout

```text
CNN/
├── assets/                          # README screenshots (loss curves, confusion matrix, predictions)
├── data/
│   └── mnist/                       # Bundled MNIST subset (3,000 PNGs, 300 per digit 0-9)
├── scripts/
│   └── train.py                     # CLI training, evaluation, and diagnostic plot generation
├── src/
│   └── cnn_from_scratch/
│       ├── __init__.py              # Public exports: CNNClassifier, load_image_folder, train_test_split
│       ├── activations.py           # ReLU, Sigmoid, Tanh, Softmax
│       ├── data.py                  # load_image_folder & train_test_split
│       ├── layers.py                # Convolution (im2col), MaxPool2d, Flatten, Linear, Adam helper
│       ├── losses.py                # CrossEntropyLoss, MeanSquaredError
│       ├── metrics.py               # accuracy, confusion_matrix
│       ├── mlp.py                   # Multi-layer perceptron classifier head
│       └── model.py                 # CNNClassifier & TrainingHistory dataclass
├── requirements.txt                 # matplotlib, numpy, Pillow, tqdm
├── LICENSE                          # MIT License
└── README.md
```

---

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/Tuhin-SnapD/CNN.git
cd CNN
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Train on the bundled MNIST dataset (plug-and-play)

A 3,000-image MNIST subset (`300` PNGs per digit `0`–`9`) is already included under `data/mnist/`, so you can train immediately:

**Windows (PowerShell):**

```powershell
$env:PYTHONPATH = "src"
python scripts/train.py --data-dir data/mnist --to-grayscale --epochs 10 --batch-size 64 --learning-rate 0.003
```

**macOS / Linux:**

```bash
PYTHONPATH=src python scripts/train.py --data-dir data/mnist --to-grayscale --epochs 10 --batch-size 64 --learning-rate 0.003
```

After training completes, check `runs/` for:
- `runs/loss_curve.png`
- `runs/confusion_matrix.png`
- `runs/sample_predictions.png`

---

## Dataset Preparation

Place images in class-specific subdirectories under a root dataset folder:

```text
data/
├── class_a/
│   ├── image_001.png
│   └── ...
└── class_b/
    ├── image_001.jpg
    └── ...
```

- Supported image formats: any format readable by Pillow (`.png`, `.jpg`, `.jpeg`, etc.).
- Class labels are assigned alphabetically (`0, 1, ..., K-1`) based on subfolder names.
- All images are resized to `--image-size HEIGHT WIDTH` (default `28 28`) and normalized to `[0.0, 1.0]`.
- Pass `--to-grayscale` for 1-channel `(N, 1, H, W)` inputs; omit it for 3-channel RGB `(N, 3, H, W)` inputs.

---

## Training CLI Reference

Run `python scripts/train.py --help` (with `PYTHONPATH=src`):

| Argument | Default | Description |
| :--- | :--- | :--- |
| `--data-dir` | *(required)* | Path to dataset arranged as `data_dir/class_name/image.*` |
| `--epochs` | `10` | Number of training epochs |
| `--batch-size` | `64` | Mini-batch size |
| `--learning-rate` | `0.003` | Adam learning rate |
| `--image-size H W` | `28 28` | Target image dimensions before feeding into the CNN |
| `--to-grayscale` | `False` | Convert images to 1-channel grayscale |
| `--limit-per-class` | `None` | Optional cap on images loaded per class |
| `--train-split` | `0.8` | Fraction of images used for training |
| `--seed` | `42` | Random seed for dataset split and weight initialization |
| `--output-dir` | `runs` | Output directory for saved plots |
| `--no-plot` | `False` | Skip saving PNG figures |

---

## Python Model API

You can import `cnn_from_scratch` directly in Python (with `src` on `PYTHONPATH`):

```python
import numpy as np
from cnn_from_scratch import CNNClassifier, load_image_folder, train_test_split
from cnn_from_scratch.metrics import confusion_matrix

np.random.seed(42)

images, labels, class_names = load_image_folder(
    "data/mnist",
    image_size=(28, 28),
    to_grayscale=True,
)
x_train, x_val, y_train, y_val = train_test_split(
    images, labels, train_ratio=0.8, seed=42
)

model = CNNClassifier(
    input_dim=28,
    input_channels=images.shape[1],
    conv_filter_sizes=(3, 3),
    conv_num_filters=(16, 32),
    conv_strides=(1, 1),
    conv_paddings=(1, 1),
    pool_sizes=(2, 2),
    conv_activations=("relu", "relu"),
    mlp_hidden_layers=(64, len(class_names)),
    mlp_activations=("relu", "softmax"),
    learning_rate=0.003,
)

history = model.train(x_train, y_train, x_val, y_val, epochs=10, batch_size=64)
val_loss, val_acc = model.evaluate(x_val, y_val)
print(f"Validation loss: {val_loss:.4f} | Validation accuracy: {val_acc * 100:.2f}%")

val_preds = model.predict(x_val)
print(confusion_matrix(val_preds, y_val, num_classes=len(class_names)))
```

---

## Troubleshooting & Design Notes

- **`ModuleNotFoundError: No module named 'cnn_from_scratch'`**: Ensure `src` is on `PYTHONPATH` (`$env:PYTHONPATH="src"` in PowerShell, or `PYTHONPATH=src` in bash/zsh).
- **`FileNotFoundError` or `ValueError` from `load_image_folder`**: Verify that `--data-dir` exists and contains one subfolder per class with image files inside.
- **Headless / non-GUI environments**: Pass `--no-plot` if Matplotlib cannot initialize an image backend on your machine.
- **Why small natural-photo datasets score lower from scratch**: Very small real-world photo datasets (e.g., ~200–250 wild insect/animal photos downsampled to `28x28`) normally require ImageNet pretraining or heavy data augmentation to exceed 90% accuracy. Pure-NumPy CNNs trained from random weights shine on clean, structured datasets like MNIST, Fashion-MNIST, or synthetic shape/symbol datasets.

---

## License

MIT License. See [LICENSE](LICENSE) for the full text.
