# FloodNet Post-Disaster Semantic Segmentation

An end-to-end deep learning and computer vision pipeline for pixel-level post-flood scene understanding on UAV aerial imagery using the **FloodNet** dataset. This project benchmarks **Baseline U-Net**, **MobileNetV2 U-Net**, and **DeepLabV3+** (both standard and hyperparameter-tuned variants), converts all trained models to **TensorFlow Lite (`.tflite`)** for crash-free CPU inference on macOS, and deploys them in an interactive **Streamlit** comparison studio.

> **Note on Model Files:** Because the trained model files exceed GitHub's 100 MB file size limit, they are **not** uploaded to this repository. Follow the [step-by-step workflow](#usage-step-by-step-workflow) below to run `Capstone_Project.ipynb` and generate the `.keras` and `.tflite` models locally.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset & Preprocessing](#dataset--preprocessing)
- [Model Architectures & Tuning](#model-architectures--tuning)
- [Repository Structure](#repository-structure)
- [Installation & Setup](#installation--setup)
- [Usage (Step-by-Step Workflow)](#usage-step-by-step-workflow)
  - [Step 1: Run `Capstone_Project.ipynb` to Generate `.keras` Models](#step-1-run-capstone_projectipynb-to-generate-keras-models)
  - [Step 2: Convert `.keras` Models to `.tflite`](#step-2-convert-keras-models-to-tflite)
  - [Step 3: Launch the Streamlit App](#step-3-launch-the-streamlit-app)
- [Evaluation Metrics](#evaluation-metrics)
- [Scope, Limitations & Responsible Use](#scope-limitations--responsible-use)
- [References](#references)

---

## Project Overview

During flood disasters, emergency response teams, civic authorities, and remote sensing analysts need rapid visual understanding of affected areas—manual review of aerial drone imagery is slow and error-prone. This project automates post-flood damage assessment by assigning a semantic class label to every pixel in an aerial photograph, distinguishing between flooded and non-flooded infrastructure (buildings and roads), natural water bodies, vegetation, and vehicles.

### Key Features

- **Multi-Architecture Benchmarking**: Trains and compares three segmentation architectures—**Baseline U-Net**, **MobileNetV2 U-Net**, and **DeepLabV3+**.
- **Automated Hyperparameter Tuning**: Uses `keras-tuner` (`BayesianOptimization`) to optimize learning rate, spatial dropout, batch size, optimizer, and loss configuration, saving the best checkpoint per architecture.
- **macOS-Safe TFLite Pipeline**: Resolves macOS `libc++abi` / POSIX mutex deadlocks (`pthread_mutex_lock`) by converting `.keras` checkpoints to single-threaded `.tflite` flatbuffers.
- **Comprehensive Holdout Evaluation**: Computes Mean IoU (mIoU), per-class IoU, overall pixel accuracy, and 10×10 row-normalized confusion matrices.
- **Interactive Streamlit Studio**: Dynamically loads all 6 `.tflite` models (`Standard` and `Tuned` variants) with **Single Model Analysis** and **Multi-Model Comparison** modes.

---

## Dataset & Preprocessing

This project uses UAV aerial imagery from **FloodNet** (captured by DJI Mavic Pro drones at 200 ft AGL following Hurricane Harvey in Fort Bend County, Texas, at a native resolution of `4000 × 3000` pixels).

- **Working Subset**: 398 aerial images and corresponding pixel-wise segmentation masks.
- **Preprocessing Pipeline (`tf.data`)**:
  - Images resized to `128 × 128 × 3` and pixel values normalized to `[0.0, 1.0]`.
  - Segmentation masks resized with nearest-neighbor interpolation to preserve discrete class IDs (`0–9`).
  - Reproducible train / validation / holdout test splits with `.cache()`, `.shuffle()`, `.batch()`, and `.prefetch(tf.data.AUTOTUNE)`.

### Target Classes (10 Classes)

| Class ID | Class Name | Description |
| :---: | :--- | :--- |
| `0` | `Background` | Unclassified / background regions |
| `1` | `Building-flooded` | Buildings where flood water touches at least one outer wall |
| `2` | `Building-non-flooded` | Dry buildings without direct flood water contact |
| `3` | `Road-flooded` | Roadways submerged under flood water |
| `4` | `Road-non-flooded` | Dry, traversable roadways |
| `5` | `Water` | Natural water bodies (rivers, lakes, retention ponds) |
| `6` | `Tree` | Trees and dense canopy |
| `7` | `Vehicle` | Cars, trucks, and other vehicles |
| `8` | `Pool` | Swimming pools |
| `9` | `Grass` | Grass, lawns, and ground cover |

---

## Model Architectures & Tuning

Six model variants are maintained across training and tuning:

1. **Baseline U-Net** (Standard & Tuned): Symmetric encoder-decoder architecture with skip connections built from scratch using the Keras Functional API.
2. **MobileNetV2 U-Net** (Standard & Tuned): Lightweight transfer-learning U-Net using a frozen ImageNet-pretrained `MobileNetV2` encoder paired with transposed-convolution upsampling blocks.
3. **DeepLabV3+** (Standard & Tuned): Encoder-decoder architecture featuring Atrous Spatial Pyramid Pooling (ASPP) for multi-scale contextual feature extraction.

Standard checkpoints are stored in `models/` and hyperparameter-tuned checkpoints (via `BayesianOptimization`) are stored in `tuned_models/`. Because these trained model files are larger than 100 MB, they are excluded from the GitHub repository and must be generated locally by running `Capstone_Project.ipynb`.

---

## Repository Structure

```text
.
├── Capstone_Project.ipynb      # Main notebook: EDA, training, tuning, and holdout evaluation
├── convert_to_tflite.py        # Converts models/ and tuned_models/ .keras files to tflite/
├── app.py                      # Streamlit web app (Single & Multi-Model TFLite inference)
├── models/                     # Standard trained .keras checkpoints (generated locally; >100 MB, not on GitHub)
│   ├── Baseline_UNet_best.keras
│   ├── MobileNetV2_UNet_best.keras
│   └── DeepLabV3_Plus_best.keras
├── tuned_models/               # Hyperparameter-tuned .keras checkpoints (generated locally; >100 MB, not on GitHub)
│   ├── Baseline_UNet_tuned.keras
│   ├── MobileNetV2_UNet_tuned.keras
│   └── DeepLabV3_Plus_tuned.keras
├── tflite/                     # Converted .tflite models (generated locally; auto-discovered by app.py)
├── evaluation_results/         # Confusion matrix heatmaps and holdout metrics
├── requirements.txt            # Python dependencies
└── README.md
```

---

## Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 2. Create and Activate a Virtual Environment

```bash
python3 -m venv flood_env
source flood_env/bin/activate        # macOS / Linux
# flood_env\Scripts\activate       # Windows
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Usage (Step-by-Step Workflow)

Because the trained models exceed GitHub's 100 MB file size limit and are not included in this repository, follow these three steps in order to generate the models locally, convert them for deployment, and launch the interactive web application.

### Step 1: Run `Capstone_Project.ipynb` to Generate `.keras` Models

Open and execute all cells in **`Capstone_Project.ipynb`** (via Jupyter Notebook, JupyterLab, or VS Code):

```bash
jupyter notebook Capstone_Project.ipynb
```

Running this notebook will:
1. Perform Exploratory Data Analysis (EDA) and build the `tf.data` preprocessing pipeline.
2. Train all three standard architectures and save their `.keras` checkpoints into the **`models/`** folder.
3. Run Keras Tuner (`BayesianOptimization`) and save the best tuned `.keras` checkpoints into the **`tuned_models/`** folder.
4. Run `evaluate_model_comprehensive` on the holdout test set to generate 10×10 confusion matrix heatmaps and IoU metrics in `evaluation_results/`.

### Step 2: Convert `.keras` Models to `.tflite`

Once all six `.keras` checkpoints have been generated in `models/` and `tuned_models/`, run the conversion script to export them into the **`tflite/`** folder:

```bash
python convert_to_tflite.py
```

This script enforces single-threaded CPU execution flags and `compile=False` to prevent macOS C++ mutex deadlocks. Models originating from `tuned_models/` are automatically prefixed with `tuned_` inside `tflite/` so all six `.tflite` models coexist cleanly.

### Step 3: Launch the Streamlit App

With the `.tflite` models ready in `tflite/`, launch Streamlit using your active environment's Python interpreter to avoid path mismatches:

```bash
python -m streamlit run app.py
```

Open `http://localhost:8501` in your browser. Inside the app, you can:
- Switch between **Single Model Analysis** and **Multi-Model Comparison** (up to all 6 models side-by-side).
- Upload any aerial drone image (`.jpg`, `.jpeg`, `.png`).
- Adjust the **Mask Overlay Transparency (Alpha)** slider.
- Inspect the **Surface Area Distribution (%)** table across all 10 FloodNet classes.

---

## Evaluation Metrics

Models are evaluated on the holdout test set using:
- **Mean Intersection over Union (mIoU)**
- **Per-Class IoU** (critical for monitoring minority classes such as `Vehicle`, `Pool`, `Building-flooded`, and `Road-flooded`)
- **Overall Pixel Accuracy**
- **10×10 Row-Normalized Confusion Matrix**

| Model Variant | Format | Holdout mIoU | Overall Pixel Accuracy |
| :--- | :---: | :---: | :---: |
| Standard Baseline U-Net | `.tflite` | 0.2280 | 67.35% |
| Tuned Baseline U-Net | `.tflite` | 0.2206 | 66.84% |
| Standard MobileNetV2 U-Net | `.tflite` | 0.2426 | 71.54% |
| Tuned MobileNetV2 U-Net | `.tflite` | 0.1839 | 67.62% |
| Standard DeepLabV3+ | `.tflite` | **0.3628** | **74.86%** |
| Tuned DeepLabV3+ | `.tflite` | 0.2949 | 72.07% |

---

## Scope, Limitations & Responsible Use

- **Out of Scope**: Real-time drone video stream processing, flood depth estimation, and direct automated emergency dispatch.
- **Known Challenges**: Severe pixel-level class imbalance can reduce IoU on small objects (`Vehicle`, `Pool`), and top-down UAV views make distinguishing `Building-flooded` from `Building-non-flooded` dependent on surrounding water context.
- **Responsible Use**: This system is designed to support **situational awareness only**. All model outputs should be validated by human experts before making emergency response decisions.

---

## References

- **FloodNet Dataset & Paper**: Rahnemoonfar, M., Chowdhury, T., Sarkar, A., Varshney, D., Yari, M., & Murphy, R. R. (2021). *FloodNet: A High Resolution Aerial Imagery Dataset for Post Flood Scene Understanding*. IEEE Access, 9, 89644–89654. ([arXiv:2012.02951](https://arxiv.org/abs/2012.02951) | [NADBenchmarks](https://roc-hci.github.io/NADBenchmarks/FloodNet.html))
