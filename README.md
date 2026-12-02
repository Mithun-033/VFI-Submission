# Neural Video Frame Interpolation (VFI)

An efficient deep learning framework for **Video Frame Interpolation (VFI)** built with PyTorch. This project synthesizes high-quality, temporally coherent intermediate frames between consecutive video frames—enabling smooth frame-rate upconversion (e.g., 30 FPS $\to$ 60 FPS), slow-motion synthesis, and motion restoration.

---

## ✨ Features

- **High-Fidelity Frame Synthesis**: Generates sharp, realistic in-between frames by capturing complex motion trajectories and handling occlusions.
- **Artifact & Blur Reduction**: Employs an edge-aware composite loss that suppresses ghosting and maintains sharp object boundaries across rapid motion.
- **Optimized for Speed & Efficiency**: Leverages mixed-precision (`bfloat16`) and modern graph compilation (`torch.compile`) for high-throughput training and inference.
- **End-to-End Pipeline**: Includes complete workflows for data ingestion, training on standard benchmarks (like Vimeo-90K), quantitative evaluation, and video inference.

---

## 🎬 How It Works

Given two consecutive video frames $I_0$ and $I_1$, the model predicts the intermediate frame $I_{0.5}$:

```
  Frame I₀                   Frame I₁
   [ 30fps ]                [ 30fps ]
      \                        /
       \                      /
        ▼                    ▼
     ┌───────────────────────────┐
     │      VFI Neural Model     │
     └───────────────────────────┘
                   │
                   ▼
              Frame I₀.₅
          [ Smooth 60fps ]
```

---

## 🚀 Quick Start

### 1. Installation

Clone the repository and install the dependencies using [`uv`](https://github.com/astral-sh/uv) (recommended) or `pip`:

```bash
# Clone the repository
git clone https://github.com/<username>/vfi-project.git
cd vfi-project

# Install dependencies
uv sync
```

### 2. Inference (Interpolate a Video or Image Pair)

Interpolate between two frames or increase a video's frame rate:

```bash
# Interpolate two images
python -m src.infer --input_frames frame_0.png frame_1.png --output frame_interp.png

# Double video frame rate
python -m src.infer --video input.mp4 --output output_60fps.mp4 --multiplier 2
```

---

## 🏋️ Training & Evaluation

### Training

To train the model on benchmark datasets (e.g., Vimeo-90K Triplet dataset):

```bash
python -m src.train.train --epochs 50 --batch_size 16
```

### Evaluation

Evaluate model performance using standard metrics (PSNR, SSIM):

```bash
python -m src.train.eval --checkpoint model_checkpoint.pt
```

---

## 📂 Repository Structure

```text
├── src/
│   ├── data/          # Dataset loaders, pre-processing, and augmentation
│   ├── model/         # Neural network architectures & configurations
│   ├── train/         # Training pipeline, loss functions, and evaluation
│   └── infer.py       # Standalone inference & video processing script
├── pyproject.toml     # Environment specifications and dependencies
└── README.md
```

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
