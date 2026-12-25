# DeepShield: AI-Based Deepfake and Media Authenticity Detection System

DeepShield is a full-stack web application that helps users evaluate whether an uploaded image is likely **Real / Authentic** or **AI-Generated**, using deep learning image classification, **Grad-CAM explainability**, and classical image forensics (**Error Level Analysis**, **2D FFT frequency spectrum**, and **EXIF inspection**).

## Features Mapped to Project Objectives

1. **Simple, User-Friendly Web App**: Clean dark forensic UI built with React, Vite, and Tailwind CSS.
2. **Deep Learning Image Classification**: PyTorch + Hugging Face Vision Transformer (`Organika/sdxl-detector`, Swin Transformer architecture by default; swappable via `DEEPSHIELD_MODEL_ID`).
3. **Single Image Upload & Analysis**: Drag-and-drop scanner for PNG, JPG, JPEG, WEBP, and BMP images.
4. **Prediction Results & Confidence Scores**: Clear verdict badge (`REAL`, `AI-GENERATED`, `UNCERTAIN`), circular confidence gauge, dual probability bars, and risk classification.
5. **Multi-Image Batch Analysis**: Upload up to 20 images simultaneously, inspect summary KPIs, filter results, open detailed forensic modals, and export results as CSV.
6. **Grad-CAM Explainability**: PyTorch hook-based Grad-CAM generates heatmaps highlighting which image regions most influenced the model's prediction, complete with an interactive opacity overlay slider and spatial quadrant focus scores.
7. **Analytics & Model Performance Dashboard**: Live scan metrics (total scans, verdict donut chart, confidence distribution, daily trend) plus a model evaluation panel (confusion matrix, ROC curve, per-class report).
8. **Evaluation Metrics (Accuracy, Precision, Recall, F1-Score)**: Real scikit-learn evaluation via `backend/evaluate_model.py` and full transfer-learning training pipeline via `backend/train_model.py`.
9. **Easy Single-Server Launch**: Once built, Flask serves both the REST API and the React web application on `http://localhost:5000`.

## Project Structure

```text
DeepShield/
├── backend/
│   ├── app.py              # Flask REST API + static frontend server
│   ├── detector.py         # PyTorch / Hugging Face classifier & pipeline
│   ├── gradcam.py          # Grad-CAM hook engine (Swin, ConvNeXt, ViT, CNN)
│   ├── forensics.py        # ELA, 2D FFT spectrum, EXIF & image stats
│   ├── database.py         # SQLite scan & batch persistence
│   ├── evaluate_model.py   # Compute real Accuracy/Precision/Recall/F1/ROC
│   ├── train_model.py      # Transfer-learning trainer (EfficientNet-B0 / ResNet-18)
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/     # Navbar, ConfidenceGauge, ScanResultView
│   │   ├── pages/          # Detector, Batch, Dashboard, History, About
│   │   └── lib/api.js
│   ├── package.json
│   └── vite.config.js
└── start.bat               # One-click Windows launcher
```

## Quick Start

### 1. Install Backend Dependencies
```bash
cd DeepShield/backend
pip install -r requirements.txt
```

### 2. Install & Build Frontend
```bash
cd DeepShield/frontend
npm.cmd install
npm.cmd run build
```

### 3. Run DeepShield
Double-click `DeepShield/start.bat` or run:
```bash
cd DeepShield/backend
python app.py
```
Then open **http://localhost:5000** in your browser.

*(Optional development mode)*: Run `npm.cmd run dev` inside `DeepShield/frontend/` to start Vite on `http://localhost:5173` with `/api` proxied to Flask on port `5000`.

## Model Evaluation, Calibration & Robustness

### Prepare a Leakage-Safe Benchmark Split
Put images you already have in `benchmark_data/raw/real/` and `benchmark_data/raw/fake/` (optionally `fake/<generator>/`). The preparer does not download data. It removes exact duplicates, drops any near-duplicate cluster that mixes real and AI labels, keeps remaining near-duplicates inside one split, and writes `manifest.csv` plus `dataset_integrity.json`. Output stays in `benchmark_data/`, outside `backend/data/`.

From the DeepShield folder in Windows Command Prompt:

```bat
python backend\prepare_dataset.py --input .\benchmark_data\raw --output .\benchmark_data --source "your-dataset-name" --license "your-license" --train-ratio 0 --val-ratio 0.3 --test-ratio 0.7 --seed 42
```

### Evaluate Against a Labeled Dataset
Organize test images into `real/` and `fake/` (optionally grouped by generator under `fake/<generator>/`):
```bash
python backend/evaluate_model.py --data ./path/to/test_dataset
```
To fit **validation-only temperature calibration** on the prepared split (strictly separated from the test set, with SHA-256 + perceptual aHash leakage checks):

```bat
python backend\evaluate_model.py --data .\benchmark_data\splits\test --val-data .\benchmark_data\splits\val --save-calibration
```
This computes verified **Accuracy**, **Precision**, **Recall**, **F1-Score**, **ROC-AUC**, **False Positive Rate**, **False Negative Rate**, **Confusion Matrix**, **Per-Generator Breakdown** (including per-generator FNR), **Transformation Robustness** (JPEG Q=75/Q=50, resize 50%, Gaussian blur, center crop 80%, each with FPR and FNR), **ECE**, **Brier Score**, **Log Loss**, and **UNCERTAIN band coverage / selective accuracy**, saving them to `backend/model/metrics.json` for the Dashboard. That file is local evaluation output and is gitignored. No accuracy number is stored until you run this command on your own images.

### Run Automated Tests
```bash
python -m unittest discover -s tests -v
```

### Fine-Tune Your Own Model
Organize training/validation images into `train/real`, `train/fake`, `val/real`, `val/fake`:
```bash
python backend/train_model.py --data ./path/to/dataset --arch efficientnet_b0 --epochs 8
```

## API Endpoints

| Method | Route | Description |
|--------|-------|-------------|
| `GET` | `/api/health` | Service status, active model info, device (CPU/CUDA) |
| `POST` | `/api/model/load` | Trigger model initialization |
| `POST` | `/api/analyze` | Single image authenticity + Grad-CAM + forensics |
| `POST` | `/api/analyze/batch` | Multi-image batch analysis (up to 20 images) |
| `GET` | `/api/history` | Paginated scan history with search & verdict filter |
| `GET` | `/api/history/<id>` | Full saved report for a single scan |
| `DELETE` | `/api/history/<id>` | Delete a scan and its generated artifacts |
| `DELETE` | `/api/history` | Clear all history |
| `GET` | `/api/dashboard` | Live analytics + `metrics.json` model evaluation report |
| `GET` | `/api/evaluate` | Raw model evaluation metrics JSON |

## Limitations & Responsible Use

AI image detection is probabilistic, not absolute proof. Heavy recompression, screenshots, cropping, filters, and unseen generative architectures can affect confidence scores. Always combine automated findings with human judgment and source verification.
