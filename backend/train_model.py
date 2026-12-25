"""Transfer-learning training pipeline for DeepShield (ResNet-18 / EfficientNet-B0).

Allows students and researchers to fine-tune their own binary Real vs AI-Generated
classifier on any local dataset organized as:
    dataset/
      train/
        real/
        fake/
      val/
        real/
        fake/

Saves best checkpoint to `backend/model/custom_detector.pt` and real validation
metrics (Accuracy, Precision, Recall, F1, Confusion Matrix, ROC AUC) to
`backend/model/metrics.json`.

Usage:
    python train_model.py --data ./dataset --epochs 8 --batch-size 16 --arch efficientnet_b0
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

MODEL_DIR = Path(__file__).resolve().parent / "model"


def build_model(arch: str) -> nn.Module:
    if arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, 2)
        return model
    if arch == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, 2)
        return model
    raise ValueError(f"Unsupported architecture '{arch}'. Choose 'efficientnet_b0' or 'resnet18'.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a DeepShield CNN classifier.")
    parser.add_argument("--data", type=Path, required=True, help="Root dataset path with train/ and val/")
    parser.add_argument("--arch", choices=["efficientnet_b0", "resnet18"], default="efficientnet_b0")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] Using device: {device} | Architecture: {args.arch}")

    train_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    train_ds = datasets.ImageFolder(args.data / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(args.data / "val", transform=val_tf)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    print(f"[train] Classes: {train_ds.class_to_idx} | Train={len(train_ds)} | Val={len(val_ds)}")

    model = build_model(args.arch).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0
    best_report = None
    history = []
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        scheduler.step()
        train_loss = running_loss / max(len(train_ds), 1)

        model.eval()
        y_true, y_pred, y_scores = [], [], []
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                probs = torch.softmax(model(images), dim=-1)
                preds = probs.argmax(dim=-1)
                y_true.extend(labels.tolist())
                y_pred.extend(preds.cpu().tolist())
                y_scores.extend(probs[:, 1].cpu().tolist())

        acc = float(accuracy_score(y_true, y_pred))
        prec = float(precision_score(y_true, y_pred, zero_division=0))
        rec = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        auc = float(roc_auc_score(y_true, y_scores)) if len(set(y_true)) == 2 else 0.0

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_accuracy": round(acc * 100, 2),
                "val_f1": round(f1 * 100, 2),
            }
        )
        print(
            f"Epoch {epoch}/{args.epochs} | loss={train_loss:.4f} | "
            f"acc={acc*100:.2f}% | prec={prec*100:.2f}% | rec={rec*100:.2f}% | f1={f1*100:.2f}%"
        )

        if f1 > best_f1:
            best_f1 = f1
            cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
            tn, fp, fn, tp = [int(v) for v in cm.ravel()]
            fpr, tpr, _ = roc_curve(y_true, y_scores)
            step = max(1, len(fpr) // 40)
            roc_pts = [
                {"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)}
                for i in range(0, len(fpr), step)
            ]
            torch.save(
                {"arch": args.arch, "state_dict": model.state_dict(), "class_to_idx": train_ds.class_to_idx},
                MODEL_DIR / "custom_detector.pt",
            )
            best_report = {
                "source": "custom_training",
                "dataset_name": args.data.name,
                "model_id": f"local/{args.arch}",
                "architecture": args.arch.upper(),
                "device": str(device),
                "evaluated_at": datetime.now(timezone.utc).isoformat(),
                "elapsed_seconds": round(time.perf_counter() - t0, 2),
                "total_samples": len(y_true),
                "metrics": {
                    "accuracy": round(acc * 100, 2),
                    "precision": round(prec * 100, 2),
                    "recall": round(rec * 100, 2),
                    "f1_score": round(f1 * 100, 2),
                    "roc_auc": round(auc * 100, 2),
                },
                "confusion_matrix": {
                    "labels": list(train_ds.class_to_idx.keys()),
                    "matrix": [[tn, fp], [fn, tp]],
                    "tn": tn,
                    "fp": fp,
                    "fn": fn,
                    "tp": tp,
                },
                "roc_curve": roc_pts,
                "training_history": history,
            }

    if best_report is not None:
        (MODEL_DIR / "metrics.json").write_text(json.dumps(best_report, indent=2), encoding="utf-8")
        print(f"[train] Best model & metrics saved to {MODEL_DIR}")


if __name__ == "__main__":
    main()
