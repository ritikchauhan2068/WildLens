"""Evaluate the species + behaviour classifier on validation crops (or the WCS test crops).

Metrics
- accuracy, top-3 accuracy, macro-F1 and per-species precision / recall / F1
- CONFUSION MATRIX: which species get mixed up with which
- hard conditions: day vs night (infrared), whole vs partial animal, small boxes
- behaviour: precision / recall / F1 per behaviour

    python evaluate_classifier.py --checkpoint runs/resnet50/best.pt
    python evaluate_classifier.py --checkpoint runs/resnet50/best.pt --crops data/wcs/crops/crops.csv --split test
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score, precision_recall_fscore_support

import config
from step4_train_classifier import load_trained_model, test_transforms
from PIL import Image


def predict_all(model, info, crop_folder, crop_names, device, batch_size=64):
    transform = test_transforms(info["img_size"])
    species_probs, behaviour_probs = [], []
    with torch.no_grad():
        for start in range(0, len(crop_names), batch_size):
            batch = torch.stack([transform(Image.open(crop_folder / n).convert("RGB"))
                                 for n in crop_names[start:start + batch_size]]).to(device)
            s, b = model(batch)
            species_probs.append(torch.softmax(s, 1).cpu().numpy())
            behaviour_probs.append(torch.sigmoid(b).cpu().numpy())
    return np.concatenate(species_probs), np.concatenate(behaviour_probs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--crops", type=Path, default=config.DATA_DIR / "crops" / "crops.csv")
    parser.add_argument("--split", default="val")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, info = load_trained_model(args.checkpoint, device)
    species_list = info["species"]
    out = args.checkpoint.parent / f"eval_{args.split}"
    out.mkdir(exist_ok=True)

    crops = pd.read_csv(args.crops)
    crops = crops[(crops["split"] == args.split) & crops["species"].isin(species_list)].reset_index(drop=True)
    species_probs, behaviour_probs = predict_all(model, info, args.crops.parent, list(crops["crop"]), device)
    crops["predicted"] = [species_list[i] for i in species_probs.argmax(1)]
    crops["confidence"] = species_probs.max(1)
    true_idx = crops["species"].map(species_list.index).values
    top3 = np.argsort(-species_probs, axis=1)[:, :3]

    metrics = {
        "n_crops": len(crops),
        "accuracy": float((crops["species"] == crops["predicted"]).mean()),
        "top3_accuracy": float(np.mean([t in row for t, row in zip(true_idx, top3)])),
        "macro_f1": float(f1_score(crops["species"], crops["predicted"], average="macro")),
    }
    report = classification_report(crops["species"], crops["predicted"], output_dict=True, zero_division=0)
    pd.DataFrame(report).T.round(3).to_csv(out / "per_species.csv")

    labels = sorted(crops["species"].unique())
    fig, ax = plt.subplots(figsize=(0.5 * len(labels) + 3, 0.5 * len(labels) + 3))
    ConfusionMatrixDisplay.from_predictions(crops["species"], crops["predicted"], labels=labels, normalize="true",
                                            values_format=".2f", xticks_rotation=60, ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion matrix (macro-F1 {metrics['macro_f1']:.3f})")
    fig.savefig(out / "confusion_matrix.png", dpi=150, bbox_inches="tight")

    # ---- hard conditions
    crops["box_size"] = np.where(crops["box_area"] < 0.01, "small", "normal")
    conditions = []
    for column in ["time_of_day", "infrared", "partial", "box_size"]:
        for value, group in crops.groupby(column):
            if len(group) >= 20:
                conditions.append({"condition": column, "value": str(value), "n": len(group),
                                   "accuracy": round(float((group["species"] == group["predicted"]).mean()), 3),
                                   "macro_f1": round(float(f1_score(group["species"], group["predicted"], average="macro")), 3)})
    pd.DataFrame(conditions).to_csv(out / "conditions.csv", index=False)
    metrics["conditions"] = conditions

    # ---- behaviour (only crops where volunteers voted)
    votes = crops[config.BEHAVIOURS].to_numpy(dtype=float)
    voted = ~np.isnan(votes).any(axis=1)
    if voted.any():
        truth = votes[voted] >= config.BEHAVIOUR_THRESHOLD
        guess = behaviour_probs[voted] >= config.BEHAVIOUR_THRESHOLD
        p, r, f, support = precision_recall_fscore_support(truth, guess, average=None, zero_division=0)
        behaviour = pd.DataFrame({"behaviour": config.BEHAVIOURS, "precision": p, "recall": r, "f1": f,
                                  "support": support}).round(3)
        behaviour.to_csv(out / "behaviour.csv", index=False)
        metrics["behaviour_macro_f1"] = float(f.mean())

    crops.to_csv(out / "predictions.csv", index=False)
    json.dump(metrics, open(out / "metrics.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in metrics.items() if k != "conditions"}, indent=2))
    print(pd.DataFrame(conditions).to_string(index=False))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
