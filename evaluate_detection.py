"""Evaluate MegaDetector as an EMPTY-FRAME FILTER and as an animal COUNTER. No GPU needed.

Empty filter: an image is kept if it has any box with confidence >= t.
  recall    = share of images WITH animals that are kept       (animals not lost)
  precision = share of kept images that really have animals
  workload saved = share of all images nobody needs to look at
Counting: predicted count = number of animal boxes >= t, compared with the volunteers' count.

    python evaluate_detection.py --split val
Note: labels are per burst of photos, so a few "animal" frames are really empty;
the measured recall is a slight underestimate.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config
from helpers import count_to_bin


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=config.DATA_DIR / "manifest.csv")
    parser.add_argument("--detections", type=Path, default=config.DATA_DIR / "md_results.json")
    parser.add_argument("--split", default=None)
    parser.add_argument("--out", type=Path, default=config.RUNS_DIR / "eval_detection")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    images = pd.read_csv(args.manifest)
    if args.split:
        images = images[images["split"] == args.split]
    md = json.load(open(args.detections))
    boxes = {im["file"]: im.get("detections") or [] for im in md["images"]}
    images = images[images["file_name"].isin(boxes)].copy()

    images["best_confidence"] = images["file_name"].map(lambda f: max([b["conf"] for b in boxes[f]], default=0))
    images["has_animal"] = images["species"] != "empty"

    # ---- empty filter at different thresholds
    rows = []
    for t in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        kept = images["best_confidence"] >= t
        true_positives = (kept & images["has_animal"]).sum()
        rows.append({"threshold": t,
                     "recall": true_positives / max(images["has_animal"].sum(), 1),
                     "precision": true_positives / max(kept.sum(), 1),
                     "workload_saved": (~kept).mean()})
    sweep = pd.DataFrame(rows).round(4)
    sweep.to_csv(args.out / "empty_filter.csv", index=False)

    plt.figure(figsize=(5, 4))
    plt.plot(sweep["recall"], sweep["precision"], marker="o")
    for r in sweep.itertuples():
        plt.annotate(str(r.threshold), (r.recall, r.precision), fontsize=7)
    plt.xlabel("recall (images with animals kept)")
    plt.ylabel("precision")
    plt.title("Empty-frame filter")
    plt.grid(alpha=0.3)
    plt.savefig(args.out / "empty_filter_pr_curve.png", dpi=150, bbox_inches="tight")

    # ---- counting (images with one species and a known count)
    labelled = images[(images["n_species"] == 1) & images["count"].notna()].copy()
    count_rows = []
    for t in [0.2, 0.3, 0.35, 0.4, 0.5]:
        predicted = labelled["file_name"].map(
            lambda f: sum(1 for b in boxes[f] if config.MD_CLASSES[str(b["category"])] == "animal" and b["conf"] >= t))
        small = labelled["count"] <= 10
        error = (predicted - labelled["count"])[small]
        count_rows.append({"threshold": t,
                           "exact_accuracy": (error == 0).mean(),
                           "within_1": (error.abs() <= 1).mean(),
                           "mean_abs_error": error.abs().mean(),
                           "bin_accuracy": (predicted.clip(lower=1).map(count_to_bin) == labelled["count"].map(count_to_bin)).mean()})
    counting = pd.DataFrame(count_rows).round(4)
    counting.to_csv(args.out / "counting.csv", index=False)

    print("EMPTY FILTER\n", sweep.to_string(index=False))
    print("\nCOUNTING (counts 1-10)\n", counting.to_string(index=False))
    print(f"\nsaved to {args.out}")


if __name__ == "__main__":
    main()
