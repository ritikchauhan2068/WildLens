"""Compare the trained classifiers side by side (for the report).

Reads runs/<model>/eval_val/metrics.json (from evaluate_classifier.py) and
runs/<model>/history.csv (from training) for every model trained so far.

    python compare_models.py

Writes runs/model_comparison.csv and prints the table.
"""
import json

import pandas as pd

import config


def condition_accuracy(metrics, condition, value):
    """Accuracy on one hard condition, e.g. ('infrared', 'True')."""
    for row in metrics.get("conditions", []):
        if row["condition"] == condition and row["value"] == value:
            return row["accuracy"]
    return None


def main():
    rows = []
    for metrics_file in sorted(config.RUNS_DIR.glob("*/eval_val/metrics.json")):
        model_dir = metrics_file.parent.parent
        metrics = json.loads(metrics_file.read_text())
        history_file = model_dir / "history.csv"
        history = pd.read_csv(history_file) if history_file.exists() else None
        rows.append({
            "model": model_dir.name,
            "accuracy": metrics["accuracy"],
            "top3_accuracy": metrics["top3_accuracy"],
            "macro_f1": metrics["macro_f1"],
            "behaviour_f1": metrics.get("behaviour_macro_f1"),
            "night_acc": condition_accuracy(metrics, "time_of_day", "night"),
            "infrared_acc": condition_accuracy(metrics, "infrared", "True"),
            "small_box_acc": condition_accuracy(metrics, "box_size", "small"),
            "best_epoch": int(history["val_macro_f1"].idxmax()) + 1 if history is not None else None,
            "sec_per_epoch": round(history["seconds"].mean()) if history is not None else None,
        })
    table = pd.DataFrame(rows).round(3)
    table.to_csv(config.RUNS_DIR / "model_comparison.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
