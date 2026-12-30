"""STEP 2: find animals, people and vehicles with MegaDetector.

CV idea - OBJECT DETECTION: a detector looks at a whole image and outputs
bounding boxes, each with a class (animal / person / vehicle) and a confidence
between 0 and 1. MegaDetector v5 is a YOLOv5 network that Microsoft trained on
millions of camera-trap images, so we use it as it is (no training needed).

Images where no box reaches the threshold are "empty" (about 75% of them).

    python step2_run_megadetector.py
    python step2_run_megadetector.py --manifest data/wcs/manifest.csv --images data/wcs/images --out data/wcs/md_results.json

Output: a JSON file with the boxes for every image. If Colab disconnects,
run it again: it continues from its checkpoint.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

import config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=config.DATA_DIR / "manifest.csv")
    parser.add_argument("--images", type=Path, default=config.DATA_DIR / "images")
    parser.add_argument("--out", type=Path, default=config.DATA_DIR / "md_results.json")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    # The official MegaDetector package (pip install megadetector). The model weights
    # download automatically the first time.
    from megadetector.detection.run_detector_batch import load_and_run_detector_batch, write_results_to_file

    manifest = pd.read_csv(args.manifest)
    image_paths = [str(args.images / f) for f in manifest["file_name"] if (args.images / f).exists()]
    print(f"running MegaDetector on {len(image_paths)} images")

    checkpoint = args.out.with_suffix(".checkpoint.json")
    already_done = json.load(open(checkpoint))["images"] if checkpoint.exists() else None

    results = load_and_run_detector_batch(
        config.MD_MODEL, image_paths,
        confidence_threshold=0.05,          # keep weak boxes too; we apply our own thresholds later
        checkpoint_path=str(checkpoint), checkpoint_frequency=1000, results=already_done,
        batch_size=args.batch_size, quiet=True)
    # Saved paths are relative to the image folder, e.g. "S1/B04/B04_R1/S1_B04_R1_PICT0001.JPG".
    write_results_to_file(results, str(args.out), relative_path_base=str(args.images))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
