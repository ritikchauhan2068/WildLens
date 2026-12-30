"""Delete the full-size TRAINING photos once their crops exist (frees most of the disk).

PARAM Shavak gives us a 20 GB disk quota. After step 3 the classifier only
needs the small crops in data/crops/, so the training photos can go.
We keep the validation photos: evaluate_detection.py and run_folder.py use them.

    python free_disk_space.py            # shows what it would delete
    python free_disk_space.py --delete   # really deletes
"""
import argparse

import pandas as pd

import config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--delete", action="store_true", help="without this flag nothing is deleted")
    args = parser.parse_args()

    crops_file = config.DATA_DIR / "crops" / "crops.csv"
    if not crops_file.exists():
        raise SystemExit("No crops yet: run step3_make_crops.py first.")

    manifest = pd.read_csv(config.DATA_DIR / "manifest.csv")
    train_photos = [config.DATA_DIR / "images" / f for f in manifest.loc[manifest["split"] == "train", "file_name"]]
    train_photos = [p for p in train_photos if p.exists()]
    size_gb = sum(p.stat().st_size for p in train_photos) / 1e9
    print(f"{len(train_photos)} training photos, {size_gb:.1f} GB")

    if args.delete:
        for photo in train_photos:
            photo.unlink()
        print("deleted")
    else:
        print("nothing deleted (add --delete)")


if __name__ == "__main__":
    main()
