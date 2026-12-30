"""STEP 3: cut every detected animal out of its photo, to train the classifier on.

Why crops? In a camera-trap photo the animal is often tiny. If the classifier
sees only the animal, it learns the animal and not the grass around it.

Rules
- only photos with exactly one labelled species (otherwise we cannot tell which box is which)
- only 'animal' boxes with confidence >= 0.3
- if volunteers counted 1 animal, keep only the most confident box
- each crop is tagged: night (infrared) or day, and partial (touches the frame edge),
  so the evaluation can check how the model does in hard conditions

    python step3_make_crops.py
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

import config
from helpers import box_touches_edge, crop_box, is_infrared, load_image, parse_time, time_of_day


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=config.DATA_DIR / "manifest.csv")
    parser.add_argument("--images", type=Path, default=config.DATA_DIR / "images")
    parser.add_argument("--detections", type=Path, default=config.DATA_DIR / "md_results.json")
    parser.add_argument("--out", type=Path, default=config.DATA_DIR / "crops")
    args = parser.parse_args()

    our_species = set((config.DATA_DIR / "species.txt").read_text().split())
    manifest = pd.read_csv(args.manifest)
    manifest = manifest[(manifest["n_species"] == 1) & manifest["species"].isin(our_species)]

    md = json.load(open(args.detections))
    boxes_per_image = {im["file"]: im.get("detections") or [] for im in md["images"]}
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for photo in tqdm(manifest.to_dict("records"), desc="crops"):
        boxes = [b for b in boxes_per_image.get(photo["file_name"], [])
                 if config.MD_CLASSES[str(b["category"])] == "animal" and b["conf"] >= config.CROP_THRESHOLD]
        if not boxes:
            continue
        boxes.sort(key=lambda b: b["conf"], reverse=True)
        if photo.get("count") == 1:
            boxes = boxes[:1]

        image = load_image(args.images / photo["file_name"])
        infrared = is_infrared(image)
        for i, box in enumerate(boxes[:5]):
            crop_name = f"{photo['image_id'].replace('/', '_')}_{i}.jpg"
            crop_box(image, box["bbox"], size=config.CROP_SIZE).save(args.out / crop_name, quality=92)
            row = {
                "crop": crop_name, "image_id": photo["image_id"], "split": photo["split"],
                "species": photo["species"], "location": photo["location"], "datetime": photo["datetime"],
                "box_confidence": box["conf"], "box_area": box["bbox"][2] * box["bbox"][3],
                "partial": box_touches_edge(box["bbox"]), "infrared": infrared,
                "time_of_day": time_of_day(parse_time(photo["datetime"]), infrared),
            }
            for behaviour in config.BEHAVIOURS:
                row[behaviour] = photo.get(behaviour)   # behaviour labels belong to the whole photo
            rows.append(row)

    crops = pd.DataFrame(rows)
    crops.to_csv(args.out / "crops.csv", index=False)
    print(f"{len(crops)} crops saved. Crops per species and split:")
    print(crops.groupby(["species", "split"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
