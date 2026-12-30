"""STEP 1b (optional): download a small WCS test set from other countries.

WCS images come from 12 countries and other camera models. Testing on them
shows how well our Serengeti model generalises to new places.
We keep only species that match our classes (config.WCS_TO_SERENGETI).

    python step1b_download_wcs.py --per-species 100
Writes data/wcs/manifest.csv in the same format as the Serengeti manifest.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from tqdm import tqdm

import config
from helpers import download_bytes, download_file, load_image, load_json, shrink_image

WCS_DIR = config.DATA_DIR / "wcs"


def download_one_image(file_name):
    save_path = WCS_DIR / "images" / file_name
    if save_path.exists():
        return True
    try:
        image = load_image(download_bytes(f"{config.WCS_IMAGES_URL}/{file_name}"))
        save_path.parent.mkdir(parents=True, exist_ok=True)
        shrink_image(image).save(save_path, quality=90)
        return True
    except Exception as error:
        print(f"  could not download {file_name}: {error}")
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-species", type=int, default=100)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    data = load_json(download_file(config.WCS_LABELS_URL, WCS_DIR / "wcs_camera_traps.json.zip"))
    scientific_names = {c["id"]: c["name"].lower() for c in data["categories"]}
    images = pd.DataFrame(data["images"]).set_index("id")
    labels = pd.DataFrame(data["annotations"])
    labels["species"] = labels["category_id"].map(scientific_names).map(config.WCS_TO_SERENGETI)

    our_species = set((config.DATA_DIR / "species.txt").read_text().split())
    labels = labels[labels["species"].isin(our_species)]
    species_per_image = labels.groupby("image_id")["species"].nunique()
    labels = labels[labels["image_id"].isin(species_per_image[species_per_image == 1].index)]
    labels = labels.drop_duplicates("image_id")
    labels = labels.groupby("species", group_keys=False).apply(
        lambda g: g.sample(min(len(g), args.per_species), random_state=0))

    info = images.loc[labels["image_id"]]
    manifest = pd.DataFrame({
        "image_id": labels["image_id"].values,
        "file_name": info["file_name"].values,
        "seq_id": info["seq_id"].values,
        "location": ("wcs_" + info["country_code"].astype(str) + "_" + info["location"].astype(str)).values,
        "datetime": info["datetime"].astype(str).str[:19].values,
        "species": labels["species"].values,
        "n_species": 1,
        "count": labels["count"].values,
        "split": "test",
        "dataset": "wcs",
    })
    with ThreadPoolExecutor(args.workers) as pool:
        ok = list(tqdm(pool.map(download_one_image, manifest["file_name"]), total=len(manifest)))
    manifest = manifest[ok]
    manifest.to_csv(WCS_DIR / "manifest.csv", index=False)
    print(manifest["species"].value_counts())


if __name__ == "__main__":
    main()
