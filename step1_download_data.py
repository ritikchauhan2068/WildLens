"""STEP 1: download a small labelled slice of Snapshot Serengeti.

The full dataset is about 5.6 TB, so we never download it all. This script:
  1. downloads the label files (one JSON per season, a few hundred MB),
  2. turns them into one table with one row per image,
  3. saves "priors": what is normal at each camera site (used by the anomaly rules),
  4. picks a few hundred images per species plus some empty ones,
  5. downloads only those images, made smaller (1280 px),
  6. writes data/manifest.csv (the list of our images and their labels).

Small first run (~6k images):
    python step1_download_data.py --seasons 1 2 --per-species 300 --val-per-species 60 --empty 600
Big run on PARAM Shavak (~65k images, ~6 GB at 800 px): see slurm/wildlens_full.sbatch
"""
import argparse
import json
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from tqdm import tqdm

import config
from helpers import clean_species_name, download_bytes, download_file, load_image, load_json, parse_count, shrink_image

BEHAVIOURS_IN_JSON = ["standing", "resting", "moving", "interacting"]   # "eating" comes from another file


def load_season_labels(season):
    """Return one row per (image, species) label for one season."""
    url = config.SEASON_LABELS_URL.format(season=season)
    path = download_file(url, config.DATA_DIR / "meta" / url.split("/")[-1])
    print(f"reading labels for season {season} ...")
    data = load_json(path)   # COCO Camera Traps format: images, annotations, categories

    category_names = {c["id"]: c["name"] for c in data["categories"]}
    images = pd.DataFrame(data["images"])[["id", "file_name", "seq_id", "location", "datetime", "corrupt"]]
    rows = []
    for label in data["annotations"]:
        row = {"id": label["image_id"],
               "species": clean_species_name(category_names[label["category_id"]]),
               "count_text": label.get("count"),
               "capture_id": label.get("subject_id")}
        for behaviour in BEHAVIOURS_IN_JSON:
            row[behaviour] = label.get(behaviour)   # fraction of volunteers who ticked it
        rows.append(row)
    labels = pd.DataFrame(rows).merge(images, on="id")
    labels = labels[labels["corrupt"] != True]
    return labels.drop(columns="corrupt")


def add_eating_votes(labels):
    """The 'eating' behaviour is only in the Zooniverse consensus table, so we join it in."""
    path = download_file(config.CONSENSUS_URL, config.DATA_DIR / "meta" / "consensus_data.csv.zip")
    consensus = pd.read_csv(path, usecols=["CaptureEventID", "Species", "Eating"])
    consensus["species"] = consensus["Species"].map(clean_species_name)
    consensus = consensus.groupby(["CaptureEventID", "species"], as_index=False)["Eating"].mean()
    consensus.columns = ["capture_id", "species", "eating"]
    return labels.merge(consensus, on=["capture_id", "species"], how="left")


def build_priors(labels):
    """Learn what is normal from every labelled event (not just the images we download).
    A burst of 3 photos is one event, so we count each sequence once."""
    events = labels.drop_duplicates(["seq_id", "species"]).copy()
    events = events[events["species"] != "empty"]
    events["hour"] = pd.to_datetime(events["datetime"], errors="coerce").dt.hour
    events["count"] = events["count_text"].map(parse_count)
    animals = events[~events["species"].isin(config.NOT_SPECIES)]
    total_events = events["seq_id"].nunique()

    priors = {
        "species_share": (animals["species"].value_counts() / total_events).round(6).to_dict(),
        "site_events": events.groupby("location")["seq_id"].nunique().to_dict(),
        "site_species": {site: group["species"].value_counts().to_dict()
                         for site, group in animals.groupby("location")},
        "species_hours": {sp: np.bincount(group["hour"].dropna().astype(int), minlength=24).tolist()
                          for sp, group in animals.groupby("species")},
        "species_count_p99": animals.dropna(subset=["count"]).groupby("species")["count"].quantile(0.99).to_dict(),
    }
    humans = events[events["species"] == "human"].groupby("location")["seq_id"].nunique()
    priors["site_human_share"] = (humans / pd.Series(priors["site_events"])).fillna(0).round(4).to_dict()
    return priors


def one_row_per_image(labels):
    """Images with two species get species='multiple' (we skip them for training)."""
    labels = labels.copy()
    labels["count"] = labels["count_text"].map(parse_count)
    animals = labels[labels["species"] != "empty"]
    species_per_image = animals.groupby("id")["species"].agg(lambda s: "|".join(sorted(set(s))))

    images = labels.drop_duplicates("id").set_index("id")[["file_name", "seq_id", "location", "datetime"]]
    images["species_list"] = species_per_image.reindex(images.index).fillna("empty")
    images["n_species"] = images["species_list"].map(lambda s: 0 if s == "empty" else len(s.split("|")))
    images["species"] = images["species_list"].where(images["n_species"] <= 1, "multiple")

    single = animals.drop_duplicates("id").set_index("id")
    for column in ["count"] + config.BEHAVIOURS:
        images[column] = single[column].reindex(images.index)
    images.loc[images["n_species"] != 1, ["count"] + config.BEHAVIOURS] = np.nan
    return images.reset_index().rename(columns={"id": "image_id"})


def choose_split(site, val_sites, train_sites):
    """Split by camera SITE, not by image, so validation cameras are never seen in training."""
    if site in val_sites:
        return "val"
    if site in train_sites:
        return "train"
    return "val" if zlib.crc32(site.encode()) % 100 < 15 else "train"   # sites outside the official split


def sample_images(images, species_list, per_species, val_per_species, n_empty, seed=0):
    """Pick up to N capture sequences per species (one frame each) plus empty frames."""
    rng = np.random.default_rng(seed)
    picked = []
    for species in species_list:
        for split, n in [("train", per_species), ("val", val_per_species)]:
            pool = images[(images["species"] == species) & (images["split"] == split)]
            sequences = pool["seq_id"].unique()
            chosen = rng.choice(sequences, size=min(n, len(sequences)), replace=False)
            picked.append(pool[pool["seq_id"].isin(chosen)].groupby("seq_id").head(1))
    # Empty frames, for testing the empty filter. (Photos of people were removed from
    # LILA's public copy for privacy, so we cannot download any "human" images.)
    for split in ["train", "val"]:
        empty = images[(images["species"] == "empty") & (images["split"] == split)]
        picked.append(empty.sample(min(n_empty // 2, len(empty)), random_state=seed))
    return pd.concat(picked).drop_duplicates("image_id").reset_index(drop=True)


def download_one_image(file_name, long_side=1280):
    save_path = config.DATA_DIR / "images" / file_name
    if save_path.exists():
        return True
    try:
        image = load_image(download_bytes(f"{config.SERENGETI_IMAGES_URL}/{file_name}"))
        save_path.parent.mkdir(parents=True, exist_ok=True)
        shrink_image(image, long_side).save(save_path, quality=90)
        return True
    except Exception as error:
        print(f"  could not download {file_name}: {error}")
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seasons", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--top-k", type=int, default=config.TOP_K_SPECIES)
    parser.add_argument("--per-species", type=int, default=300, help="training sequences per species")
    parser.add_argument("--val-per-species", type=int, default=60)
    parser.add_argument("--empty", type=int, default=600)
    parser.add_argument("--workers", type=int, default=32, help="parallel downloads")
    parser.add_argument("--image-size", type=int, default=1280, help="longer side in pixels (800 saves disk)")
    args = parser.parse_args()

    # 1-2. labels -> one table
    labels = pd.concat([load_season_labels(s) for s in args.seasons], ignore_index=True)
    labels = add_eating_votes(labels)

    # 3. priors (what is normal) for the anomaly rules
    priors = build_priors(labels)
    with open(config.DATA_DIR / "priors.json", "w") as f:
        json.dump(priors, f, default=lambda x: x.item())   # .item() turns numpy numbers into plain numbers
    print(f"saved priors for {len(priors['site_events'])} camera sites")

    images = one_row_per_image(labels)
    splits = load_json(download_file(config.SPLITS_URL, config.DATA_DIR / "meta" / "splits.json"))["splits"]
    images["split"] = images["location"].map(lambda s: choose_split(s, set(splits["val"]), set(splits["train"])))

    # 4. the most common species, then sample
    single = images[images["n_species"] == 1]
    counts = single.groupby("species")["seq_id"].nunique().drop(list(config.NOT_SPECIES), errors="ignore")
    species_list = counts.sort_values(ascending=False).head(args.top_k).index.tolist()
    print("species:", ", ".join(species_list))
    manifest = sample_images(images, species_list, args.per_species, args.val_per_species, args.empty)

    # 5. download images in parallel threads
    with ThreadPoolExecutor(args.workers) as pool:
        ok = list(tqdm(pool.map(lambda f: download_one_image(f, args.image_size), manifest["file_name"]), total=len(manifest), desc="images"))
    manifest = manifest[ok]

    # 6. save
    manifest["dataset"] = "serengeti"
    manifest.to_csv(config.DATA_DIR / "manifest.csv", index=False)
    (config.DATA_DIR / "species.txt").write_text("\n".join(species_list) + "\n")
    print(f"\n{len(manifest)} images saved. Images per species and split:")
    print(manifest.groupby(["species", "split"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
