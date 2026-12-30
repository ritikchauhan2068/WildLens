"""Run the full pipeline on a folder of images (for example one SD card).

    python run_folder.py data/images --manifest data/manifest.csv --checkpoint runs/resnet50/best.pt \
        --detections data/md_results.json --llm Qwen/Qwen2.5-1.5B-Instruct --limit 300 --out outputs/first_run

--manifest    take site and time from our manifest (otherwise from --site and the photo's EXIF time)
--detections  reuse MegaDetector boxes from step 2 instead of running it again
--llm         local LLM for RAG summaries (leave out for extractive RAG summaries)

Writes: records.jsonl (one JSON record per image), records.csv, events.json and report.md
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

import config
from pipeline import load_models, process_image
from report import group_into_events, markdown_report, records_table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--site", default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--priors", type=Path, default=config.DATA_DIR / "priors.json")
    parser.add_argument("--rag-index", type=Path, default=config.DATA_DIR / "rag_index")
    parser.add_argument("--llm", default=None)
    parser.add_argument("--detections", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    image_files = sorted(f for f in args.folder.rglob("*") if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if args.limit:
        image_files = image_files[:args.limit]

    site_and_time = {}
    if args.manifest:
        for row in pd.read_csv(args.manifest).itertuples():
            site_and_time[row.file_name] = (row.location, row.datetime)

    saved_boxes = None
    if args.detections:   # convert MegaDetector's file format into our format
        md = json.load(open(args.detections))
        saved_boxes = {im["file"]: [{"category": config.MD_CLASSES[str(d["category"])], "confidence": d["conf"],
                                     "box": d["bbox"]} for d in (im.get("detections") or [])] for im in md["images"]}

    models = load_models(args.checkpoint, args.priors, args.rag_index, args.llm, use_megadetector=saved_boxes is None)
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    for path in tqdm(image_files, desc="images"):
        relative = path.relative_to(args.folder).as_posix()
        site, timestamp = site_and_time.get(relative, (args.site, None))
        boxes = saved_boxes.get(relative, []) if saved_boxes is not None else None
        records.append(process_image(path, models, site=site, timestamp=timestamp, name=relative, detections=boxes))

    with open(args.out / "records.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    records_table(records).to_csv(args.out / "records.csv", index=False)
    json.dump(group_into_events(records), open(args.out / "events.json", "w"), indent=1)
    (args.out / "report.md").write_text(markdown_report(records))
    print(f"{len(records)} records saved in {args.out}")


if __name__ == "__main__":
    main()
