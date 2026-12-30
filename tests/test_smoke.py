"""Offline smoke test: checks that every script runs, not that the model is good.

    python tests/test_smoke.py        (or: python -m pytest tests/ -q)

It needs no internet and no GPU (about 1-2 minutes on a CPU). It makes a tiny
fake dataset (coloured rectangles play the "animals"), fake MegaDetector
results and priors, then runs: crops -> training (1 epoch) -> evaluations ->
RAG index -> pipeline -> question answering.
"""
import json
import os
import random
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SPECIES = ["zebra", "elephant", "giraffe"]
COLOURS = {"zebra": (40, 40, 40), "elephant": (130, 130, 130), "giraffe": (200, 150, 60)}
SITES = ["A01", "A02", "B01"]


def run(script, *args, env):
    """Run one of our scripts exactly like a student would from the terminal."""
    result = subprocess.run([sys.executable, script, *map(str, args)], cwd=ROOT, env=env,
                            capture_output=True, text=True)
    assert result.returncode == 0, f"{script} failed:\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}"
    return result.stdout


def make_fake_data(data):
    rng = random.Random(0)
    rows, md_images = [], []
    for i in range(90):
        species = "empty" if i % 6 == 0 else SPECIES[i % 3]
        site = SITES[i % 3]
        file_name = f"S1/{site}/img_{i:03d}.JPG"
        image = Image.new("RGB", (320, 240), (90 + rng.randint(-10, 10), 120, 60))
        boxes = []
        if species != "empty":
            x, y, w, h = rng.uniform(0.05, 0.5), rng.uniform(0.05, 0.5), rng.uniform(0.2, 0.4), rng.uniform(0.2, 0.4)
            ImageDraw.Draw(image).rectangle([x * 320, y * 240, (x + w) * 320, (y + h) * 240], fill=COLOURS[species])
            boxes.append({"category": "1", "conf": round(rng.uniform(0.5, 0.99), 3), "bbox": [x, y, w, h]})
        if i == 7:   # one person, to test the threat rules
            boxes.append({"category": "2", "conf": 0.9, "bbox": [0.7, 0.5, 0.1, 0.3]})
        (data / "images" / file_name).parent.mkdir(parents=True, exist_ok=True)
        image.save(data / "images" / file_name)
        md_images.append({"file": file_name, "detections": boxes})
        hour = 10 if species != "empty" else 3
        rows.append({"image_id": file_name[:-4], "file_name": file_name, "seq_id": f"seq{i}", "location": site,
                     "datetime": f"2011-0{1 + i % 9}-1{i % 9} {hour:02d}:15:00", "species_list": species,
                     "n_species": 0 if species == "empty" else 1, "species": species,
                     "count": 1.0 if species != "empty" else None, "count_text": "1" if species != "empty" else None,
                     "standing": rng.random(), "resting": rng.random() * 0.3, "moving": rng.random(),
                     "eating": rng.random(), "interacting": 0.0,
                     "split": "val" if i % 5 == 0 else "train", "dataset": "serengeti"})
    manifest = pd.DataFrame(rows)
    manifest.drop(columns="count_text").to_csv(data / "manifest.csv", index=False)
    (data / "species.txt").write_text("\n".join(SPECIES) + "\n")
    (data / "md_results.json").write_text(json.dumps(
        {"images": md_images, "detection_categories": {"1": "animal", "2": "person", "3": "vehicle"}}))

    # priors: repeat the labels 30 times so every site has enough history
    from step1_download_data import build_priors
    labels = pd.concat([manifest] * 30, ignore_index=True)
    labels["seq_id"] = labels["seq_id"] + "_" + (labels.index // len(manifest)).astype(str)
    (data / "priors.json").write_text(json.dumps(build_priors(labels), default=lambda x: x.item()))


def fake_generate(llm, system_prompt, user_prompt, max_new_tokens=180):
    """Stands in for the real LLM. For a question it repeats the computed facts; for a summary it copies
    the conservation status from source [1]. It fails if the real prompt no longer has the parts it reads."""
    if "COMPUTED FACTS:" in user_prompt:
        return user_prompt.split("COMPUTED FACTS:")[1].strip().split("\n")[0] + " [1]"
    assert "RECORD:" in user_prompt and "SOURCES:\n[1]" in user_prompt, user_prompt
    status = re.search(r"IUCN Red List\):\*\* ([A-Za-z ]+)", user_prompt.split("SOURCES:")[1]).group(1).strip()
    return f"Its conservation status is {status} [1]."


def zebra_record(**changes):
    """A small hand-made record, so the tests below do not depend on what a 1-epoch model predicts."""
    record = {"image": "a.jpg", "site": "A01", "timestamp": "2011-05-05 10:00:00", "time_of_day": "day", "infrared": False,
              "empty": False, "anomalies": [], "threat_level": "none", "summary": "",
              "observations": [{"species": "zebra", "count": 1, "behaviours": ["standing"], "confidence": 0.9}]}
    return {**record, **changes}


def test_llm_check_rejects_bad_text():
    """Good LLM text is used; every kind of bad text must be thrown away."""
    import rag
    import summary
    index = rag.build_index(rag.load_corpus(), "tfidf")
    record, real_generate = zebra_record(), rag.generate
    try:
        rag.generate = fake_generate
        text, _, mode = summary.rag_summary(record, index, llm={"name": "fake"})
        assert mode == "llm" and text.startswith(summary.template_summary(record)) and "Near Threatened [1]" in text, text
        for bad in ["Zebras live in herds.",                       # no citation
                    "Zebras live in herds [7].",                   # source 7 does not exist
                    "This zebra was killed by an attack [1].",     # claim that no source makes
                    "The plains zebra is Endangered [1]."]:        # wrong conservation status
            rag.generate = lambda *args, bad=bad: bad
            text, _, mode = summary.rag_summary(record, index, llm={"name": "fake"})
            assert mode == "extractive" and bad not in text, (bad, text)
    finally:
        rag.generate = real_generate


def test_photo_time_and_edge_crops(tmp_path=None):
    """An uploaded (already open) photo keeps its EXIF time, and edge animals get the same crop as in training."""
    import io
    import config
    import pipeline
    from helpers import load_image
    exif = Image.Exif()
    exif.get_ifd(0x8769)[36867] = "2011:05:05 02:13:00"      # DateTimeOriginal
    exif[0x0112] = 6                                          # rotated, like a phone photo
    file = io.BytesIO()
    Image.new("RGB", (320, 240), (90, 120, 60)).save(file, "JPEG", exif=exif)
    models = {"detector": None, "classifier": {}, "priors": None, "rag_index": None, "llm": None}
    sizes, real_classify = [], pipeline.classify

    def fake_classify(classifier, crops):
        sizes.extend(c.size for c in crops)
        return [{"species": "zebra", "species_confidence": 0.9, "behaviours": dict.fromkeys(config.BEHAVIOURS, 0.1)} for _ in crops]
    try:
        pipeline.classify = fake_classify
        models["classifier"] = {"fake": True}
        edge_box = [{"category": "animal", "confidence": 0.9, "box": [0.0, 0.1, 0.2, 0.8]}]
        for upload in (load_image(file.getvalue()), Image.open(io.BytesIO(file.getvalue()))):
            record = pipeline.process_image(upload, models, detections=edge_box)
            assert record["timestamp"] == "2011-05-05 02:13:00" and record["time_of_day"] == "night", record
    finally:
        pipeline.classify = real_classify
    assert set(sizes) == {(config.CROP_SIZE, config.CROP_SIZE)}, sizes


def test_records_without_time():
    """'When' questions must not crash, bursts need times, and missing times are reported."""
    from question_answering import answer_question
    from report import group_into_events, markdown_report
    timed = [zebra_record(image=f"{i}.jpg", timestamp=f"2011-05-05 10:00:0{i}") for i in range(3)]
    untimed = [zebra_record(image=f"{i}.jpg", timestamp=None) for i in range(3)]
    assert len(group_into_events(timed)) == 1 and len(group_into_events(untimed)) == 3
    assert "none of them has a time" in answer_question("When were zebras seen?", untimed)["answer"]
    assert "2011-05-05 10:00:02" in answer_question("When were zebras seen?", timed)["answer"]
    assert "may be too high" in answer_question("How many zebras were seen?", untimed)["answer"]
    assert "may be too high" not in answer_question("How many zebras were seen?", timed)["answer"]
    assert "3 photo(s) have no time" in markdown_report(untimed) and "have no time" not in markdown_report(timed)


def test_same_file_name_in_app():
    """The app keeps two different photos that share a file name, and replaces a photo analysed twice."""
    import ast
    from types import SimpleNamespace
    code = ast.parse((ROOT / "app" / "streamlit_app.py").read_text())      # only these two functions, without starting the app
    code.body = [f for f in code.body if getattr(f, "name", "") in ("add_to_records", "photo_key")]
    state = type("State", (dict,), {})()
    app = {"st": SimpleNamespace(session_state=state)}
    exec(compile(code, "streamlit_app.py", "exec"), app)
    for photo_id in ["aaa", "bbb", "aaa", "bbb", "ccc"]:
        app["add_to_records"](zebra_record(image="PICT0001.JPG", photo_id=photo_id))
    assert [r["image"] for r in state["records"]] == ["PICT0001.JPG", "PICT0001.JPG (2)", "PICT0001.JPG (3)"]


def test_end_to_end(tmp_path=None):
    tmp = Path(tmp_path or ROOT / "data" / "_smoke")
    data, runs = tmp / "data", tmp / "runs"
    os.environ.update({"WILDLENS_DATA": str(data), "WILDLENS_RUNS": str(runs)})
    env = dict(os.environ)
    make_fake_data(data)

    # ---------- computer vision part
    run("step3_make_crops.py", env=env)
    crops = pd.read_csv(data / "crops" / "crops.csv")
    assert len(crops) > 50 and set(crops["species"]) == set(SPECIES)

    run("step4_train_classifier.py", "--model", "resnet50", "--no-pretrained", "--epochs", 1, "--batch-size", 16,
        "--workers", 0, "--img-size", 64, "--name", "smoke", env=env)
    checkpoint = runs / "smoke" / "best.pt"
    assert checkpoint.exists()

    run("evaluate_classifier.py", "--checkpoint", checkpoint, env=env)
    run("evaluate_detection.py", env=env)
    run("evaluate_anomalies.py", "--split", "train", "--n", 30, env=env)

    # ---------- NLP part: RAG index (TF-IDF, so no download is needed)
    run("step5_build_rag_index.py", "--method", "tfidf", env=env)
    import rag
    index = rag.load_index(data / "rag_index")
    assert rag.search(index, "ivory poaching elephants", 1)[0]["doc_id"] == "species_elephant"

    # ---------- the pipeline, in this process, with the precomputed boxes
    import pipeline
    import summary
    from report import markdown_report
    models = pipeline.load_models(checkpoint, data / "priors.json", data / "rag_index", use_megadetector=False)
    md = {img["file"]: img["detections"] for img in json.loads((data / "md_results.json").read_text())["images"]}
    names = {"1": "animal", "2": "person", "3": "vehicle"}
    records = []
    for f in ["S1/A01/img_000.JPG", "S1/A02/img_007.JPG", "S1/A02/img_004.JPG"]:
        boxes = [{"category": names[d["category"]], "confidence": d["conf"], "box": d["bbox"]} for d in md[f]]
        records.append(pipeline.process_image(data / "images" / f, models, site=f.split("/")[1],
                                              timestamp="2011-05-05 02:30:00", name=f, detections=boxes))
    assert records[0]["empty"] is True
    assert records[1]["threat_level"] == "high"
    assert records[2]["observations"] and records[2]["summary"]
    assert "# WildLens" in markdown_report(records)

    # LLM path, with a fake LLM so the test needs no download
    rag.generate = fake_generate
    text, sources, mode = summary.rag_summary(records[1], index, llm={"name": "fake"})
    assert sources and mode == "llm" and "[1]" in text, (text, mode)
    text, sources, mode = summary.rag_summary(records[1], index, llm=None)
    assert mode == "extractive" and "[" in text

    # ---------- whole folder + question answering + RAG evaluation
    run("run_folder.py", data / "images", "--manifest", data / "manifest.csv", "--checkpoint", checkpoint, "--detections", data / "md_results.json",
        "--rag-index", data / "rag_index", "--out", tmp / "out", env=env)
    all_records = [json.loads(line) for line in open(tmp / "out" / "records.jsonl")]
    assert len(all_records) == 90 and (tmp / "out" / "report.md").exists()

    from question_answering import answer_question
    result = answer_question("How many giraffes were seen?", all_records)
    assert result["understood"]["species"] == ["giraffe"] and result["understood"]["intent"] == "count"
    seen = [o["species"] for r in all_records for o in r["observations"]]
    top = max(set(seen), key=seen.count)          # the 1-epoch model may not predict every species
    result = answer_question(f"How many {top}s were seen?", all_records, llm={"name": "fake"})
    assert result["understood"]["species"] == [top] and result["evidence"], result
    out = run("ask.py", tmp / "out" / "records.jsonl", "Which site had the most zebras?", env=env)
    assert "zebra" in out.lower()
    out = run("evaluate_rag.py", "--records", tmp / "out" / "records.jsonl", env=env)
    assert "recall@3" in out


if __name__ == "__main__":
    test_llm_check_rejects_bad_text()
    test_photo_time_and_edge_crops()
    test_records_without_time()
    test_same_file_name_in_app()
    test_end_to_end()
    print("smoke test passed")
