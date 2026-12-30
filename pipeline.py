"""The full pipeline for ONE image -> one ecological record (a Python dict, saved as JSON).

    image
      1. MegaDetector finds boxes (animal / person / vehicle)  -> none? the image is empty
      2. each animal box is cropped and classified: species + behaviour
      3. count = number of confident boxes per species
      4. anomaly rules compare the sighting with what is normal (priors)
      5. a summary is written (template or RAG)

Example:
    models = load_models("runs/resnet50/best.pt", "data/priors.json", "data/rag_index")
    record = process_image("photo.jpg", models, site="L10", timestamp="2012-03-04 02:13:00")
"""
import uuid
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import config
import rag
from anomaly_rules import find_anomalies, load_priors, threat_level
from step4_train_classifier import load_trained_model, test_transforms
from summary import rag_summary, template_summary
from helpers import (box_touches_edge, common_name, crop_box, is_infrared, load_image, parse_time, read_photo_time,
                   sharpness, time_of_day)

BLURRY_BELOW = 100     # Laplacian variance under this = blurry (sharp Serengeti photos score 240-2600)


def load_models(checkpoint=None, priors=None, rag_index=None, llm_name=None, use_megadetector=True):
    """Load everything once. Any part can be None (the pipeline then skips it)."""
    models = {"detector": None, "classifier": None, "priors": None, "rag_index": None, "llm": None}
    if use_megadetector:
        from megadetector.detection.run_detector import load_detector
        models["detector"] = load_detector(config.MD_MODEL, force_cpu=not torch.cuda.is_available())
    if checkpoint and Path(checkpoint).exists():
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, info = load_trained_model(checkpoint, device)
        models["classifier"] = {"model": model, "info": info, "device": device,
                                "transform": test_transforms(info["img_size"])}
    if priors and Path(priors).exists():
        models["priors"] = load_priors(priors)
    if rag_index and Path(rag_index, "passages.json").exists():
        models["rag_index"] = rag.load_index(rag_index)
        if llm_name:
            models["llm"] = rag.load_llm(llm_name)
    return models


# ---------------------------------------------------------------- step 1: detection
def detect(detector, image):
    """Run MegaDetector on one image. Returns [{"category", "confidence", "box"}]."""
    result = detector.generate_detections_one_image(image, detection_threshold=config.DETECTION_THRESHOLD)
    return [{"category": config.MD_CLASSES[str(d["category"])], "confidence": float(d["conf"]),
             "box": [float(v) for v in d["bbox"]]} for d in result["detections"]]


# ---------------------------------------------------------------- step 2: classification
def classify(classifier, crops):
    """Species + behaviour for each crop.
    TEST-TIME AUGMENTATION: we also classify the mirror image and average the two answers."""
    model, species_list = classifier["model"], classifier["info"]["species"]
    batch = torch.stack([classifier["transform"](c) for c in crops]).to(classifier["device"])
    with torch.no_grad():
        species_logits, behaviour_logits = model(batch)
        flipped_species, flipped_behaviour = model(torch.flip(batch, dims=[3]))
        species_probs = torch.softmax((species_logits + flipped_species) / 2, dim=1).cpu()      # softmax: sums to 1
        behaviour_probs = torch.sigmoid((behaviour_logits + flipped_behaviour) / 2).cpu()        # sigmoid: each 0..1
    results = []
    for i in range(len(crops)):
        best = int(species_probs[i].argmax())
        results.append({"species": species_list[best], "species_confidence": round(float(species_probs[i, best]), 4),
                        "behaviours": {b: round(float(behaviour_probs[i, j]), 3) for j, b in enumerate(config.BEHAVIOURS)}})
    return results


# ---------------------------------------------------------------- step 3: counting + behaviour per species
def summarise_animals(animal_detections):
    """Group the animal boxes by species. Count = boxes above the counting threshold."""
    observations = []
    for species in sorted({d["species"] for d in animal_detections}):
        boxes = [d for d in animal_detections if d["species"] == species]
        count = max(1, sum(d["confidence"] >= config.COUNT_THRESHOLD for d in boxes))
        behaviour_scores, behaviours, confidence = {}, [], None
        if boxes[0].get("behaviours"):
            # average each behaviour's probability over the boxes; keep those >= 0.5 (or the top one)
            behaviour_scores = {b: round(sum(d["behaviours"][b] for d in boxes) / len(boxes), 3) for b in config.BEHAVIOURS}
            behaviours = [b for b in config.BEHAVIOURS if behaviour_scores[b] >= config.BEHAVIOUR_THRESHOLD]
            behaviours = behaviours or [max(behaviour_scores, key=behaviour_scores.get)]
            confidence = round(sum(d["species_confidence"] for d in boxes) / len(boxes), 4)
        observations.append({"species": species, "common_name": common_name(species), "count": count,
                             "behaviours": behaviours, "behaviour_scores": behaviour_scores, "confidence": confidence,
                             "threatened": config.THREATENED.get(species)})
    return sorted(observations, key=lambda o: -o["count"])


# ---------------------------------------------------------------- the whole pipeline
def process_image(image, models, site=None, timestamp=None, name=None, detections=None):
    """image: a file path or a PIL image. detections: pass precomputed MegaDetector boxes to skip step 1."""
    if isinstance(image, Image.Image):
        picture, name = image.convert("RGB"), name or "upload"
    else:
        picture, name = load_image(image), name or str(image)
    photo_time = parse_time(timestamp) or read_photo_time(image)    # no time given: use the photo's own EXIF time
    infrared = is_infrared(picture)
    period = time_of_day(photo_time, infrared)
    if photo_time is None and not infrared:  # no clock: a mostly dark colour photo = flash at night
        if np.asarray(picture.convert('L').resize((64, 48))).mean() < 70:
            period = 'night'

    # 1. detection
    if detections is None:
        detections = detect(models["detector"], picture)
    detections = [dict(d) for d in detections if d["confidence"] >= config.DETECTION_THRESHOLD]
    for d in detections:
        d["partial"] = box_touches_edge(d["box"])

    # 2. classification of each animal box (same 288x288 crops as in training, step 3)
    animals = [d for d in detections if d["category"] == "animal"]
    if animals and models["classifier"]:
        predictions = classify(models["classifier"], [crop_box(picture, d["box"], size=config.CROP_SIZE) for d in animals])
        for d, p in zip(animals, predictions):
            d.update(p)
    else:
        for d in animals:
            d["species"] = "unclassified animal"

    # 3. counting, 4. anomalies
    observations = summarise_animals(animals)
    anomalies = find_anomalies(observations, detections, site, photo_time, period, models["priors"])

    record = {
        "record_id": uuid.uuid4().hex[:12],
        "image": name,
        "site": site,
        "timestamp": photo_time.isoformat(sep=" ") if photo_time else None,
        "time_of_day": period,
        "infrared": infrared,
        "image_quality": "blurry" if sharpness(picture) < BLURRY_BELOW else "sharp",
        "empty": len(detections) == 0,
        "detections": detections,
        "observations": observations,
        "anomalies": anomalies,
        "threat_level": threat_level(anomalies),
    }
    # 5. summary
    if models["rag_index"] is not None:
        record["summary"], record["sources"], record["summary_mode"] = rag_summary(record, models["rag_index"], models["llm"])
    else:
        record["summary"], record["sources"], record["summary_mode"] = template_summary(record), [], "template"
    return record
