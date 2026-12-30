"""Answer questions about the processed records, e.g. "How many zebras were seen at night at L10?"

NLP ideas
- TOKENIZATION + STEMMING so 'zebras', 'zebra' and 'Zebra' all match.
- INTENT CLASSIFICATION (rule-based TEXT CLASSIFICATION): is it a count / where / when / list question?
- NAMED-ENTITY RECOGNITION with a dictionary (gazetteer): find SPECIES and SITE names in the question.
- INFORMATION EXTRACTION: question -> structured filter {species, site, time of day, people, ...}
- QUESTION ANSWERING: numbers come from filtering the records table (exact), never from the LLM.
  The LLM (optional) only rephrases, and its answer is rejected if a number changed.
"""
import re
from collections import Counter

import config
import rag
from report import group_into_events
from helpers import common_name

QA_PROMPT = ("You answer questions about camera-trap records for park rangers. Use ONLY the computed facts and the "
             "record excerpts. Keep every number exactly as given. Answer in 1-3 sentences and cite image IDs in brackets.")

INTENT_PATTERNS = {                       # first match wins
    "count": r"\bhow many\b|\bnumber of\b|\bcount\b",
    "where": r"\bwhich (site|camera)\b|\bwhere\b",
    "when": r"\bwhen\b|\bwhat time\b",
}
NIGHT_WORDS = {"night", "nocturn", "dark", "infrar"}      # stems
DAY_WORDS = {"daytim", "daylight", "day"}
PEOPLE_WORDS = {"peopl", "person", "human", "poacher", "poach", "intrud", "someon"}
VEHICLE_WORDS = {"vehicl", "car", "truck"}
ANOMALY_WORDS = {"unusu", "anomali", "flag", "alert", "rare", "strang", "odd"}


def stems(text):
    return set(rag.tokenize_and_stem(text))


def find_species(question_stems, species_list):
    """Dictionary-based NER: a species matches if all stems of its name (or its last word) are in the question."""
    found = []
    for species in species_list:
        name = common_name(species)
        options = [stems(name), stems(species)]
        if "(" not in name:                      # "bird (other)": don't match the word "other"
            options.append(stems(name.split()[-1]))
        if species == "hyenaspotted":
            options.append(stems("hyena"))
        if any(o and o <= question_stems for o in options):
            found.append(species)
    # "gazelle" alone matches both gazelles; "Grant's gazelle" should match only one
    if len(found) > 1 and all(s.startswith("gazelle") for s in found):
        exact = [s for s in found if stems(common_name(s).split("'")[0]) <= question_stems]
        found = exact or found
    return found


def understand_question(question, species_list, site_list):
    q_stems = stems(question)
    q_lower = question.lower()
    intent = next((name for name, pattern in INTENT_PATTERNS.items() if re.search(pattern, q_lower)), "list")
    night = bool(q_stems & NIGHT_WORDS)
    return {
        "intent": intent,
        "species": find_species(q_stems, species_list),
        "sites": [s for s in site_list if s.lower() in re.findall(r"[a-z0-9_]+", q_lower)],
        "time_of_day": "night" if night else ("day" if q_stems & DAY_WORDS else None),
        "people": bool(q_stems & PEOPLE_WORDS),
        "vehicles": bool(q_stems & VEHICLE_WORDS),
        "anomalies": bool(q_stems & ANOMALY_WORDS),
    }


def record_matches(r, f):
    if r["empty"]:
        return False
    if f["sites"] and r["site"] not in f["sites"]:
        return False
    if f["time_of_day"] == "night" and r["time_of_day"] not in ("night", "twilight"):
        return False
    if f["time_of_day"] == "day" and r["time_of_day"] != "day":
        return False
    if f["species"] and not any(o["species"] in f["species"] for o in r["observations"]):
        return False
    if f["people"] and not any(a["type"] == "human_presence" for a in r["anomalies"]):
        return False
    if f["vehicles"] and not any(a["type"] == "vehicle_presence" for a in r["anomalies"]):
        return False
    if f["anomalies"] and not any(a["severity"] != "info" for a in r["anomalies"]):
        return False
    return True


def answer_question(question, records, llm=None, max_evidence=5):
    # every species we know a name for, so "zebra" is understood even when none was seen
    species_list = sorted({o["species"] for r in records for o in r["observations"]} | set(config.COMMON_NAMES))
    site_list = sorted({r["site"] for r in records if r["site"]})
    f = understand_question(question, species_list, site_list)

    matches = [r for r in records if record_matches(r, f)]
    events = [e for e in group_into_events(records) if set(e["images"]) & {r["image"] for r in matches}]
    individuals = Counter()
    for e in events:
        for species, count in e["species"].items():
            if not f["species"] or species in f["species"]:
                individuals[species] += count
    by_site = Counter(r["site"] for r in matches)
    times = sorted(r["timestamp"] for r in matches if r["timestamp"])

    # ---- build the answer from the numbers
    what = " and ".join(common_name(s) for s in f["species"]) or (
        "people" if f["people"] else "vehicles" if f["vehicles"] else "flagged sightings" if f["anomalies"] else "animals")
    where = (" at " + ", ".join(f["sites"])) if f["sites"] else ""
    when = {"night": " at night", "day": " during the day"}.get(f["time_of_day"], "")
    if not matches:
        answer = f"No {what}{where}{when} found in the {len(records)} processed images."
    elif f["intent"] == "where":
        answer = f"{what.capitalize()}{when} were recorded most at: " + ", ".join(f"{s} ({n} images)" for s, n in by_site.most_common(3)) + "."
    elif f["intent"] == "when" and not times:
        answer = f"{what.capitalize()}{where} were recorded in {len(matches)} images, but none of them has a time."
    elif f["intent"] == "when":
        answer = f"{what.capitalize()}{where} were recorded in {len(matches)} images between {times[0]} and {times[-1]}."
    else:
        answer = f"{len(matches)} images ({len(events)} capture events) show {what}{where}{when}"
        if individuals and (f["species"] or f["intent"] == "count"):
            answer += ": " + ", ".join(f"{n} {common_name(s)}" for s, n in individuals.items()) + " in total (max per event)."
        else:
            answer += "."
        if len(times) < len(matches):       # without a time we cannot tell which photos are one burst
            answer += " Some photos have no time, so bursts could not be grouped and the total may be too high."

    evidence = sorted(matches, key=lambda r: r["timestamp"] or "")[:max_evidence]
    mode = "template"
    if llm is not None and evidence:
        excerpts = "\n".join(f"[{r['image']}] {r['summary']}" for r in evidence)
        text = rag.generate(llm, QA_PROMPT, f"QUESTION: {question}\n\nCOMPUTED FACTS: {answer}\n\nRECORD EXCERPTS:\n{excerpts}", 160)
        if all(number in text for number in re.findall(r"\d+", answer)[:4]):   # hallucination check on numbers
            answer, mode = text, "llm"
    return {"question": question, "understood": f, "answer": answer, "mode": mode,
            "evidence": [{"image": r["image"], "site": r["site"], "timestamp": r["timestamp"], "summary": r["summary"]}
                         for r in evidence]}
