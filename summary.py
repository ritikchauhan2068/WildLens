"""Write the short conservation summary for one record.

NLP ideas
- NATURAL LANGUAGE GENERATION (NLG) with templates: facts -> fixed sentence patterns.
  Always correct, never invents anything.
- RAG summary: retrieve facts about the species seen, then PROMPT an LLM to write a
  cited summary (AUTOMATIC SUMMARIZATION grounded in sources).
- HALLUCINATION CHECKS: the facts sentence always comes from the template; the LLM only adds
  background from the sources. We reject its text if it has no valid [n] citation, makes a claim
  (e.g. "injured", "nocturnal", "endangered") that no source supports, or gives a different
  IUCN status from the fact sheet. Then we fall back to the extractive summary.
"""
import re
from datetime import datetime

import config
import rag
from helpers import common_name

SUMMARY_PROMPT = (
    "You add background to a wildlife camera-trap record for park rangers. The record sentence is already "
    "written; do not repeat or change it. Write 1-2 short sentences using ONLY facts stated in the numbered "
    "sources. Rules: end every sentence with the source number, like [1]. Copy the conservation status exactly "
    "as the source gives it. Do not guess anything that is not written in the sources or the record: no injury, "
    "illness, poaching, rarity or activity pattern unless a source says so. If something is flagged, you may "
    "add one action that a source recommends."
)
# Words that make a claim. If the LLM uses one, a source (or the record) must use it too.
CLAIM_WORDS = ["injur", "wound", "sick", "dead", "kill", "poach", "snare", "hunt", "endanger",
               "threatened", "vulnerable", "rare", "nocturnal", "diurnal", "extinct", "declin", "attack", "aggress"]
IUCN_CATEGORIES = ["critically endangered", "endangered", "vulnerable", "near threatened", "least concern"]


# ---------------------------------------------------------------- template NLG
def animals_phrase(species, count):
    """'a giraffe', '3 plains zebras', '12 blue wildebeest' (some names have no plural -s)."""
    name = common_name(species)
    if species == "unclassified animal":
        return f"{count} unclassified animal{'s' if count != 1 else ''}"
    if count == 1:
        return ("an " if name[0].lower() in "aeiou" else "a ") + name
    same_plural = ("buffalo", "eland", "impala", "topi", "wildebeest", "hartebeest", "reedbuck", "waterbuck")
    if name.endswith(same_plural):
        return f"{count} {name}"
    return f"{count} {name}es" if name.endswith("s") else f"{count} {name}s"


def join_words(items):
    """['a', 'b', 'c'] -> 'a, b and c'"""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def template_summary(record):
    when = ""
    if record["timestamp"]:
        t = datetime.fromisoformat(record["timestamp"])
        when = f" on {t:%d %b %Y} at {t:%H:%M}"
    period = {"day": "daytime", "night": "night-time", "twilight": "twilight"}.get(record["time_of_day"])
    if period and record["infrared"]:
        period += ", infrared"
    start = f"Camera {record['site'] or 'unknown'}{when}" + (f" ({period})" if period else "")

    if record["empty"]:
        return f"{start}: no animals, people or vehicles detected; frame marked empty."
    parts = []
    for obs in record["observations"]:
        text = animals_phrase(obs["species"], obs["count"])
        if obs["behaviours"]:
            text += f" ({join_words(obs['behaviours'])})"
        parts.append(text)
    sentences = [f"{start}: {join_words(parts)} recorded." if parts else f"{start}: activity detected."]

    for obs in record["observations"]:
        if obs["species"] in config.THREATENED:
            sentences.append(f"{common_name(obs['species']).capitalize()} is {config.THREATENED[obs['species']]}.")
    order = {"alert": 0, "warn": 1, "info": 2}
    important = sorted([f for f in record["anomalies"] if f["severity"] != "info"], key=lambda f: order[f["severity"]])
    if important:
        sentences.append("Flagged: " + " ".join(f["message"] for f in important[:2]))
    if record["threat_level"] == "high":
        sentences.append("Threat level HIGH: notify rangers.")
    elif record["threat_level"] == "medium":
        sentences.append("Threat level medium: review footage.")
    return " ".join(sentences)


# ---------------------------------------------------------------- RAG summary
def retrieve_for_record(index, record):
    """Fact sheet(s) for each species seen + monitoring guidance if something is flagged."""
    passages = []
    for obs in record["observations"]:
        passages += rag.search(index, f"{common_name(obs['species'])} conservation status threats behaviour", k=1,
                               only={"species": obs["species"]})
    flagged = [f for f in record["anomalies"] if f["severity"] != "info"]
    threats = [f for f in flagged if f["type"] in ("human_presence", "vehicle_presence")]
    if threats:          # people or vehicles: search the guidance notes with the flag text
        passages += rag.search(index, " ".join(f["message"] for f in threats), k=2, only={"type": "guidance"})
    elif flagged:        # an unusual animal sighting: how to interpret it
        passages += rag.search(index, "interpreting unusual sightings", k=1, only={"doc_id": "guide_unusual_sightings"})
    return passages


def keeps_the_facts(text, record):
    """Hallucination check: every species and every count from the record must still be in the text."""
    lower = text.lower()
    for obs in record["observations"]:
        if common_name(obs["species"]).split()[-1].lower().rstrip("s") not in lower:
            return False
        if obs["count"] > 1 and str(obs["count"]) not in text:
            return False
    return True


def iucn_categories(text):
    """Which IUCN categories a text mentions ('critically endangered' is not also counted as 'endangered')."""
    found, lower = set(), text.lower()
    for category in IUCN_CATEGORIES:          # longest names first
        if category in lower:
            found.add(category)
            lower = lower.replace(category, " ")
    return found


def check_llm_text(text, record, passages):
    """Returns the reason the LLM text is rejected, or None if it passes every check."""
    citations = [int(n) for n in re.findall(r"\[(\d+)\]", text)]
    if not citations:
        return "no citation"
    if not all(1 <= n <= len(passages) for n in citations):
        return "citation to a source that does not exist"
    evidence = (template_summary(record) + " " + " ".join(p["text"] for p in passages)).lower()
    for word in CLAIM_WORDS:
        if word in text.lower() and word not in evidence:
            return f"unsupported claim '{word.strip()}'"
    statuses = set()
    for p in passages:
        if p["type"] == "species":
            statuses |= iucn_categories(sentence_after("Conservation status (IUCN Red List)", p["text"]) or "")
    if not iucn_categories(text) <= statuses:
        return "conservation status differs from the fact sheet"
    return None


def sentence_after(label, text):
    """Pull the sentence after a bold label like '**Main threats:**' out of a fact sheet."""
    match = re.search(re.escape(label) + r":\*\*\s*(.+?)(?=\s\*\*[A-Z]|$)", text)
    return match.group(1).strip().rstrip(".") if match else None


def extractive_rag_summary(record, passages):
    """Without an LLM: the template plus one key sentence from each retrieved source."""
    extra = []
    flagged = any(f["severity"] != "info" for f in record["anomalies"])
    for n, p in enumerate(passages, 1):
        if p["type"] == "species":
            meaning = sentence_after("What an unusual camera-trap record may mean", p["text"]) if flagged else None
            status = sentence_after("Conservation status (IUCN Red List)", p["text"])
            if meaning:
                extra.append(f"Context for {common_name(p['species'])}: {meaning} [{n}].")
            elif status:
                extra.append(f"{common_name(p['species']).capitalize()}: IUCN {status} [{n}].")
        elif p["type"] == "guidance" and flagged:
            step = re.search(r"1\.\s*(.+?)(?=\s2\.|$)", p["text"])        # first numbered step, if any
            if step:
                extra.append(f"Suggested step: {step.group(1).strip().rstrip('.')} [{n}].")
            else:                                                            # else the first sentence
                first = p["text"].split(". ", 1)[-1].split(". ")[0]
                extra.append(f"Note: {first.strip().rstrip('.')} [{n}].")
    return " ".join([template_summary(record)] + extra[:3])


def rag_summary(record, index, llm=None):
    """Returns (summary, sources, mode). mode = 'template', 'llm' or 'extractive'."""
    if record["empty"] or not (record["observations"] or record["anomalies"]):
        return template_summary(record), [], "template"
    passages = retrieve_for_record(index, record)
    sources = [{"n": n, "doc_id": p["doc_id"], "title": p["title"], "source": p["source"]}
               for n, p in enumerate(passages, 1)]
    if llm is not None and passages:
        facts = template_summary(record)           # facts always come from the template (never invented)
        numbered = "\n".join(f"[{n}] {p['text'][:900]}" for n, p in enumerate(passages, 1))
        background = rag.generate(llm, SUMMARY_PROMPT, f"RECORD:\n{facts}\n\nSOURCES:\n{numbered}", 100)
        if check_llm_text(background, record, passages) is None:
            return f"{facts} {background}", sources, "llm"
    return extractive_rag_summary(record, passages), sources, "extractive"
