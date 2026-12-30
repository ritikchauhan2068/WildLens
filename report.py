"""Turn many records into capture events, a flat table and a Markdown report.

Camera traps take bursts of photos, so photos from the same site less than
60 seconds apart are one EVENT. An event's count is the MAX over its photos
(adding them up would count the same zebra three times).
A photo with no time cannot be matched to a burst, so it stays its own event and
the report says how many there are.
"""
from collections import Counter
from datetime import datetime

import pandas as pd

import config
from helpers import common_name


def group_into_events(records, gap_seconds=60):
    records = sorted([r for r in records if not r["empty"]], key=lambda r: (r["site"] or "", r["timestamp"] or "", r["image"]))
    events = []
    for r in records:
        t = datetime.fromisoformat(r["timestamp"]) if r["timestamp"] else None
        last = events[-1] if events else None
        same_event = (last is not None and t is not None and last["last_time"] is not None
                      and r["site"] == last["site"] and (t - last["last_time"]).total_seconds() <= gap_seconds)
        if not same_event:
            last = {"site": r["site"], "start": r["timestamp"], "images": [], "species": {}, "anomalies": [],
                    "threat_level": "none", "last_time": t}
            events.append(last)
        last["images"].append(r["image"])
        last["last_time"] = t or last["last_time"]
        for obs in r["observations"]:
            last["species"][obs["species"]] = max(last["species"].get(obs["species"], 0), obs["count"])
        for flag in r["anomalies"]:
            if (flag["type"], flag["species"]) not in {(f["type"], f["species"]) for f in last["anomalies"]}:
                last["anomalies"].append(flag)
        levels = ["none", "low", "medium", "high"]
        if levels.index(r["threat_level"]) > levels.index(last["threat_level"]):
            last["threat_level"] = r["threat_level"]
    for e in events:
        del e["last_time"]
    return events


def records_table(records):
    """One row per (image, species), easy to open in Excel or filter with pandas."""
    rows = []
    for r in records:
        base = {"image": r["image"], "site": r["site"], "timestamp": r["timestamp"], "time_of_day": r["time_of_day"],
                "empty": r["empty"], "threat_level": r["threat_level"], "n_flags": len(r["anomalies"]),
                "summary": r["summary"]}
        if not r["observations"]:
            rows.append({**base, "species": None, "count": 0, "behaviours": None, "confidence": None})
        for obs in r["observations"]:
            rows.append({**base, "species": obs["species"], "count": obs["count"],
                         "behaviours": ",".join(obs["behaviours"]), "confidence": obs["confidence"]})
    return pd.DataFrame(rows)


def markdown_report(records, title="WildLens monitoring report"):
    n_images = len(records)
    n_empty = sum(r["empty"] for r in records)
    events = group_into_events(records)
    individuals = Counter()
    for e in events:
        individuals.update(e["species"])
    alerts = [(e, f) for e in events for f in e["anomalies"] if f["severity"] == "alert"]
    warnings = [(e, f) for e in events for f in e["anomalies"] if f["severity"] == "warn"]
    threats = [e for e in events if e["threat_level"] in ("medium", "high")]
    top = ", ".join(f"{common_name(s)} ({c})" for s, c in individuals.most_common(5)) or "none"

    no_time = sum(not r["empty"] and not r["timestamp"] for r in records)

    lines = [f"# {title}", "",
             f"{n_images} images were processed; {n_empty} ({n_empty / max(n_images, 1):.0%}) were empty and filtered out. "
             f"The rest form {len(events)} capture events. Most recorded: {top}."]
    if no_time:
        lines.append(f"{no_time} photo(s) have no time, so bursts among them could not be grouped and counts may be too high.")
    threatened = [s for s in individuals if s in config.THREATENED]
    if threatened:
        lines.append("Threatened species recorded: " + ", ".join(f"{common_name(s)} ({config.THREATENED[s]})" for s in threatened) + ".")
    if threats:
        lines.append(f"**{len(threats)} event(s) show possible human threat activity.**")
    lines += ["", "## Species counts", "", "| species | individuals | events |", "|---|---|---|"]
    events_per_species = Counter(s for e in events for s in e["species"])
    lines += [f"| {common_name(s)} | {c} | {events_per_species[s]} |" for s, c in individuals.most_common()]
    lines += ["", "## Activity by time of day", ""]
    lines += [f"- {k}: {v} images" for k, v in Counter(r["time_of_day"] for r in records if not r["empty"]).most_common()]
    lines += ["", f"## Alerts ({len(alerts)})", ""] + ([f"- **{e['site']} {e['start']}**: {f['message']}" for e, f in alerts] or ["- none"])
    lines += ["", f"## Warnings ({len(warnings)})", ""] + ([f"- {e['site']} {e['start']}: {f['message']}" for e, f in warnings[:30]] or ["- none"])
    return "\n".join(lines) + "\n"
