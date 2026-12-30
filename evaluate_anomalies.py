"""Test the anomaly rules by INJECTING fake anomalies into real sightings.

There is no ground truth for "unusual", so we make some. For real labelled events:
  normal       unchanged                                -> rules should stay quiet  (false-alarm rate)
  wrong_site   moved to the site where it is rarest     -> site rule should fire
  wrong_hour   moved to its least active hour           -> time rule should fire
  big_group    count set to 3 x its 99th percentile     -> group rule should fire

FAIR TEST: the priors were counted from every labelled event, including the ones we test on
here. So we first subtract the test events from the counts (HOLD-OUT). Otherwise a sighting
could never be "new" at its site, because it had already been counted there.
(The 99th-percentile group size cannot be subtracted, so that one number still includes them.)

    python evaluate_anomalies.py --split val
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

import config
from anomaly_rules import find_anomalies, load_priors
from helpers import parse_time

ECOLOGY_RULES = {"species_not_seen_at_site", "rare_at_site", "unusual_time", "unusual_group_size"}
EXPECTED = {"wrong_site": {"species_not_seen_at_site", "rare_at_site"}, "wrong_hour": {"unusual_time"},
            "big_group": {"unusual_group_size"}}


def remove_events(priors, events):
    """Return the priors as they would be if these events had never been recorded."""
    priors = copy.deepcopy(priors)
    total = sum(priors["site_events"].values())
    species_total = {s: share * total for s, share in priors["species_share"].items()}
    for e in events.itertuples():
        priors["site_events"][e.location] -= 1
        priors["site_species"][e.location][e.species] -= 1
        species_total[e.species] -= 1
        time = parse_time(e.datetime)
        if time is not None:
            priors["species_hours"][e.species][time.hour] -= 1
    priors["species_share"] = {s: n / (total - len(events)) for s, n in species_total.items()}
    return priors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="val")
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--out", type=Path, default=config.RUNS_DIR / "eval_anomalies")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    priors = load_priors(config.DATA_DIR / "priors.json")
    images = pd.read_csv(config.DATA_DIR / "manifest.csv")
    events = images[(images["split"] == args.split) & (images["n_species"] == 1)].drop_duplicates("seq_id")
    events = events.sample(min(args.n, len(events)), random_state=0)
    priors = remove_events(priors, events)
    known_sites = [s for s, n in priors["site_events"].items() if n >= config.MIN_SITE_EVENTS]

    rows = []
    for e in events.itertuples():
        species = e.species
        count = int(e.count) if not pd.isna(e.count) else 1
        time = parse_time(e.datetime)
        rarest_site = min(known_sites, key=lambda s: priors["site_species"].get(s, {}).get(species, 0) / priors["site_events"][s])
        hours = np.array(priors["species_hours"].get(species, [1] * 24))
        quietest_hour = int(np.argmin(hours + np.roll(hours, 1) + np.roll(hours, -1)))
        p99 = priors["species_count_p99"].get(species, 10)
        cases = {"normal": (e.location, time, count),
                 "wrong_site": (rarest_site, time, count),
                 "wrong_hour": (e.location, time.replace(hour=quietest_hour), count),
                 "big_group": (e.location, time, int(3 * max(p99, 1)) + 1)}
        for case, (site, t, c) in cases.items():
            flags = find_anomalies([{"species": species, "count": c, "confidence": 0.99}], [], site, t, "day", priors)
            fired = {f["type"] for f in flags} & ECOLOGY_RULES
            rows.append({"case": case, "species": species, "fired": ",".join(sorted(fired)),
                         "caught": bool(fired & EXPECTED[case]) if case in EXPECTED else None,
                         "false_alarm": bool(fired) if case == "normal" else None})
    results = pd.DataFrame(rows)
    results.to_csv(args.out / "injections.csv", index=False)
    metrics = {"events": len(events), "false_alarm_rate": float(results[results.case == "normal"]["false_alarm"].mean())}
    for case in EXPECTED:
        metrics[f"caught_{case}"] = float(results[results.case == case]["caught"].mean())
    json.dump(metrics, open(args.out / "metrics.json", "w"), indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
