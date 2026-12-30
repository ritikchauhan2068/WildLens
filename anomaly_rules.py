"""Rules that flag unusual sightings, using the priors saved in step 1.

Each flag is a dict: {"type", "severity", "species", "message"}
severity: "info" (worth noting) < "warn" (please review) < "alert" (act on it)

The rules are simple statistics (probabilities from past counts):
  species_not_seen_at_site   this camera has never recorded this species
  rare_at_site               P(species | this site) is much lower than P(species) park-wide
  unusual_time               the species is rarely seen within an hour of this time
  unusual_group_size         more animals than in 99% of past sightings
  human_presence             MegaDetector found a person (possible poacher)
  vehicle_presence           MegaDetector found a vehicle
  needs_review               the classifier was not confident
"""
import json

import config
from helpers import common_name


def load_priors(path):
    return json.load(open(path))


def check_site(species, site, priors):
    site_events = priors["site_events"].get(site, 0)
    if site_events < config.MIN_SITE_EVENTS:      # not enough history to judge this camera
        return []
    seen_here = priors["site_species"].get(site, {}).get(species, 0)
    share_here = seen_here / site_events
    share_park = priors["species_share"].get(species, 0)
    threatened = species in config.THREATENED
    name = common_name(species).capitalize()

    if seen_here == 0:
        return [{"type": "species_not_seen_at_site", "severity": "alert" if threatened else "warn", "species": species,
                 "message": f"{name} has never been recorded at site {site} ({site_events} past events)."}]
    if share_here < config.RARE_AT_SITE_RATIO * share_park:
        return [{"type": "rare_at_site", "severity": "warn" if threatened else "info", "species": species,
                 "message": f"{name} is rare at site {site}: {share_here:.1%} of events here vs {share_park:.1%} park-wide."}]
    return []


def check_hour(species, photo_time, priors):
    hours = priors["species_hours"].get(species)      # 24 numbers: sightings in each hour of the day
    if photo_time is None or not hours or sum(hours) < 30:
        return []
    h = photo_time.hour
    near_this_hour = hours[(h - 1) % 24] + hours[h] + hours[(h + 1) % 24]   # a 3-hour window around the photo
    share = near_this_hour / sum(hours)
    # If the species were active evenly around the clock, a 3-hour window would hold 3/24 = 12.5% of
    # sightings. We call the hour unusual if it holds less than a fifth of that (2.5%).
    # (Species active at all hours, like zebra and spotted hyena, have no unusual hour.)
    if share >= config.UNUSUAL_HOUR_RATIO * 3 / 24:
        return []
    day_share = sum(hours[7:18]) / sum(hours)
    habit = "mostly diurnal" if day_share > 0.6 else "mostly nocturnal" if day_share < 0.3 else "active at varied hours"
    return [{"type": "unusual_time", "severity": "warn", "species": species,
             "message": f"{common_name(species).capitalize()} seen around {photo_time:%H:%M}; it is {habit} and only "
                        f"{share:.1%} of its sightings are near this hour."}]


def check_group_size(species, count, priors):
    p99 = priors["species_count_p99"].get(species)
    if p99 is None or count <= max(p99, 1):
        return []
    return [{"type": "unusual_group_size", "severity": "info", "species": species,
             "message": f"Group of {count} {common_name(species)} is larger than 99% of past sightings."}]


def check_people_and_vehicles(detections, site, period, priors):
    flags = []
    people = [d for d in detections if d["category"] == "person" and d["confidence"] >= config.COUNT_THRESHOLD]
    vehicles = [d for d in detections if d["category"] == "vehicle" and d["confidence"] >= config.COUNT_THRESHOLD]
    at_night = period in ("night", "twilight")
    if people:
        human_share = priors.get("site_human_share", {}).get(site) if priors else None
        quiet_site = human_share is not None and human_share < 0.01
        reasons = (["at night"] if at_night else []) + ([f"at a site where people appear in {human_share:.1%} of events"]
                                                         if quiet_site else [])
        flags.append({"type": "human_presence", "severity": "alert" if (at_night or quiet_site) else "warn",
                      "species": None,
                      "message": f"{len(people)} person(s) detected" + (" " + " and ".join(reasons) if reasons else "") +
                                 ". Possible poaching; check against ranger and research schedules."})
    if vehicles:
        flags.append({"type": "vehicle_presence", "severity": "alert" if at_night else "warn", "species": None,
                      "message": f"Vehicle detected{' at night' if at_night else ''}; check it is an authorised patrol or tour."})
    return flags


def find_anomalies(observations, detections, site, photo_time, period, priors):
    """Run every rule. observations = [{"species", "count", "confidence"}, ...]"""
    flags = []
    for obs in observations:
        species = obs["species"]
        if species == "unclassified animal":
            continue
        if priors:
            flags += check_site(species, site, priors)
            flags += check_hour(species, photo_time, priors)
            flags += check_group_size(species, obs["count"], priors)
        if obs.get("confidence") is not None and obs["confidence"] < config.LOW_CONFIDENCE:
            flags.append({"type": "needs_review", "severity": "info", "species": species,
                          "message": f"Low confidence ({obs['confidence']:.0%}) for {common_name(species)}; please verify."})
    flags += check_people_and_vehicles(detections, site, period, priors)
    return flags


def threat_level(flags):
    """People and vehicles decide the threat level; other warnings make it 'low'."""
    threat_severities = {f["severity"] for f in flags if f["type"] in ("human_presence", "vehicle_presence")}
    if "alert" in threat_severities:
        return "high"
    if "warn" in threat_severities:
        return "medium"
    if any(f["severity"] in ("warn", "alert") for f in flags):
        return "low"
    return "none"
