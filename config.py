"""All settings in one place: data links, label lists and thresholds.

Every script imports this file, so to change a threshold you change it here.
Set the environment variable WILDLENS_DATA to keep data somewhere else
(for example on Google Drive in Colab).
"""
import os
from pathlib import Path

# ---------------------------------------------------------------- folders
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("WILDLENS_DATA", PROJECT_DIR / "data"))
RUNS_DIR = Path(os.environ.get("WILDLENS_RUNS", PROJECT_DIR / "runs"))
CORPUS_DIR = PROJECT_DIR / "corpus"          # knowledge documents for RAG

# ---------------------------------------------------------------- LILA download links (checked 2026-12-18)
LILA = "https://storage.googleapis.com/public-datasets-lila"
SEASON_LABELS_URL = LILA + "/snapshotserengeti-v-2-0/SnapshotSerengetiS{season:02d}.json.zip"
SPLITS_URL = LILA + "/snapshotserengeti-v-2-0/SnapshotSerengetiSplits_v0.json"
CONSENSUS_URL = LILA + "/snapshotserengeti-v-2-0/zooniverse_metadata/consensus_data.csv.zip"
SERENGETI_IMAGES_URL = LILA + "/snapshotserengeti-unzipped"
WCS_LABELS_URL = LILA + "/wcs/wcs_camera_traps.json.zip"
WCS_IMAGES_URL = LILA + "/wcs-unzipped"

# ---------------------------------------------------------------- labels
# Lion female / male / cub become one class "lion".
MERGE_SPECIES = {"lionfemale": "lion", "lionmale": "lion", "lioncub": "lion"}
# Labels that are not animal species for our classifier.
NOT_SPECIES = {"empty", "human", "fire", "cattle", "vehicle"}
TOP_K_SPECIES = 18

BEHAVIOURS = ["standing", "resting", "moving", "eating", "interacting"]
BEHAVIOUR_THRESHOLD = 0.5      # a behaviour is "on" if probability >= 0.5

COMMON_NAMES = {
    "wildebeest": "blue wildebeest", "zebra": "plains zebra", "gazellethomsons": "Thomson's gazelle",
    "gazellegrants": "Grant's gazelle", "buffalo": "African buffalo", "hartebeest": "hartebeest",
    "elephant": "African elephant", "giraffe": "giraffe", "impala": "impala", "guineafowl": "helmeted guineafowl",
    "warthog": "warthog", "otherbird": "bird (other)", "hyenaspotted": "spotted hyena",
    "hyenastriped": "striped hyena", "lion": "lion", "reedbuck": "reedbuck", "eland": "eland",
    "hippopotamus": "hippopotamus", "topi": "topi", "baboon": "olive baboon", "dikdik": "Kirk's dik-dik",
    "koribustard": "kori bustard", "cheetah": "cheetah", "leopard": "leopard", "jackal": "jackal",
    "ostrich": "ostrich", "serval": "serval", "aardvark": "aardvark", "porcupine": "porcupine",
    "mongoose": "mongoose", "waterbuck": "waterbuck", "batearedfox": "bat-eared fox",
    "secretarybird": "secretary bird", "wilddog": "African wild dog", "rhinoceros": "black rhinoceros",
}

# Threatened species (IUCN Vulnerable or worse): sightings get extra weight.
THREATENED = {
    "elephant": "Endangered (IUCN)", "lion": "Vulnerable (IUCN)", "cheetah": "Vulnerable (IUCN)",
    "leopard": "Vulnerable (IUCN)", "hippopotamus": "Vulnerable (IUCN)", "giraffe": "Vulnerable (IUCN)",
    "rhinoceros": "Critically Endangered (IUCN)", "wilddog": "Endangered (IUCN)",
}

# WCS uses scientific names; these map onto our Serengeti classes.
WCS_TO_SERENGETI = {
    "loxodonta africana": "elephant", "panthera leo": "lion", "panthera pardus": "leopard",
    "equus quagga": "zebra", "giraffa camelopardalis": "giraffe", "crocuta crocuta": "hyenaspotted",
    "hyaena hyaena": "hyenastriped", "syncerus caffer": "buffalo", "phacochoerus africanus": "warthog",
    "aepyceros melampus": "impala", "papio anubis": "baboon", "acinonyx jubatus": "cheetah",
    "connochaetes taurinus": "wildebeest", "eudorcas thomsonii": "gazellethomsons", "nanger granti": "gazellegrants",
    "tragelaphus oryx": "eland", "numida meleagris": "guineafowl", "struthio camelus": "ostrich",
    "kobus ellipsiprymnus": "waterbuck", "madoqua guentheri": "dikdik", "alcelaphus buselaphus": "hartebeest",
    "hippopotamus amphibius": "hippopotamus", "diceros bicornis": "rhinoceros", "lycaon pictus": "wilddog",
    "orycteropus afer": "aardvark",
}

# ---------------------------------------------------------------- detection thresholds
MD_MODEL = "MDV5A"                 # MegaDetector v5a
MD_CLASSES = {"1": "animal", "2": "person", "3": "vehicle"}
DETECTION_THRESHOLD = 0.2          # box confidence needed to say "something is here"
COUNT_THRESHOLD = 0.35             # stricter confidence for counting an individual
CROP_THRESHOLD = 0.3               # boxes used to make training crops
CROP_SIZE = 288                    # crop images are saved at 288x288 pixels
LOW_CONFIDENCE = 0.5               # species guesses below this are flagged for review

# ---------------------------------------------------------------- anomaly rule thresholds
RARE_AT_SITE_RATIO = 0.15          # rare if site share < 0.15 x park-wide share
MIN_SITE_EVENTS = 50               # a site needs this much history before we judge it
UNUSUAL_HOUR_RATIO = 0.2           # unusual if activity near this hour is < 1/5 of an even 24-hour spread
                                   # (tested on season-1 priors: 0.2 catches more injected cases than the old 2%
                                   #  rule for ~0.5% more false alarms; 0.25 catches more but doubles them)

# ---------------------------------------------------------------- RAG
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"   # use Qwen/Qwen2.5-0.5B-Instruct on a laptop CPU
