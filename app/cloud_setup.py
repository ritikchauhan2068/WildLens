"""First-start setup, so the app also works on a computer that only has the GitHub code
(Streamlit Community Cloud, or a friend who cloned the repo).

GitHub refuses files over 100 MB and model weights do not belong in git, so they are attached to a
GitHub RELEASE instead. This file downloads whatever is missing. On the computer where the models
already are in runs/ and data/, it does nothing.
"""
import ctypes
import gc
import hashlib
import importlib.util
import io
import os
import sys
import tarfile
import zipfile
from pathlib import Path

import requests

import config

RELEASE_URL = os.environ.get("WILDLENS_RELEASE", "https://github.com/divyanshis654/wildlens/releases/download/v1.0")
RELEASE_FILES = {                       # file name in the release -> where the app expects it
    "resnet50.pt": config.RUNS_DIR / "resnet50" / "best.pt",
    "vit_small.pt": config.RUNS_DIR / "vit_small" / "best.pt",
    "efficientnet_b0.pt": config.RUNS_DIR / "efficientnet_b0" / "best.pt",
    "priors.json": config.DATA_DIR / "priors.json",
}

# Streamlit Community Cloud always puts the repo in /mount/src. There we hide the settings that need
# more memory than the free plan has (the LLM) and the boxes where a visitor could type file paths.
ON_CLOUD = str(config.PROJECT_DIR).startswith("/mount/src") or os.environ.get("WILDLENS_CLOUD") == "1"

# MegaDetector must be installed without its dependency list (see requirements.txt), and Streamlit Cloud
# cannot do that. Both packages are plain Python, so we unpack them ourselves and check the SHA-256.
PYPI = "https://files.pythonhosted.org/packages"
PACKAGES = {
    "megadetector": (f"{PYPI}/89/ad/aaf572bbe901ee2c5d38428077c059af709a10d9084ed057ca732fe4654f/megadetector-10.0.29-py3-none-any.whl",
                     "1dd6c6d31f9ba79b22f06e5d07db6567a5e84de14cb7a77801410a4af4b4c91f"),
    "yolov5": (f"{PYPI}/96/30/75569405437893eaa6ca177f2b8493d6d54318a62b45cf693463e51ef572/ultralytics-yolov5-0.1.1.tar.gz",
               "d9dfa1defd3388fcae4b7262b829a41cdc6d50b2842ca89f005de8d9f89b36fd"),
}
PACKAGE_DIR = Path.home() / ".cache" / "wildlens" / "packages"


def download_release_files():
    """Download the missing weights and priors. Returns the names that could not be downloaded."""
    failed = []
    for name, target in RELEASE_FILES.items():
        if target.exists():
            continue
        part = target.with_suffix(".part")          # renamed only when complete, so never half a file
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            with requests.get(f"{RELEASE_URL}/{name}", stream=True, timeout=60) as r:
                r.raise_for_status()
                with open(part, "wb") as f:
                    for block in r.iter_content(1 << 20):
                        f.write(block)
            part.replace(target)
        except (requests.RequestException, OSError) as error:
            print(f"Could not download {name}: {error}")
            part.unlink(missing_ok=True)
            failed.append(name)
    return failed


def add_megadetector():
    """Make `import megadetector` and `import yolov5` work if pip did not install them."""
    for name, (url, sha256) in PACKAGES.items():
        if importlib.util.find_spec(name):
            continue
        folder = PACKAGE_DIR / name
        if not folder.exists():
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            if hashlib.sha256(r.content).hexdigest() != sha256:
                raise RuntimeError(f"{name}: the downloaded file is not the expected one")
            temporary = PACKAGE_DIR / f"{name}.part"
            if url.endswith(".whl"):
                zipfile.ZipFile(io.BytesIO(r.content)).extractall(temporary)
            else:
                tarfile.open(fileobj=io.BytesIO(r.content)).extractall(temporary, filter="data")
            temporary.rename(folder)
        inner = next(folder.glob(f"**/{name}/__init__.py")).parents[1]    # the folder that holds the package
        sys.path.append(str(inner))
        importlib.invalidate_caches()


def build_rag_index():
    """The corpus is in the repo, so the search index can be built here in a few seconds."""
    folder = config.DATA_DIR / "rag_index"
    if not (folder / "passages.json").exists():
        import rag
        rag.save_index(rag.build_index(rag.load_corpus()), folder)


def free_memory():
    """Give unused memory back to the system. Loading MegaDetector needs ~550 MB that Linux otherwise
    keeps reserved for Python, and the free Streamlit server only has about 2.7 GB."""
    gc.collect()
    if sys.platform == "linux":
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):
            pass


def prepare():
    failed = download_release_files()
    add_megadetector()
    build_rag_index()
    return failed
