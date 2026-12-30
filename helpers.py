"""Small helper functions used by several scripts."""
import io
import json
import time
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageOps

import config


# ---------------------------------------------------------------- downloading
def download_bytes(url, tries=4):
    """Download a URL and return its bytes. Retries a few times if the network fails."""
    for attempt in range(tries):
        try:
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            return response.content
        except requests.RequestException:
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)        # wait 1s, 2s, 4s before trying again


def download_file(url, save_path):
    """Download a URL to a file (skipped if the file already exists)."""
    save_path = Path(save_path)
    if not save_path.exists():
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_bytes(download_bytes(url))
    return save_path


def load_json(path):
    """Read a .json file, or the .json file inside a .zip."""
    path = Path(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            json_name = [n for n in z.namelist() if n.endswith(".json")][0]
            return json.load(z.open(json_name))
    return json.load(open(path))


# ---------------------------------------------------------------- images
def load_image(path_or_bytes):
    """Open an image as RGB, rotated the right way up (phones store rotation in EXIF)."""
    if isinstance(path_or_bytes, bytes):
        path_or_bytes = io.BytesIO(path_or_bytes)
    image = Image.open(path_or_bytes)
    return ImageOps.exif_transpose(image).convert("RGB")


def shrink_image(image, long_side=1280):
    """Resize so the longer side is at most `long_side` pixels (saves disk space)."""
    scale = long_side / max(image.size)
    if scale >= 1:
        return image
    new_size = (round(image.width * scale), round(image.height * scale))
    return image.resize(new_size, Image.BILINEAR)


def read_photo_time(photo):
    """Read the time the photo was taken from its EXIF data (None if missing).
    photo: a file path, or an image that is already open (an upload in the app)."""
    try:
        image = photo if isinstance(photo, Image.Image) else Image.open(photo)
        exif = image.getexif()
        text = exif.get_ifd(0x8769).get(36867) or exif.get(306)   # DateTimeOriginal, else DateTime
        return datetime.strptime(str(text).strip(), "%Y:%m:%d %H:%M:%S")
    except Exception:
        return None


def is_infrared(image):
    """CV idea: night camera-trap photos are infrared, so they are grey: the red,
    green and blue channels are almost equal. We measure the average difference
    between channels on a small copy of the image."""
    pixels = np.asarray(image.resize((64, 48)), dtype=np.int16)
    red, green, blue = pixels[..., 0], pixels[..., 1], pixels[..., 2]
    colour_difference = (np.abs(red - green) + np.abs(green - blue)).mean() / 2
    return bool(colour_difference < 3.0)


def sharpness(image):
    """CV idea - EDGE DETECTION: the Laplacian filter responds to edges. A sharp photo has
    many strong edges (high variance); a blurry one (motion, fog, wet lens) has few."""
    import cv2
    grey = cv2.cvtColor(np.asarray(shrink_image(image, 640)), cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(grey, cv2.CV_64F).var())


def time_of_day(photo_time, infrared=None):
    """'day', 'twilight' or 'night'. The Serengeti is near the equator, so sunrise
    and sunset are close to 06:30 and 18:45 all year."""
    if photo_time is None:
        if infrared is None:
            return "unknown"
        return "night" if infrared else "day"
    hour = photo_time.hour + photo_time.minute / 60
    if 7 <= hour < 18:
        return "day"
    if 6 <= hour < 7 or 18 <= hour < 19.5:
        return "twilight"
    return "night"


def parse_time(text):
    """Turn '2010-10-09 13:02:40' (or similar) into a datetime, or None."""
    if not text or str(text) == "nan":
        return None
    if isinstance(text, datetime):
        return text
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(str(text)[:19], fmt)
        except ValueError:
            pass
    return None


# ---------------------------------------------------------------- boxes
def box_touches_edge(box, margin=0.01):
    """A box is [x, y, width, height] as fractions of the image (MegaDetector format).
    If it touches the border, the animal is probably only partly in the picture."""
    x, y, w, h = box
    return x <= margin or y <= margin or x + w >= 1 - margin or y + h >= 1 - margin


def crop_box(image, box, padding=0.10, size=None):
    """Cut one detected animal out of the image.
    We add 10% padding and make the crop square so the animal keeps its shape
    when the crop is resized for the classifier."""
    W, H = image.size
    x, y, w, h = box
    left, top, right, bottom = x * W, y * H, (x + w) * W, (y + h) * H
    pad_x, pad_y = (right - left) * padding, (bottom - top) * padding
    left, top, right, bottom = left - pad_x, top - pad_y, right + pad_x, bottom + pad_y
    # make it square around the centre
    cx, cy = (left + right) / 2, (top + bottom) / 2
    side = max(right - left, bottom - top)
    left, top, right, bottom = cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2
    # stay inside the image
    left, top, right, bottom = max(0, left), max(0, top), min(W, right), min(H, bottom)
    crop = image.crop((int(left), int(top), int(right), int(bottom)))
    if size:
        crop = crop.resize((size, size), Image.BICUBIC)
    return crop


# ---------------------------------------------------------------- labels
def clean_species_name(name):
    """'lionFemale' -> 'lion', 'gazelle Thomsons' -> 'gazellethomsons'."""
    name = str(name).strip().lower().replace(" ", "")
    return config.MERGE_SPECIES.get(name, name)


def parse_count(text):
    """Serengeti counts are '1'..'10', '11-50' or '51+'. Returns a number (or None)."""
    text = str(text).strip()
    if text == "11-50":
        return 25.0
    if text == "51+":
        return 60.0
    try:
        return float(text)
    except ValueError:
        return None          # missing count (for example on empty images)


def count_to_bin(n):
    """Group counts the way the labels do: 1, 2-5, 6-10, 11-50, 51+."""
    if n <= 1:
        return "1"
    if n <= 5:
        return "2-5"
    if n <= 10:
        return "6-10"
    if n <= 50:
        return "11-50"
    return "51+"


def common_name(species):
    return config.COMMON_NAMES.get(species, species)
