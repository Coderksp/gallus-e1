"""Download the lab-tested poultry image dataset and prepare it for training.

Downloads one zip at a time, checks it, shrinks the photos, then deletes the
zip, so it fits on a small machine such as a GitHub Actions runner.

Usage:
    python ml/get_data.py --out data

Dataset: Machuve et al. (2021), https://doi.org/10.5281/zenodo.5801834, CC BY 4.0
"""
import argparse
import hashlib
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

BASE_URL = "https://zenodo.org/records/5801834/files"
# class: (file name, md5 published by Zenodo, number of images)
FILES = {
    "cocci": ("pcrcocci.zip", "a0fd53a576b8c46cb966a2b4a0aa1f6b", 373),
    "healthy": ("pcrhealthy.zip", "22cfa8054a728bcc7cad18ecff7c99e4", 347),
    "ncd": ("pcrncd.zip", "3484d86edf67fc7ee0d59bfe33a5901b", 186),
    "salmo": ("pcrsalmo.zip", "4274fb63329bd20fc5a6fe011d4dff7c", 349),
}
IMAGE_TYPES = {".jpg", ".jpeg", ".png"}
MAX_SIDE = 384


def download(url, target, attempts=3):
    """Save url to target and return its md5, retrying if the network drops."""
    for attempt in range(1, attempts + 1):
        try:
            digest = hashlib.md5()
            with urllib.request.urlopen(url, timeout=60) as response, open(target, "wb") as out:
                while chunk := response.read(1024 * 1024):
                    digest.update(chunk)
                    out.write(chunk)
            return digest.hexdigest()
        except OSError as error:
            if attempt == attempts:
                raise
            print(f"  attempt {attempt} failed ({error}), trying again")
            time.sleep(5 * attempt)


def extract(archive, folder):
    """Save a small copy of every readable photo. Returns how many were saved."""
    folder.mkdir(parents=True)
    saved = 0
    with zipfile.ZipFile(archive) as bundle:
        for name in sorted(bundle.namelist()):
            path = Path(name)
            if path.suffix.lower() not in IMAGE_TYPES or path.name.startswith("._"):
                continue
            try:
                with bundle.open(name) as file, Image.open(file) as image:
                    image = ImageOps.exif_transpose(image).convert("RGB")
                    image.thumbnail((MAX_SIDE, MAX_SIDE))
                    # Our own numbering, so names inside the zip can't choose a path.
                    image.save(folder / f"{saved:05d}.jpg", quality=95)
                saved += 1
            except (UnidentifiedImageError, OSError) as error:
                print(f"  skipped {name}: {error}")
    return saved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data")
    parser.add_argument("--base-url", default=BASE_URL)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for label, (name, md5, expected) in FILES.items():
        folder = out / label
        if folder.exists():
            print(f"{label}: already in {folder}, skipping")
            continue
        print(f"{label}: downloading {name}")
        archive, partial = out / name, out / f"{label}.partial"
        if download(f"{args.base_url}/{name}?download=1", archive) != md5:
            archive.unlink()
            raise SystemExit(f"{name} does not match its published checksum")
        shutil.rmtree(partial, ignore_errors=True)
        saved = extract(archive, partial)
        archive.unlink()
        if saved < expected * 0.95:
            raise SystemExit(f"{label}: expected about {expected} photos, got {saved}")
        partial.rename(folder)
        print(f"{label}: {saved} photos ready")


if __name__ == "__main__":
    main()
