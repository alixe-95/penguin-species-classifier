"""Retrieve a fixed CSV snapshot and prepare labeled observations."""
import csv
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from random import Random
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "penguins.csv"
URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv"
DIGEST = "e07636bd8af74260099ea2f8678e2eabbf35def579940cc76f67061ee16c06c1"


def load():
    if RAW.exists():
        text = RAW.read_text(encoding="ascii")
    else:
        with urlopen(URL, timeout=20) as response:
            text = response.read().decode("ascii").replace("\r\n", "\n")
    if sha256(text.encode()).hexdigest() != DIGEST:
        raise ValueError("Unexpected penguins snapshot. Check the source or restore data/penguins.csv.")
    if not RAW.exists():
        RAW.parent.mkdir(exist_ok=True)
        RAW.write_text(text, encoding="ascii", newline="\n")

    return list(csv.DictReader(text.splitlines()))


MEASUREMENTS = ("bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g")
CATEGORIES = {"island": ("Biscoe", "Dream", "Torgersen"), "sex": ("FEMALE", "MALE", "Unknown")}
FLAGS = [f"{key}_{value}" for key, levels in CATEGORIES.items() for value in levels]


def prepare(records):
    rows = []
    for record in records:
        if any(not record[key] for key in MEASUREMENTS):
            continue
        numbers = tuple(float(record[key]) for key in MEASUREMENTS)
        categories = (record["island"], record["sex"] or "Unknown")
        rows.append((numbers + categories, record["species"]))
    return list(dict.fromkeys(rows))


def encode(rows):
    encoded = []
    for features, label in rows:
        numbers = features[:len(MEASUREMENTS)]
        flags = []
        for value, levels in zip(features[len(MEASUREMENTS):], CATEGORIES.values(), strict=True):
            if value not in levels:
                raise ValueError(f"Unexpected category {value}")
            flags.extend(int(value == level) for level in levels)
        encoded.append((numbers + tuple(flags), label))
    return encoded


def split(rows, seed=42):
    """Keep 20% of each species for the final test."""
    groups = defaultdict(list)
    for features, label in rows:
        groups[label].append((features, label))
    rng = Random(seed)
    train, test = [], []
    for group in groups.values():
        rng.shuffle(group)
        cut = len(group) // 5
        test.extend(group[:cut])
        train.extend(group[cut:])
    return train, test
