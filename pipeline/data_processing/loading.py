"""Read and verify the penguin CSV snapshot."""
import csv
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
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
