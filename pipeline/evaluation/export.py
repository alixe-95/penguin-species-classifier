import csv
import json

from ..data_processing.schema import FLAGS, MEASUREMENTS


def save_results(out, scaled, results):
    out.mkdir(exist_ok=True)
    with (out / "train.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([*MEASUREMENTS, *FLAGS, "species"])
        writer.writerows([*x, label] for x, label in scaled)
    (out / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
