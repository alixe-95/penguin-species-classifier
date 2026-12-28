"""Run from the project directory with python run.py."""
import csv
import json
from collections import Counter

from dataset import FLAGS, MEASUREMENTS, ROOT, encode, load, prepare, split
from models import evaluate, fit_models, fit_scaler, transform


def training_scaler(train):
    numeric = [(x[:len(MEASUREMENTS)], y) for x, y in train]
    scaler = fit_scaler(numeric)
    # Keep one-hot flags unchanged by subtracting zero and dividing by one.
    scaler.extend([(0, 1)] * len(FLAGS))
    return scaler


def main():
    records = load()
    rows = prepare(records)
    print(f"1. Loaded {len(records)} records. Kept {len(rows)} after cleaning.")
    print("Missing values", {k: sum(not r[k] for r in records) for k in records[0]})
    train, test = split(rows)
    print(f"2. Training counts {Counter(y for _, y in train)}. Held out {len(test)}.")
    print("3. Training measurements")
    scaler = training_scaler(train)
    print("feature               min     max    mean      SD")
    for i, (name, (avg, sd)) in enumerate(zip(MEASUREMENTS, scaler)):
        values = [x[i] for x, _ in train]
        print(f"{name:18} {min(values):7.1f} {max(values):7.1f} {avg:7.2f} {sd:7.2f}")

    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    scaled = transform(encode(train), scaler)
    print("4. First example before and after encoding and scaling", train[0], scaled[0])
    with (out / "train.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([*MEASUREMENTS, *FLAGS, "species"])
        writer.writerows([*x, label] for x, label in scaled)

    print("5. Fit baseline, nearest centroid and five-neighbor classifiers")
    models = fit_models(scaled)
    held_out = transform(encode(test), scaler)
    results = {name: evaluate(model, held_out) for name, model in models.items()}
    print("6. Test accuracy")
    for name, metrics in results.items():
        print(f"{name:10} {metrics['accuracy']:.1%}")
    (out / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
