"""Run the workflow with python run.py."""
from collections import Counter

from pipeline.data_processing.loading import ROOT, load
from pipeline.data_processing.cleaning import prepare
from pipeline.data_processing.splitting import split
from pipeline.data_processing.encoding import encode
from pipeline.data_processing.scaling import training_scaler, transform
from pipeline.models.training import fit_models
from pipeline.evaluation.metrics import evaluate
from pipeline.evaluation.export import save_results
from pipeline.data_processing.schema import MEASUREMENTS


def main():
    records = load()
    print(f"1. Loaded {len(records)} records.")
    rows = prepare(records)
    print(f"2. Kept {len(rows)} after cleaning.")
    print("Missing values", {k: sum(not r[k] for r in records) for k in records[0]})
    train, test = split(rows)
    print(f"3. Training counts {Counter(y for _, y in train)}. Held out {len(test)}.")

    encoded_train = encode(train)
    encoded_test = encode(test)
    print("4. Encoded island and sex as binary columns.")

    scaler = training_scaler(train)
    scaled = transform(encoded_train, scaler)
    held_out = transform(encoded_test, scaler)
    print("5. Training measurements used for scaling")
    print("feature               min     max    mean      SD")
    for i, (name, (avg, sd)) in enumerate(zip(MEASUREMENTS, scaler)):
        values = [x[i] for x, _ in train]
        print(f"{name:18} {min(values):7.1f} {max(values):7.1f} {avg:7.2f} {sd:7.2f}")
    print("First example before and after processing", train[0], scaled[0])

    print("6. Fit baseline, nearest centroid and five-neighbor classifiers")
    models = fit_models(scaled)

    results = {name: evaluate(model, held_out) for name, model in models.items()}
    print("7. Test accuracy")
    for name, metrics in results.items():
        print(f"{name:10} {metrics['accuracy']:.1%}")

    out = ROOT / "outputs"
    save_results(out, scaled, results)
    print(f"8. Saved train.csv and metrics.json in {out}")


if __name__ == "__main__":
    main()
