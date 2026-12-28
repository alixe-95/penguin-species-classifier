"""Small classifiers built from standard library operations."""
from collections import Counter
from math import dist
from statistics import mean, pstdev


def fit_scaler(train):
    columns = zip(*(x for x, _ in train))
    return [(mean(col), pstdev(col) or 1.0) for col in columns]


def transform(rows, scaler):
    def scale(x):
        return tuple((v - avg) / sd for v, (avg, sd) in zip(x, scaler, strict=True))

    return [(scale(x), label) for x, label in rows]


def fit_centroids(train):
    centers = {}
    for species in sorted({label for _, label in train}):
        points = [x for x, label in train if label == species]
        centers[species] = tuple(map(mean, zip(*points)))
    return centers


def fit_models(train):
    majority = Counter(label for _, label in train).most_common(1)[0][0]
    centers = fit_centroids(train)

    def nearest_center(x):
        return min(centers, key=lambda label: dist(x, centers[label]))

    def five_neighbors(x):
        # This model stores its training examples and compares them at prediction time.
        nearby = sorted(train, key=lambda row: dist(x, row[0]))[:5]
        return Counter(label for _, label in nearby).most_common(1)[0][0]

    return {"baseline": lambda x: majority, "centroid": nearest_center, "knn": five_neighbors}


def evaluate(predict, test):
    labels = sorted({label for _, label in test})
    matrix = {actual: dict.fromkeys(labels, 0) for actual in labels}
    for x, actual in test:
        matrix[actual][predict(x)] += 1
    correct = sum(matrix[label][label] for label in labels)
    return {"accuracy": correct / len(test), "confusion_matrix": matrix}
