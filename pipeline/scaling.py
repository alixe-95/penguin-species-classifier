from statistics import mean, pstdev

from .schema import FLAGS, MEASUREMENTS


def fit_scaler(train):
    columns = zip(*(x for x, _ in train))
    return [(mean(col), pstdev(col) or 1.0) for col in columns]


def transform(rows, scaler):
    def scale(x):
        return tuple((v - avg) / sd for v, (avg, sd) in zip(x, scaler, strict=True))

    return [(scale(x), label) for x, label in rows]


def training_scaler(train):
    numeric = [(x[:len(MEASUREMENTS)], y) for x, y in train]
    scaler = fit_scaler(numeric)
    # Keep one-hot flags unchanged by subtracting zero and dividing by one.
    scaler.extend([(0, 1)] * len(FLAGS))
    return scaler
