from collections import Counter


def fit_baseline(train):
    majority = Counter(label for _, label in train).most_common(1)[0][0]

    def predict(x):
        return majority

    return predict
