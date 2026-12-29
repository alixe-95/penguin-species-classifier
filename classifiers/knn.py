from collections import Counter
from math import dist


def fit_knn(train):
    def five_neighbors(x):
        # This model stores its training examples and compares them at prediction time.
        nearby = sorted(train, key=lambda row: dist(x, row[0]))[:5]
        return Counter(label for _, label in nearby).most_common(1)[0][0]

    return five_neighbors
