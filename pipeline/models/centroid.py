from math import dist
from statistics import mean


def fit_centroids(train):
    centers = {}
    for species in sorted({label for _, label in train}):
        points = [x for x, label in train if label == species]
        centers[species] = tuple(map(mean, zip(*points)))
    return centers


def fit_nearest_centroid(train):
    centers = fit_centroids(train)

    def nearest_center(x):
        return min(centers, key=lambda label: dist(x, centers[label]))

    return nearest_center
