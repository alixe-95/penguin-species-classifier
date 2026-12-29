from collections import defaultdict
from random import Random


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
