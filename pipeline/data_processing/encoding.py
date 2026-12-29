from .schema import CATEGORIES, MEASUREMENTS


def encode(rows):
    encoded = []
    for features, label in rows:
        numbers = features[:len(MEASUREMENTS)]
        flags = []
        for value, levels in zip(features[len(MEASUREMENTS):], CATEGORIES.values(), strict=True):
            if value not in levels:
                raise ValueError(f"Unexpected category {value}")
            flags.extend(int(value == level) for level in levels)
        encoded.append((numbers + tuple(flags), label))
    return encoded
