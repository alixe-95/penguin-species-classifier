from .schema import MEASUREMENTS


def prepare(records):
    rows = []
    for record in records:
        if any(not record[key] for key in MEASUREMENTS):
            continue
        numbers = tuple(float(record[key]) for key in MEASUREMENTS)
        categories = (record["island"], record["sex"] or "Unknown")
        rows.append((numbers + categories, record["species"]))
    return list(dict.fromkeys(rows))
