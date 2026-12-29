"""Column order shared by cleaning, encoding, scaling and export."""
MEASUREMENTS = ("bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g")
CATEGORIES = {"island": ("Biscoe", "Dream", "Torgersen"), "sex": ("FEMALE", "MALE", "Unknown")}
FLAGS = [f"{key}_{value}" for key, levels in CATEGORIES.items() for value in levels]
