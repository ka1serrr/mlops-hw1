"""Fields available when a listing is published."""

NUMERIC = [
    "latitude", "longitude", "accommodates", "bedrooms", "beds", "bathrooms",
    "minimum_nights",
]

CATEGORICAL = ["room_type", "property_type", "neighbourhood_cleansed"]

FEATURES = NUMERIC + CATEGORICAL

SEED = 42
