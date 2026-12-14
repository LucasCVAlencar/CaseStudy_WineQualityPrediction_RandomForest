FEATURE_LABELS = {
    "fixed acidity": "Fixed acidity (g tartaric acid/dm³)",
    "volatile acidity": "Volatile acidity (g acetic acid/dm³)",
    "citric acid": "Citric acid (g/dm³)",
    "residual sugar": "Residual sugar (g/dm³)",
    "chlorides": "Chlorides (g sodium chloride/dm³)",
    "free sulfur dioxide": "Free sulfur dioxide (mg/dm³)",
    "total sulfur dioxide": "Total sulfur dioxide (mg/dm³)",
    "density": "Density (g/cm³)",
    "pH": "pH",
    "sulphates": "Sulphates (g potassium sulphate/dm³)",
    "alcohol": "Alcohol (vol.%)",
    "quality": "Quality score",
}


def feature_label(feature_name: str) -> str:
    """Return the display label for a dataset feature."""
    return FEATURE_LABELS.get(feature_name, feature_name)
