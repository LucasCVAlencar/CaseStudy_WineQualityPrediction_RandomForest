from sklearn.ensemble import RandomForestClassifier


def create_random_forest(random_state: int) -> RandomForestClassifier:
    """Create the configured Random Forest classifier."""
    return RandomForestClassifier(
        n_estimators=200,
        max_features="sqrt",
        min_samples_leaf=5,
        random_state=random_state,
        n_jobs=-1,
    )
