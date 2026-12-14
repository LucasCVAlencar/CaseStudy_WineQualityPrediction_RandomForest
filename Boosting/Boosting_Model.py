from sklearn.ensemble import GradientBoostingClassifier


def create_boosting_model(random_state: int) -> GradientBoostingClassifier:
    """Create the configured Gradient Boosting classifier."""
    return GradientBoostingClassifier(
        n_estimators=300,
        learning_rate=0.01,
        max_depth=2,
        min_samples_leaf=2,
        subsample=0.8,
        random_state=random_state,
    )
