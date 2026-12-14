from sklearn.neural_network import MLPRegressor


def create_neural_network(random_state: int) -> MLPRegressor:
    """Create the configured neural network regressor."""
    return MLPRegressor(
        hidden_layer_sizes=(32, 64, 16),
        activation="relu",
        solver="adam",
        max_iter=1,
        warm_start=True,
        random_state=random_state,
    )
