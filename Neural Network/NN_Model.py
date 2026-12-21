from sklearn.neural_network import MLPRegressor


LEARNING_RATE_INIT = 0.001


def create_neural_network(random_state: int) -> MLPRegressor:
    """Create the configured neural network regressor."""
    return MLPRegressor(
        hidden_layer_sizes=(32, 64, 16),
        activation="relu",
        solver="adam",
        learning_rate_init=LEARNING_RATE_INIT,
        max_iter=1,
        warm_start=True,
        early_stopping=False,
        random_state=random_state,
    )
