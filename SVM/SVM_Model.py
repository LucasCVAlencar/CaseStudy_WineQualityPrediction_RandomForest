from sklearn.svm import SVR


def create_svm(epsilon: float, gamma: float) -> SVR:
    """Create the configured support vector regressor."""
    return SVR(
        C=3.0,
        epsilon=epsilon,
        kernel="rbf",
        gamma=gamma,
    )
