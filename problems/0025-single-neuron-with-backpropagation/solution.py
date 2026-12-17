import numpy as np
def train_neuron(features: np.ndarray, labels: np.ndarray, initial_weights: np.ndarray, initial_bias: float, learning_rate: float, epochs: int) -> (np.ndarray, float, list[float]):
    # Your code here
    updated_weights = initial_weights.copy()
    updated_bias = initial_bias
    mse_values = []
    N = features.shape[0]

    for _ in range(epochs):
        # Forward pass
        z = updated_weights @ features.T + updated_bias
        y_hat = 1 / (1 + np.exp(-z))
        loss = (1/N) * np.sum((y_hat - labels)**2)
        mse_values.append(loss)

        # Backward pass
        dy_hat = (2/N) * (y_hat - labels)
        dz = dy_hat * y_hat * (1-y_hat)
        dw = features.T @ dz
        db = np.sum(dz)

        # GD
        updated_weights -= learning_rate * dw
        updated_bias -= learning_rate * db

    return updated_weights, updated_bias, mse_values