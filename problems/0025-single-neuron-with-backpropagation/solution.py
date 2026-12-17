import numpy as np
def train_neuron(features: np.ndarray, labels: np.ndarray, initial_weights: np.ndarray, initial_bias: float, learning_rate: float, epochs: int) -> (np.ndarray, float, list[float]):
    # Your code here
    N = features.shape[0] # (N, D)
    weights = initial_weights.copy()
    bias = initial_bias
    mse_values = []
    for _ in range(epochs):
        # Let us write the forward pass in three separate steps
        z = weights @ features.T + bias # affine part
        y_hat = 1 / (1 + np.exp(-z)) # sigmoid (N,)
        loss = (1/N) * np.sum((labels - y_hat)**2)
        mse_values.append(loss)

        # Now the backward pass, in reversed
        dy_hat = (2/N) * (y_hat - labels)
        dz = dy_hat * y_hat * (1 - y_hat)
        dw = features.T @ dz
        db = np.sum(dz)

        # GD
        weights -= learning_rate * dw
        bias -= learning_rate * db

    return weights, bias, mse_values