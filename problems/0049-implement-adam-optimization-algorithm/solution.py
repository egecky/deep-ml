import numpy as np

def adam_optimizer(f, grad, x0, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8, num_iterations=10):
    # Note: `f` is accepted only for interface parity with the PyTorch/Tinygrad
    # variants, which derive gradients from it via autograd. This version uses
    # `grad` only — the objective value `f` is never evaluated.

    x = np.array(x0, dtype=float)
    m1 = np.zeros_like(x)
    m2 = np.zeros_like(x)

    for i in range(num_iterations):
        g = grad(x)
        m1 = beta1*m1 + (1-beta1) * g
        m2 = beta2*m2 + (1-beta2) * g**2

        m1_hat = m1 / (1-beta1**(i+1))
        m2_hat = m2 / (1-beta2**(i+1))

        x -= learning_rate * m1_hat / (np.sqrt(m2_hat)+epsilon)

    return x