import numpy as np

def adam_optimizer(f, grad, x0, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8, num_iterations=10):
    # Note: `f` is accepted only for interface parity with the PyTorch/Tinygrad
    # variants, which derive gradients from it via autograd. This version uses
    # `grad` only — the objective value `f` is never evaluated.
    
    m1 = 0
    m2 = 0
    x = x0.copy()
    for i in range(num_iterations):
        m1 = beta1*m1 + (1-beta1)*grad(x)
        m2 = beta2*m2 + (1-beta2)* grad(x)**2

        m1_hat = m1 / (1-beta1**(i+1))
        m2_hat = m2 / (1-beta2**(i+1))

        x -= learning_rate * m1_hat / (np.sqrt(m2_hat)+epsilon)

    return x