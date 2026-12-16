import numpy as np

def log_softmax(scores: np.ndarray) -> np.ndarray:
    
    m = np.max(scores)

    numerators = np.exp(scores - m)
    denominator = np.sum(numerators)

    return np.log(numerators/denominator)