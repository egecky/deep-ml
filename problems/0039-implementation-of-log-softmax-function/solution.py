import numpy as np

def log_softmax(scores: np.ndarray) -> np.ndarray:
    
    # BAD WAY:
    # m = np.max(scores)

    # numerators = np.exp(scores - m)
    # denominator = np.sum(numerators)

    # return np.log(numerators/denominator)

    # instead use log(a/b) = log a - log b
    # and log(e^a) = a

    m = np.max(scores)

    shifts = scores - m

    return shifts - np.log(np.sum(np.exp(shifts)))

