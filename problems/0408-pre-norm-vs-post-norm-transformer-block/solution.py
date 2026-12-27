import numpy as np

def transformer_block(x: np.ndarray, W1: np.ndarray, b1: np.ndarray, W2: np.ndarray, b2: np.ndarray, gamma1: np.ndarray, beta1: np.ndarray, gamma2: np.ndarray, beta2: np.ndarray, mode: str, eps: float = 1e-5) -> np.ndarray:
    """
    Apply a transformer block with two sublayers using either pre-norm or post-norm.
    
    Args:
        x: Input array of shape (seq_len, d_model)
        W1, b1: Weights and bias for first sublayer
        W2, b2: Weights and bias for second sublayer
        gamma1, beta1: LayerNorm params for first normalization
        gamma2, beta2: LayerNorm params for second normalization
        mode: 'pre_norm' or 'post_norm'
        eps: Epsilon for numerical stability
    
    Returns:
        Output array of shape (seq_len, d_model)
    """
    if mode == "pre_norm":
        m = np.mean(x, axis=-1, keepdims=True)
        v = np.var(x, axis=-1, keepdims=True, ddof=0)

        normalized = (x - m)/np.sqrt(v + eps)
        ln1 = gamma1 * normalized + beta1
        h = x + (ln1 @ W1 + b1)

        m = np.mean(h, axis=-1, keepdims=True)
        v = np.var(h, axis=-1, keepdims=True, ddof=0)

        normalized = (h - m)/np.sqrt(v + eps)
        ln2 = gamma2 * normalized + beta2

        return h + ln2 @ W2 + b2

    elif mode == "post_norm":
        resid1 = x + x @ W1 + b1
        m = np.mean(resid1, axis=-1, keepdims=True)
        v = np.var(resid1, axis=-1, keepdims=True, ddof=0)

        h = (resid1 - m)/np.sqrt(v + eps)
        scaled = gamma1 * h + beta1

        resid2 = scaled + scaled @ W2 + b2
        m = np.mean(resid2, axis=-1, keepdims=True)
        v = np.var(resid2, axis=-1, keepdims=True, ddof=0)

        h2 = (resid2 - m)/np.sqrt(v + eps)
        return gamma2 * h2 + beta2
    
    else: raise ValueError

