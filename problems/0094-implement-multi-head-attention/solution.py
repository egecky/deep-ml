import numpy as np
from typing import Tuple

def compute_qkv(X: np.ndarray, W_q: np.ndarray, W_k: np.ndarray, W_v: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute Query, Key, and Value matrices.
    
    Args:
        X: Input matrix of shape (seq_len, d_model)
        W_q, W_k, W_v: Weight matrices of shape (d_model, d_model)
    
    Returns:
        Q, K, V matrices each of shape (seq_len, d_model)
    """
    return X @ W_q, X @ W_k, X @ W_v 

def self_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> np.ndarray:
    """
    Compute scaled dot-product self-attention.
    
    Args:
        Q: Query matrix of shape (seq_len, d_k)
        K: Key matrix of shape (seq_len, d_k)
        V: Value matrix of shape (seq_len, d_k)
    
    Returns:
        Attention output of shape (seq_len, d_k)
    """
    seq_len, d_model = Q.shape
    scores = Q @ K.T / np.sqrt(d_model)

    m = np.max(scores, axis=-1, keepdims=True)
    safe_m = np.where(np.isfinite(m), m, np.zeros_like(m))

    shifted = scores - safe_m
    e = np.exp(shifted)

    weights = e / np.sum(e, axis=-1, keepdims=True)

    return weights @ V

def multi_head_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray, n_heads: int) -> np.ndarray:
    """
    Compute multi-head attention.
    
    Args:
        Q, K, V: Matrices of shape (seq_len, d_model)
        n_heads: Number of attention heads
    
    Returns:
        Attention output of shape (seq_len, d_model)
    """
    # Your code here
    seq_len, d_model = Q.shape
    d = d_model // n_heads

    Q = Q.reshape(seq_len, n_heads, d).transpose(1, 0, 2)
    K = K.reshape(seq_len, n_heads, d).transpose(1, 0, 2)
    V = V.reshape(seq_len, n_heads, d).transpose(1, 0, 2)

    scores = Q @ K.transpose(0, 2, 1) / np.sqrt(d)
    m = np.max(scores, axis=-1, keepdims=True)
    safe_m = np.where(np.isfinite(m), m, np.zeros_like(m))

    shifted = scores - safe_m
    e = np.exp(shifted)

    weights = e / np.sum(e, axis=-1, keepdims=True) # (n_heads, seq_len, seq_len)
    
    weighted = weights @ V # (n_head, seq_len, d)

    return weighted.transpose(1, 0, 2).reshape(seq_len, d_model)
