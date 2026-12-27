import numpy as np

def grouped_query_attention(Q, K, V, num_heads, num_kv_heads):
    """
    Compute Grouped Query Attention.
    
    Args:
        Q: Query tensor, shape (batch_size, seq_len, num_heads * head_dim)
        K: Key tensor, shape (batch_size, seq_len, num_kv_heads * head_dim)
        V: Value tensor, shape (batch_size, seq_len, num_kv_heads * head_dim)
        num_heads: Number of query heads
        num_kv_heads: Number of key/value heads
    
    Returns:
        Output tensor, shape (batch_size, seq_len, num_heads * head_dim)
    """
    B, S, D = Q.shape
    d = D // num_heads
    group_size = num_heads // num_kv_heads

    Q = Q.reshape(B, S, num_heads, d).transpose(0, 2, 1, 3)
    K = K.reshape(B, S, num_kv_heads, d).transpose(0, 2, 1, 3)
    V = V.reshape(B, S, num_kv_heads, d).transpose(0, 2, 1, 3)

    K = np.repeat(K, group_size, axis=1)
    V = np.repeat(V, group_size, axis=1)

    scores = Q @ K.transpose(0, 1, 3, 2) / np.sqrt(d)# (B, H, S, S) 

    m = np.max(scores, axis=-1, keepdims=True)
    safe_m = np.where(np.isfinite(m), m, np.zeros_like(m))

    shifted = scores - safe_m

    e = np.exp(shifted)
    denoms = np.sum(e, axis=-1, keepdims=True)

    weights = e/denoms

    weighted = weights @ V # (B, H, S, d)

    return weighted.transpose(0, 2, 1, 3).reshape(B, S, D)