import numpy as np

def masked_ce_loss(logits: np.ndarray, targets: np.ndarray, mask: np.ndarray) -> float:
    """
    Compute mean cross-entropy loss over masked (response) positions only.

    Args:
        logits: (seq_len, vocab_size) array of unnormalized scores.
        targets: (seq_len,) array of integer target token ids.
        mask: (seq_len,) boolean array; True = include in loss.

    Returns:
        Mean cross-entropy over positions where mask is True (float).
    """
    if mask.sum() == 0.0: return 0.0
    L = logits.shape[0]
    m = np.max(logits, axis=-1, keepdims=True)
    safe_m = np.where(np.isfinite(m), m, np.zeros_like(m))

    shifted = logits - safe_m

    log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))

    ce = -(log_probs[np.arange(L), targets])

    masked_ce = np.sum(ce * mask) / np.sum(mask)

    return float(masked_ce)