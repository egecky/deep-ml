import numpy as np

def pca(data: np.ndarray, k: int) -> np.ndarray:
    """
    Perform PCA and return the top k principal components.
    
    Args:
        data: Input array of shape (n_samples, n_features)
        k: Number of principal components to return
    
    Returns:
        Principal components of shape (n_features, k), rounded to 4 decimals.
        Each eigenvector's sign is fixed so its first non-zero element is positive.
    """
    
    data_std = (data - np.mean(data, axis=0)) / np.std(data, axis=0)

    cov = np.cov(data_std, rowvar=False)

    eigvals, eigvecs = np.linalg.eigh(cov)
    pcs = eigvecs[:, ::-1][:, :k]

    for j in range(k):
        col = pcs[:, j]
        idx = np.argmax(np.abs(col) > 1e-10)
        if col[idx] < 0:
            pcs[:, j] = -col

    return np.round(pcs, 4)
