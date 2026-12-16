import numpy as np

def multivariate_kl_divergence(mu_p: np.ndarray, Cov_p: np.ndarray, mu_q: np.ndarray, Cov_q: np.ndarray) -> float:
    """
    Computes the KL divergence between two multivariate Gaussian distributions.
    
    Parameters:
    mu_p: mean vector of the first distribution
    Cov_p: covariance matrix of the first distribution
    mu_q: mean vector of the second distribution
    Cov_q: covariance matrix of the second distribution

    Returns:
    KL divergence as a float
    """
    
    _, logdet_q = np.linalg.slogdet(Cov_q)
    _, logdet_p = np.linalg.slogdet(Cov_p)

    log_ratio = logdet_q - logdet_p

    trace = np.trace(np.linalg.solve(Cov_q, Cov_p))

    delta_mu = (mu_p - mu_q)
    mahalanobis = delta_mu @ np.linalg.solve(Cov_q, delta_mu)

    return 0.5 * (log_ratio + trace + mahalanobis - mu_p.shape[0])