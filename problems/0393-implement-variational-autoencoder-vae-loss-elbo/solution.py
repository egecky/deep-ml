import numpy as np

def vae_loss(x: np.ndarray, x_reconstructed: np.ndarray, mu: np.ndarray, log_var: np.ndarray) -> tuple:
    """
    Compute the VAE loss (negative ELBO).

    Args:
        x: np.ndarray of shape (batch_size, features), original input
        x_reconstructed: np.ndarray of shape (batch_size, features), reconstructed input
        mu: np.ndarray of shape (batch_size, latent_dim), latent mean
        log_var: np.ndarray of shape (batch_size, latent_dim), latent log-variance

    Returns:
        tuple: (total_loss, reconstruction_loss, kl_divergence) as floats
    """
    reconstruction_loss = np.mean(np.sum((x - x_reconstructed)**2, axis=-1), axis=0)

    kl_divergence = 0.5 * np.mean(-np.sum(log_var, axis=-1) - mu.shape[1] + np.sum(mu * mu, axis=-1) + np.sum(np.exp(log_var), axis=-1), axis=0)

    total_loss = reconstruction_loss + kl_divergence
    
    return float(total_loss), float(reconstruction_loss), float(kl_divergence)