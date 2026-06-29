import torch
from torch import Tensor


def compute_mean_cov(data: Tensor, eps: float = 1e-6) -> tuple[Tensor, Tensor]:
    """Compute mean and covariance matrix for flattened data.

    Args:
        data (torch.Tensor): Tensor of shape (N, ...) containing data.
        eps (float): Small value added to diagonal for numerical stability.

    Returns:
        tuple: (mean, covariance_matrix)
    """
    data_flat = data.view(data.size(0), -1)
    mu = data_flat.mean(dim=0)
    sigma = torch.cov(data_flat.T) + eps * torch.eye(data_flat.size(1), device=data_flat.device)
    return mu, sigma


def compute_frechet_distance(mu1: Tensor, sigma1: Tensor, mu2: Tensor, sigma2: Tensor, eps: float = 1e-6) -> Tensor:
    r"""Compute the Fréchet distance between two multivariate Gaussians.

    The Fréchet distance measures the similarity between two multivariate normal distributions
    and is computed as: ||μ₁ - μ₂||² + Tr(Σ₁ + Σ₂ - 2√(Σ₁Σ₂))

    Args:
        mu1 (torch.Tensor): Mean vector of the first distribution. Shape: (d,) where d is the
            feature dimension.
        sigma1 (torch.Tensor): Covariance matrix of the first distribution. Shape: (d, d).
            Must be positive semi-definite.
        mu2 (torch.Tensor): Mean vector of the second distribution. Shape: (d,) where d is the
            feature dimension.
        sigma2 (torch.Tensor): Covariance matrix of the second distribution. Shape: (d, d).
            Must be positive semi-definite.
        eps (float, optional): Small positive value added for numerical stability when computing
            eigenvalues and matrix square root. Prevents issues with near-zero eigenvalues.
            Defaults to 1e-6.

    Returns:
        torch.Tensor: The Fréchet distance as a scalar tensor. Lower values indicate more
            similar distributions.

    Note:
        All input tensors should be on the same device. The computation uses eigendecomposition
        to compute the matrix square root √(Σ₁Σ₂), which is more numerically stable than
        other approaches but has O(d³) complexity.
    """
    diff = mu1 - mu2
    sigma_product = sigma1 @ sigma2

    eigenvals, eigenvecs = torch.linalg.eigh(sigma_product)
    eigenvals = torch.clamp(eigenvals, min=eps)
    sqrt_eigenvals = torch.sqrt(eigenvals)
    covmean = eigenvecs @ torch.diag(sqrt_eigenvals) @ eigenvecs.T

    fid = torch.dot(diff, diff) + torch.trace(sigma1 + sigma2 - 2 * covmean)

    return fid
