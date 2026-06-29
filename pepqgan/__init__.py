"""PepQGAN: Peptide Generation using Quantum-inspired GANs."""

from importlib.metadata import version

from .data import PeptideDataset
from .eval_utils import compute_frechet_distance, compute_mean_cov
from .logger import Logger, LoggerConfig, LogLevel, MetricStore
from .model import Discriminator, Generator
from .nn_utils import get_activation_fn, hard_softmax, warm_start
from .tokeniser import DataProcessor, HLATokenizer, PeptideTokenizer
from .train_utils import GANTrainer, WGANGPTrainer

__version__ = version("pepqgan")

__all__ = [
    # Data
    "PeptideDataset",
    # Evaluation
    "compute_frechet_distance",
    "compute_mean_cov",
    # Logging
    "Logger",
    "LoggerConfig",
    "LogLevel",
    "MetricStore",
    # Models
    "Discriminator",
    "Generator",
    # Neural network utilities
    "get_activation_fn",
    "hard_softmax",
    "warm_start",
    # Tokenization
    "DataProcessor",
    "HLATokenizer",
    "PeptideTokenizer",
    # Training
    "GANTrainer",
    "WGANGPTrainer",
]
