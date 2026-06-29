from collections.abc import Callable
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn.modules import activation

from . import logger

Activation = Callable[..., nn.Module]

_ACTIVATION_FN_MAP = {name.lower(): getattr(activation, name) for name in activation.__all__}


def get_activation_fn(name: str | type[nn.Module] | Activation) -> Activation:
    """Return an nn.Module activation constructor given its name.

    Args:
        name:
          - a string (e.g. "relu", "LeakyReLU", case‐insensitive), or
          - an nn.Module subclass (e.g. nn.ReLU), or
          - any callable returning an nn.Module

    Returns:
        A callable (usually a class) that you can call to instantiate the activation.

    Raises:
        ValueError: if `name` is a string but not one of the supported activations.
    """
    if not isinstance(name, str):
        if callable(name):
            return name
        else:
            raise ValueError(f"Activation must be a string or callable, got {type(name)}")

    key = name.lower()
    if key in _ACTIVATION_FN_MAP:
        return _ACTIVATION_FN_MAP[key]

    valid = ", ".join(sorted(_ACTIVATION_FN_MAP.keys()))
    raise ValueError(f"Unknown activation {name!r}. Valid options are: {valid}")


def hard_softmax(logits: Tensor, dim: int = -1, temp: float = 1.0) -> Tensor:
    y_soft = (logits / temp).softmax(dim)
    original_shape = y_soft.shape
    vocab_size = original_shape[dim]
    y_soft_2d = y_soft.view(-1, vocab_size)
    y_hard_indices = torch.multinomial(y_soft_2d, 1, replacement=True).squeeze(-1)
    y_hard_indices = y_hard_indices.view(original_shape[:-1])
    y_hard_onehot = torch.zeros_like(logits, memory_format=torch.legacy_contiguous_format)
    y_hard_onehot.scatter_(dim, y_hard_indices.unsqueeze(dim), 1.0)
    ret = y_hard_onehot - y_soft.detach() + y_soft
    return ret


def append_dims(tensor: Tensor, target_dims: int) -> Tensor:
    assert isinstance(target_dims, int), f"Expected 'target_dims' to be an integer, but received {type(target_dims)}."
    tensor_dims = tensor.ndim
    assert tensor_dims <= target_dims, f"Tensor has {tensor_dims} dimensions, but target has {target_dims} dimensions."
    return tensor[(...,) + (None,) * (target_dims - tensor_dims)]


def warm_start(model: nn.Module, path: str | Path | None, strict: bool = False) -> None:
    if path is not None and Path(path).exists():
        logger.info(f"warm start checkpoint from {path}...")
        model_state_dict = torch.load(path)
        model.load_state_dict(model_state_dict, strict=strict)
    elif path is not None and not Path(path).exists():
        logger.info(f"no checkpoint found at {path} for warm start")
