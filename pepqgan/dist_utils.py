import torch
import torch.distributed as dist


def device() -> torch.device:
    if dist.is_initialized() and torch.cuda.is_available():
        return torch.device("cuda", dist.get_rank())
    elif torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    return torch.device("cpu")
