import os
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

type FILE_LIKE = str | os.PathLike


class SamplesDataset(Dataset):
    """Creates a dataset by loading and preprocessing data from one or more directories.

    Args:
        samples_dir: A directory containing the data files with samples.
        use_mean: Whether to subtract the mean from the samples. Defaults to True.
        use_std: Whether to divide the samples by the standard deviation. Defaults to True.
        dist: Whether to use statistics for disitinguishable or indistinguisable samples in mean and std
            calculation. Defaults to False.
        num_files: Number of files to load from each directory. If None, all matching files are loaded.
        source: Whether the samples are from Gaussian Boson Sampling or Single Photon Source. Defaults to "gbs".

    Notes:
        - Expects files matching "tbi*.npz" or "tbi*_{i}.npz" in each directory.
        - Also expects "unitary.npz" and "input_state.npz" in each directory for normalization.
        - If multiple directories are provided, concatenates and reshapes the data accordingly.
    """

    def __init__(
        self,
        samples_dir: FILE_LIKE,
        use_mean: bool = True,
        use_std: bool = True,
        dist: bool = False,
        num_files: int | None = None,
        source: Literal["gbs", "sps", "pt"] = "gbs",
    ) -> None:
        samples_dir = Path(samples_dir)
        if num_files is None:
            # Use all files in the directory
            files = list(samples_dir.glob("tbi*.npz"))
        else:
            files = []
            for i in range(num_files + 1):
                files.extend(samples_dir.glob(f"tbi*_{i}.npz"))
        files.sort()

        data = []
        for file in files:
            samples = np.load(file)["arr_0"]
            data.append(samples)
        data = np.concatenate(data, axis=0, dtype=np.float64)

        unitary_file = samples_dir / "unitary.npz"
        if use_mean or use_std:
            if unitary_file.exists():
                unitary = np.load(unitary_file)["arr_0"]
                input_state = np.load(samples_dir / "input_state.npz")["arr_0"]
                if source == "gbs":
                    mean, std = calc_mean_and_std_from_gbs_unitary(unitary, input_state, dist)
                elif source == "sps":
                    mean, std = calc_mean_and_std_from_unitary(unitary, input_state, dist)
                else:
                    raise ValueError("source must be gbs or sps")
            else:
                mean = np.mean(data, axis=0)
                std = np.std(data, axis=0)
            if use_mean:
                data -= mean
            if use_std:
                data /= std

        self.data = data

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        return self.data[idx]


class InfiniteSampler(Sampler):
    """Infinite sampler for distributed training.

    Args:
        dataset: The dataset to sample from.
        rank: The rank of the current process (default: 0).
        num_replicas: The total number of processes (default: 1).
        shuffle: Whether to shuffle the data (default: True).
        seed: Random seed for shuffling (default: 0).
        window_size: Fraction of the dataset size to use for shuffling (default: 0.5).
    """

    def __init__(
        self,
        dataset: Dataset,
        rank: int = 0,
        num_replicas: int = 1,
        shuffle: bool = True,
        seed: int = 0,
        window_size: float = 0.5,
    ) -> None:
        super().__init__()

        if len(dataset) == 0:  # type: ignore
            raise ValueError("Dataset must not be empty")
        if num_replicas <= 0:
            raise ValueError("num_replicas must be greater than 0")
        if not (0 <= rank < num_replicas):
            raise ValueError("rank must be in the range [0, num_replicas)")
        if not (0 <= window_size <= 1):
            raise ValueError("window_size must be between 0 and 1")

        self.dataset = dataset
        self.rank = rank
        self.num_replicas = num_replicas
        self.shuffle = shuffle
        self.seed = seed
        self.window_size = window_size

    def __iter__(self):
        order = np.arange(len(self.dataset))  # type: ignore
        rnd = None
        window = 0
        if self.shuffle:
            rnd = np.random.RandomState(self.seed)
            rnd.shuffle(order)
            window = int(np.rint(order.size * self.window_size))

        idx = 0
        while True:
            i = idx % order.size
            if idx % self.num_replicas == self.rank:
                yield order[i]
            if window >= 2 and rnd is not None:
                j = (i - rnd.randint(window)) % order.size
                order[i], order[j] = order[j], order[i]
            idx += 1


def create_pt_data_iterator(
    batch_size: int,
    samples_dir: FILE_LIKE,
    use_mean: bool = True,
    use_std: bool = True,
    dist: bool = False,
    num_files: int | None = None,
    source: Literal["gbs", "sps", "pt"] = "gbs",
) -> Iterator[torch.Tensor]:
    """Creates a data iterator for PT samples.

    Args:
        batch_size: The batch size for the data loader.
        samples_dir: A directory containing the data files with samples.
        use_mean: Whether to subtract the mean from the samples. Defaults to True.
        use_std: Whether to divide the samples by the standard deviation. Defaults to True.
        dist: Whether to use statistics for distinguishable or indistinguishable samples in mean and std calculation.
            Defaults to False.
        num_files: Number of files to load from each directory. If None, all matching files are loaded.
        source: Whether the samples are from Gaussian Boson Sampling or Single Photon Source. Defaults to "gbs".

    Returns:
        An iterator over the data samples.
    """
    pt_dataset = SamplesDataset(samples_dir, use_mean, use_std, dist, num_files, source)
    pt_sampler = InfiniteSampler(dataset=pt_dataset)

    pt_data_loader = DataLoader(
        dataset=pt_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        sampler=pt_sampler,
        drop_last=True,
    )

    return iter(pt_data_loader)


def calc_mean_and_std_from_unitary(
    unitary: npt.NDArray[np.complex128 | np.float64], input_state: npt.NDArray[np.int_], dist: bool = False
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Calculates the mean and standard deviation from the unitary matrix and input state.

    Args:
        unitary: The unitary matrix.
        input_state: The input state.
        dist: Whether to use statistics for distinguishable or indistinguishable samples in mean and std calculation.

    Returns:
        A tuple containing the mean and standard deviation.
    """
    from .obs import AveragePhotons, StandardDeviationDistPhotons, StandardDeviationIndistPhotons

    avg = AveragePhotons(input_state).calculate(unitary)
    stdev = (
        StandardDeviationDistPhotons(input_state).calculate(unitary)
        if dist
        else StandardDeviationIndistPhotons(input_state).calculate(unitary)
    )
    return avg, stdev


def calc_mean_and_std_from_gbs_unitary(
    unitary: npt.NDArray[np.complex128 | np.float64], input_state: npt.NDArray[np.float64], dist: bool = False
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Calculates the mean and standard deviation from the unitary matrix and input state.

    Args:
        unitary: The unitary matrix.
        input_state: The input state.
        dist: Whether to use statistics for distinguishable or indistinguishable samples in mean and std calculation.

    Returns:
        A tuple containing the mean and standard deviation.
    """
    from .obs import (
        dist_gbs_analytic_photon_num_std_dev,
        gbs_analytic_photon_num_mean,
        indist_gbs_analytic_photon_num_std_dev,
    )

    avg = gbs_analytic_photon_num_mean(input_state, unitary)
    stdev = (
        dist_gbs_analytic_photon_num_std_dev(input_state, unitary)
        if dist
        else indist_gbs_analytic_photon_num_std_dev(input_state, unitary)
    )
    return avg, stdev


def get_latent(
    latent_type: str,
    z_dim: int,
    batch_size: int,
    samples_dir: FILE_LIKE | None = None,
    num_files: int | None = None,
) -> tuple[Callable[..., torch.Tensor] | Iterator[torch.Tensor], str]:
    """Generates latent noise based on the specified type.

    Args:
        latent_type: The type of latent noise to generate (e.g., "gaussian", "bernoulli", "dist", "indist").
        z_dim: The dimensionality of the latent space.
        batch_size: The batch size for the data loader.
        samples_dir: A single directory or a list of directories containing the data files. Defaults to None.
        num_files: Number of files to load from each directory. If None, all matching files are loaded.

    Returns:
        A tuple containing the latent noise generator function and the noise type.
    """
    use_mean = True
    use_std = True

    if samples_dir is not None:
        if "gbs" in latent_type.split("_"):
            source = "gbs"
        elif "sps" in latent_type.split("_"):
            source = "sps"
        elif "pt" in latent_type:
            source = "pt"
        else:
            raise ValueError("Invalid latent type. Must contain 'gbs', 'sps' or 'pt'.")

        if "dist" in latent_type.split("_"):
            dist = True
        elif "indist" in latent_type.split("_"):
            dist = False
        elif "pt" in latent_type:
            dist = True
        else:
            raise ValueError("Invalid latent type. Must contain 'dist', 'indist' or 'pt'.")

        latent = create_pt_data_iterator(
            batch_size=batch_size,
            samples_dir=samples_dir,
            use_mean=use_mean,
            use_std=use_std,
            dist=dist,
            num_files=num_files,
            source=source,
        )

        noise_type = "quantum"

    else:
        if "bernoulli" in latent_type.split("_"):

            def generate_bernoulli_samples(batch_size: int, z_dim: int, p: float = 0.5, device="cpu") -> torch.Tensor:
                return (
                    2 * torch.bernoulli(torch.full((batch_size, z_dim), p, device=device)) - 1
                )  # standardize to -1, 1

            latent = partial(generate_bernoulli_samples, z_dim=z_dim)

        else:

            def generate_gaussian_samples(batch_size: int, z_dim: int, device="cpu") -> torch.Tensor:
                return torch.randn(batch_size, z_dim, device=device)

            latent = partial(generate_gaussian_samples, z_dim=z_dim)

        noise_type = "classical"

    return latent, noise_type
