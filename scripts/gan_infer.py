import argparse
import logging
import random
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize
from hydra.utils import instantiate
from omegaconf import OmegaConf

from pepqgan import dist_utils
from pepqgan.tokeniser import DataProcessor


def main():
    """Generates peptides using a trained WGAN-GP model.

    This function parses command-line arguments, loads the trained generator model
    from a specified checkpoint, initializes the data processor and latent noise
    generator, generates peptide sequences for each HLA type, and saves the
    results to a file.
    """
    parser = argparse.ArgumentParser(description="Generate peptides using trained WGAN-GP model")
    parser.add_argument(
        "--model_dir", type=str, required=True, help="Directory containing model checkpoints and config"
    )
    parser.add_argument(
        "--checkpoint", type=str, default="latest.pt", help="Checkpoint filename to load (default: latest.pt)"
    )
    parser.add_argument("--hla_file", type=str, required=True, help="File containing HLA types (one per line)")
    parser.add_argument("--samples_per_condition", type=int, default=100, help="Number of samples per HLA type")
    parser.add_argument("--output_path", type=str, default="generated_peptides.txt", help="Output file path")

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(levelname)s] %(message)s")
    logger = logging.getLogger(__name__)

    model_config_path = Path(args.model_dir) / "config.yaml"
    if model_config_path.exists():
        logger.info(f"Loading model config from: {model_config_path}")
        cfg = OmegaConf.load(model_config_path)
    else:
        with initialize(version_base=None, config_path="../conf"):
            cfg = compose(config_name="wgangp_config")

    OmegaConf.set_struct(cfg, False)
    cfg.model_dir = args.model_dir
    cfg.checkpoint = args.checkpoint
    cfg.hla_file = args.hla_file
    cfg.samples_per_condition = args.samples_per_condition
    OmegaConf.set_struct(cfg, True)

    logger.info("Loading wgangp_config")
    logger.info(f"Model directory: {args.model_dir}")
    logger.info(f"Checkpoint: {args.checkpoint}")
    logger.info(f"HLA file: {args.hla_file}")
    logger.info(f"Samples per condition: {args.samples_per_condition}")
    logger.info(f"Output path: {args.output_path}")

    if hasattr(cfg, "seed") and cfg.seed is not None:
        logger.info(f"Setting seed to {cfg.seed}")
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        torch.cuda.manual_seed_all(cfg.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    logger.info("Initializing data processor...")
    processor = DataProcessor.from_files(cfg.pseudo_file)

    logger.info(f"Loading HLA types from file: {cfg.hla_file}")
    with open(cfg.hla_file) as f:
        hla_types = [line.strip() for line in f if line.strip()]
    logger.info(f"Loaded {len(hla_types)} HLA types from file")

    peptide_len = OmegaConf.select(cfg, "models.generator.seq_len", default=9)
    hla_len = OmegaConf.select(cfg, "models.generator.hla_len", default=34)
    logger.info(f"Using peptide length: {peptide_len}, HLA length: {hla_len}")

    logger.info("Creating noise generator...")
    latent, noise_type = instantiate(cfg.latent)

    logger.info("Creating generator model...")
    alphabet_size = len(processor.peptide_tokenizer)

    cfg.models.generator.seq_len = peptide_len
    cfg.models.generator.hla_len = hla_len
    cfg.models.generator.alphabet_size = alphabet_size
    cfg.models.generator.z_dim = cfg.latent.z_dim  # noise_gen.dim
    generator = instantiate(cfg.models.generator)
    generator.to(dist_utils.device())

    num_params = sum(p.numel() for p in generator.parameters())
    logger.info(f"Generator parameter count: {num_params:,}")

    model_dir = Path(cfg.model_dir)
    checkpoint_name = cfg.checkpoint

    checkpoint_path = model_dir / checkpoint_name

    if checkpoint_path.exists():
        logger.info(f"Loading generator from checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=dist_utils.device())
        generator.load_state_dict(checkpoint["generator_state_dict"])

    else:
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    generator.eval()

    samples_per_condition = args.samples_per_condition
    batch_size = OmegaConf.select(cfg, "batch_size", default=64)

    total_samples = len(hla_types) * samples_per_condition
    logger.info(
        f"Generating {samples_per_condition} samples for each of {len(hla_types)} HLA types (total: {total_samples})"
    )

    generated_sequences = []
    generated_hla = []

    def noise_generator(n: int, batch_size: int, device: torch.device) -> torch.Tensor:
        """Generates noise samples from the latent space.

        Args:
            n: Number of samples to generate.
            batch_size: Batch size to use for generation.
            device: Device to which the generated samples will be moved.

        Returns:
            A tensor of shape (n, z_dim) containing the generated noise samples.

        Raises:
            ValueError: If the noise type is not 'classical' or 'quantum'.
        """
        if noise_type == "classical" and callable(latent):
            return latent(n, device=device)
        if noise_type == "quantum" and isinstance(latent, Iterator):
            n1 = n // batch_size
            remaining_samples = n % batch_size
            a = []
            for _ in range(n1):
                batch = next(latent)
                assert isinstance(batch, torch.Tensor)
                a.append(batch)
            if remaining_samples > 0:
                batch = next(latent)
                assert isinstance(batch, torch.Tensor)
                a.append(batch[:remaining_samples])
            return torch.cat(a).to(device=device, dtype=torch.float)
        raise ValueError(f"Invalid noise type: {noise_type}. Expected 'classical' or 'quantum'.")

    with torch.no_grad():
        for hla_idx, hla_type in enumerate(hla_types):
            num_batches = (samples_per_condition + batch_size - 1) // batch_size

            for batch_idx in range(num_batches):
                current_batch_size = min(batch_size, samples_per_condition - batch_idx * batch_size)

                noise = noise_generator(current_batch_size, batch_size=batch_size, device=dist_utils.device())

                hla_tokens = processor.hla_tokenizer.encode(hla_type, hla_len, use_pseudo=True)
                hla_tensor = hla_tokens.unsqueeze(0).repeat(current_batch_size, 1).to(dist_utils.device())

                logits = generator(noise, hla_tensor)
                tokens = logits.argmax(dim=-1)

                for i in range(current_batch_size):
                    sequence_tokens = tokens[i].cpu().numpy()
                    sequence = processor.peptide_tokenizer.decode(sequence_tokens)
                    generated_sequences.append(sequence)
                    generated_hla.append(hla_type)

    logger.info(f"Saving generated sequences to: {args.output_path}")

    with open(args.output_path, "w") as f:
        for seq, hla in zip(generated_sequences, generated_hla):
            f.write(f"{seq}\t{hla}\n")

    logger.info(f"Generated {len(generated_sequences)} peptides")
    logger.info("Inference completed successfully")


if __name__ == "__main__":
    main()
