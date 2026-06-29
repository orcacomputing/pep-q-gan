import os
import random

import hydra
import numpy as np
import tensorflow as tf
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from pepqgan import dist_utils, logger
from pepqgan.data import PeptideDataset
from pepqgan.tokeniser import DataProcessor
from pepqgan.train_utils import WGANGPTrainer


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig):
    """Train a WGAN-GP model for peptide generation using Hydra configuration.

    This function configures logging and seeds, pre-processes training peptide data,
    instantiates the generator, discriminator, and noise source according to the
    configuration, sets up the PyTorch DataLoader, and runs the WGAN-GP training loop.

    Args:
        cfg: DictConfig containing the experiment configurations.
    """
    hydra_cfg = HydraConfig.get()
    output_dir = hydra_cfg.runtime.output_dir
    logger.configure(output_dir)

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        # Restrict TensorFlow to only allocate 1GB of memory on the first GPU
        try:
            tf.config.set_logical_device_configuration(
                gpus[0], [tf.config.LogicalDeviceConfiguration(memory_limit=4096)]
            )
            logical_gpus = tf.config.list_logical_devices("GPU")
            print(len(gpus), "Physical GPUs,", len(logical_gpus), "Logical GPUs")
        except RuntimeError as e:
            # Virtual devices must be set before GPUs have been initialized
            print(e)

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

    logger.info(f"Reading training data from: {cfg.train_data}")
    seqs, y, hla = processor.read_data(cfg.train_data, skip_header=True)

    if cfg.hla_type is not None:
        logger.info("Parsing and filtering by HLA types...")
        hla_types = [h.strip() for h in cfg.hla_type.split(",") if h.strip()]

        seqs, y, hla = processor.filter_by_hla_types(seqs, y, hla, hla_types)

        logger.info(f"Training on HLA types: {hla_types}")
        logger.info(f"Training samples after filtering: {len(seqs)}")

    else:
        logger.info("No HLA type filtering applied.")

    peptide_len, hla_len = processor.get_max_lengths(seqs, hla)
    logger.info(f"Max peptide length: {peptide_len}, Max HLA length: {hla_len}")

    logger.info("Creating noise generator...")
    latent, noise_type = instantiate(cfg.latent)

    logger.info("Creating models...")
    alphabet_size = len(processor.peptide_tokenizer)

    cfg.models.generator.seq_len = peptide_len
    cfg.models.generator.hla_len = hla_len
    cfg.models.generator.alphabet_size = alphabet_size
    cfg.models.generator.z_dim = cfg.latent.z_dim  # noise_gen.dim
    generator = instantiate(cfg.models.generator)
    generator.to(dist_utils.device())

    num_params = sum(p.numel() for p in generator.parameters())
    logger.info(f"Generator parameter count: {num_params:,}")

    cfg.models.discriminator.seq_len = peptide_len
    cfg.models.discriminator.hla_len = hla_len
    cfg.models.discriminator.alphabet_size = alphabet_size
    discriminator = instantiate(cfg.models.discriminator)
    discriminator.to(dist_utils.device())

    num_params = sum(p.numel() for p in discriminator.parameters())
    logger.info(f"Discriminator parameter count: {num_params:,}")

    config_path = os.path.join(output_dir, "config.yaml")
    with open(config_path, "w") as f:
        OmegaConf.save(cfg, f)
    logger.info(f"Config saved to: {config_path}")

    logger.info("Creating train dataset...")
    train_dataset = PeptideDataset(
        seqs, y, hla, processor.peptide_tokenizer, processor.hla_tokenizer, peptide_len, hla_len
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=4,
        prefetch_factor=2,
        drop_last=True,
        persistent_workers=True,
    )
    logger.info(f"Number of training samples: {len(train_dataset)}")

    trainer = WGANGPTrainer(
        generator=generator,
        discriminator=discriminator,
        latent=latent,
        noise_type=noise_type,
        data=train_loader,
        batch_size=cfg.batch_size,
        learning_rate=cfg.training.learning_rate,
        model_dir=output_dir,
        discriminator_iterations=cfg.training.discriminator_iterations,
        weight_decay=cfg.training.weight_decay,
        max_steps=cfg.training.max_steps,
        gradient_penalty=cfg.training.gradient_penalty,
        log_interval=cfg.training.log_interval,
        save_interval=cfg.training.save_interval,
    )
    trainer.run_loop()


if __name__ == "__main__":
    main()
