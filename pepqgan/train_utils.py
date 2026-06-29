from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from . import dist_utils, logger

__all__ = ["GANTrainer", "WGANGPTrainer"]


class GANTrainer(ABC):
    def __init__(
        self,
        *,
        generator: nn.Module,
        discriminator: nn.Module,
        latent: Iterator[torch.Tensor],
        noise_type: str,
        data,
        batch_size: int,
        learning_rate: float,
        model_dir: str,
        discriminator_iterations: int = 1,
        log_interval: int = 20,
        save_interval: int = 100,
        warmup_steps: int = 100,
        max_steps: int | None = None,
        weight_decay: float = 0.0,
    ):

        self.generator = generator
        self.discriminator = discriminator
        self.data = data
        self.latent = latent
        self.noise_type = noise_type
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.model_dir = model_dir
        self.discriminator_iterations = discriminator_iterations
        self.log_interval = log_interval
        self.save_interval = save_interval
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.weight_decay = weight_decay

        self.global_step = 0
        self.epoch = 0
        self.data_iter = None
        self._reset_data_iterator()

        self.generator.train()
        self.discriminator.train()

        self._setup_optimizers()

    def noise_generator(self, n: int, device: torch.device) -> torch.Tensor:
        """Generates noise samples from the latent space.

        Args:
            n: Number of samples to generate.
            device: Device to which the generated samples will be moved.

        Returns:
            A tensor of shape (n, z_dim) containing the generated noise samples.

        Raises:
            ValueError: If the noise type is not 'classical' or 'quantum'.
        """
        if self.noise_type == "classical" and callable(self.latent):
            return self.latent(n, device=device)
        if self.noise_type == "quantum" and isinstance(self.latent, Iterator):
            n1 = n // self.batch_size
            remaining_samples = n % self.batch_size
            a = []
            for _ in range(n1):
                batch = next(self.latent)
                assert isinstance(batch, torch.Tensor)
                a.append(batch)
            if remaining_samples > 0:
                batch = next(self.latent)
                assert isinstance(batch, torch.Tensor)
                a.append(batch[:remaining_samples])
            return torch.cat(a).to(device=device, dtype=torch.float)
        raise ValueError(f"Invalid noise type: {self.noise_type}. Expected 'classical' or 'quantum'.")

    def _setup_optimizers(self):
        """Setup generator and discriminator optimizers."""
        g_param_groups = [
            {"params": [p for p in self.generator.parameters() if p.dim() != 1], "weight_decay": self.weight_decay},
            {"params": [p for p in self.generator.parameters() if p.dim() == 1], "weight_decay": 0.0},
        ]
        self.G_opt = torch.optim.AdamW(g_param_groups, lr=self.learning_rate, betas=(0.5, 0.999))

        d_param_groups = [
            {"params": [p for p in self.discriminator.parameters() if p.dim() != 1], "weight_decay": self.weight_decay},
            {"params": [p for p in self.discriminator.parameters() if p.dim() == 1], "weight_decay": 0.0},
        ]
        self.D_opt = torch.optim.AdamW(d_param_groups, lr=self.learning_rate, betas=(0.5, 0.999))

    def _reset_data_iterator(self):
        """Reset the data iterator and increment epoch counter."""
        self.data_iter = iter(self.data) if hasattr(self.data, "__iter__") else self.data

        if self.epoch > 0:
            logger.log_kv("epoch", self.epoch)
            logger.info(f"Starting epoch {self.epoch}...")

    def run_loop(self):
        logger.info("Training loop started...")

        while self.max_steps is None or self.global_step < self.max_steps:
            self.run_step()
            if self.global_step % self.log_interval == 0:
                logger.dump_kvs(step=self.global_step)
            if self.global_step % self.save_interval == 0:
                self.save_checkpoint()

        self.save_checkpoint()
        logger.info(f"Training completed {self.global_step} steps...")
        return

    def get_batch(self):
        """Get a batch from the data iterator, handling exhaustion by resetting."""
        while True:
            try:
                batch = next(self.data_iter)
                return (
                    batch[0].to(dist_utils.device()),  # peptide tensor
                    batch[1].to(dist_utils.device()),  # label tensor
                    batch[2].to(dist_utils.device()),  # hla tensor
                    batch[3],  # hla string (no .to() needed)
                )
            except StopIteration:
                self.epoch += 1
                self._reset_data_iterator()

    def run_step(self):
        self._set_discriminator_gradients(True)

        for _ in range(self.discriminator_iterations):
            self.discriminator.zero_grad()
            batch = self.get_batch()
            self.discriminator_forward_backward(batch)
            self.optimise(for_discriminator=True)

        self._set_discriminator_gradients(False)

        self.generator.zero_grad()
        batch = self.get_batch()
        self.generator_forward_backward(batch)
        self.optimise(for_discriminator=False)

        self.global_step += 1

    def _set_discriminator_gradients(self, requires_grad: bool):
        """Efficiently toggle discriminator gradient computation."""
        for p in self.discriminator.parameters():
            p.requires_grad_(requires_grad)

    @abstractmethod
    def generator_forward_backward(self, batch):
        raise NotImplementedError

    @abstractmethod
    def discriminator_forward_backward(self, batch):
        raise NotImplementedError

    def optimise(self, for_discriminator: bool):
        self._log_norms(for_discriminator)
        self._anneal_lr()

        if for_discriminator:
            self.D_opt.step()
        else:
            self.G_opt.step()

    def _log_norms(self, for_discriminator: bool):
        prefix = "disc_" if for_discriminator else ""
        model = self.discriminator if for_discriminator else self.generator

        grad_sq_sum = torch.tensor(0.0, device=next(model.parameters()).device)
        param_sq_sum = torch.tensor(0.0, device=next(model.parameters()).device)

        for p in model.parameters():
            param_sq_sum += (p**2).sum()
            if p.grad is not None:
                grad_sq_sum += (p.grad**2).sum()

        logger.log_kv_mean(f"{prefix}grad_norm", torch.sqrt(grad_sq_sum))
        logger.log_kv_mean(f"{prefix}param_norm", torch.sqrt(param_sq_sum))

    def _anneal_lr(self):
        D_lr = min(self.global_step / self.warmup_steps, 1.0) * self.learning_rate
        G_lr = min(self.global_step / self.warmup_steps, 1.0) * self.learning_rate
        [param_group.update({"lr": D_lr}) for param_group in self.D_opt.param_groups]
        [param_group.update({"lr": G_lr}) for param_group in self.G_opt.param_groups]
        logger.log_kv("disc_lr", D_lr)
        logger.log_kv("lr", G_lr)

    def save_checkpoint(self, save_latest=True):
        model_dir = Path(self.model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)

        checkpoint_path = model_dir / f"checkpoint_step_{self.global_step}.pt"

        checkpoint = {
            "global_step": self.global_step,
            "epoch": self.epoch,
            "generator_state_dict": self.generator.state_dict(),
            "discriminator_state_dict": self.discriminator.state_dict(),
            "G_optimizer_state_dict": self.G_opt.state_dict(),
            "D_optimizer_state_dict": self.D_opt.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
        }

        temp_path = checkpoint_path.with_suffix(".tmp")
        torch.save(checkpoint, temp_path)
        temp_path.replace(checkpoint_path)

        logger.info(f"Checkpoint saved at {checkpoint_path}")
        if save_latest:
            latest_path = model_dir / "latest.pt"
            latest_temp = latest_path.with_suffix(".tmp")
            torch.save(checkpoint, latest_temp)
            latest_temp.replace(latest_path)
            logger.info(f"Latest checkpoint saved at {latest_path}")

    def load_checkpoint(self, checkpoint_path):
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=dist_utils.device())

        self.global_step = checkpoint["global_step"]
        self.epoch = checkpoint["epoch"]
        self.generator.load_state_dict(checkpoint["generator_state_dict"])
        self.discriminator.load_state_dict(checkpoint["discriminator_state_dict"])
        self.G_opt.load_state_dict(checkpoint["G_optimizer_state_dict"])
        self.D_opt.load_state_dict(checkpoint["D_optimizer_state_dict"])

        if "torch_rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng_state"])

        logger.info(f"Checkpoint loaded from {checkpoint_path}")
        logger.info(f"Resumed at global_step={self.global_step}, epoch={self.epoch}")

    def load_latest_checkpoint(self):
        latest_path = Path(self.model_dir) / "latest.pt"
        if latest_path.exists():
            self.load_checkpoint(latest_path)
            return True
        else:
            logger.info("No latest checkpoint found")
            return False

    def resume_from_checkpoint(self, checkpoint_path=None):
        if checkpoint_path is not None:
            self.load_checkpoint(checkpoint_path)
            return True
        else:
            return self.load_latest_checkpoint()


class WGANGPTrainer(GANTrainer):
    def __init__(
        self,
        *,
        gradient_penalty: float = 10,
        use_hinge_loss: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.gradient_penalty = gradient_penalty
        self.use_hinge_loss = use_hinge_loss

    def generator_forward_backward(self, batch):
        real_idxs, _, hla_idxs, _ = batch

        z = self.noise_generator(real_idxs.size(0), device=dist_utils.device())
        fake_logits = self.generator(z, hla_idxs)
        fake = F.softmax(fake_logits, dim=-1)
        disc_output = self.discriminator(fake, hla_idxs)
        gan_loss = -disc_output.mean()

        loss = gan_loss

        loss.backward()

        n_elem = real_idxs.size(0)
        logger.log_kv_mean("gen_loss", gan_loss, n_elem)
        logger.log_kv_mean("loss", loss, n_elem)
        logger.log_kv_mean("gen_logits_entropy", -F.log_softmax(fake_logits, dim=-1).mean(), n_elem)

    def discriminator_forward_backward(self, batch):
        real_idxs, _, hla_idxs, _ = batch

        with torch.no_grad():
            z = self.noise_generator(real_idxs.size(0), device=dist_utils.device())
            fake_logits = self.generator(z, hla_idxs)
            fake = F.softmax(fake_logits, dim=-1).detach()
            real = F.one_hot(real_idxs, fake.size(-1)).to(fake.dtype)

        fake_logits = self.discriminator(fake, hla_idxs)
        real_logits = self.discriminator(real, hla_idxs)

        discriminator_loss = fake_logits.mean() - real_logits.mean()
        loss_name = "wass_loss"

        gp_loss = self._gradient_penalty(real, fake, hla_idxs)

        loss = discriminator_loss + (self.gradient_penalty * gp_loss)

        loss.backward()

        n_elem = real.size(0)
        logger.log_kv_mean(loss_name, discriminator_loss, n_elem)
        logger.log_kv_mean("gp_loss", gp_loss, n_elem)
        logger.log_kv_mean("disc_loss", loss, n_elem)
        logger.log_kv_mean("disc_p_real", real_logits.sigmoid().mean(), n_elem)
        logger.log_kv_mean("disc_p_fake", fake_logits.sigmoid().mean(), n_elem)
        logger.log_kv_mean("gen_logits_entropy", -F.log_softmax(fake_logits, dim=-1).mean(), n_elem)

    def _gradient_penalty(self, real: torch.Tensor, fake: torch.Tensor, hla: torch.Tensor) -> torch.Tensor:
        """Calculates the gradient penalty in a WGAN-GP.

        Args:
            real: Real data tensor.
            fake: Fake data tensor.
            hla: HLA tensor.

        Returns:
            Gradient penalty value.
        """
        batch_size = real.size(0)

        # Sample epsilon from the uniform distribution, with shape matching the data
        epsilon = torch.rand(batch_size, *tuple([1] * (len(real.shape) - 1)), device=real.device)
        epsilon = epsilon.expand_as(real)

        # Interpolation between real data and fake data.
        interp = (epsilon * real + (1.0 - epsilon) * fake).requires_grad_(True)

        mixed_scores = self.discriminator(interp, hla)

        grad_outputs = torch.ones_like(mixed_scores, device=real.device)

        # Compute Gradients
        gradients = torch.autograd.grad(
            outputs=mixed_scores,
            inputs=interp,
            grad_outputs=grad_outputs,
            create_graph=True,
            allow_unused=True,
        )[0]

        # Compute and return gradient norm
        dims = len(list(gradients.shape))
        grad_norm = gradients.norm(2, dim=list(range(1, dims)))
        return torch.mean((grad_norm - 1) ** 2)


def lr_schedule_linear_decay(step: int, warm_steps: int, max_steps: int) -> float:
    lr_mul = step / warm_steps if step < warm_steps else (max_steps - step) / (max_steps - warm_steps)
    return max(0, min(lr_mul, 1))


def normalize_allele(allele: str) -> str:
    """Convert allele format from HLA-A02:01 to HLA-A*02:01."""
    allele = allele.strip()

    if "*" in allele or not (allele.startswith("HLA-") and ":" in allele):
        return allele

    prefix, suffix = allele.split("-", 1)
    for i, char in enumerate(suffix):
        if not char.isalpha():
            return f"{prefix}-{suffix[:i]}*{suffix[i:]}"

    return allele
