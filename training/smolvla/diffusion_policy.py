"""Image-conditioned Diffusion Policy for NormaCore joint actions."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import Tensor, nn

from smolvla.normalize import normalize_action, normalize_state, unnormalize_action
from smolvla.stats import load_stats, save_stats


@dataclass(frozen=True)
class DiffusionPolicyConfig:
    n_joints: int
    image_keys: tuple[str, ...]
    horizon: int = 16
    diffusion_steps: int = 100
    image_size: int = 96
    widths: tuple[int, ...] = (64, 128, 256)

    def __post_init__(self) -> None:
        if self.n_joints < 1 or self.horizon < 1:
            raise ValueError("Joint count and action horizon must be positive")
        if self.diffusion_steps < 2 or self.image_size < 16:
            raise ValueError("Use at least two diffusion steps and an image size of at least 16")
        if len(self.widths) < 2 or any(width < 8 or width % 8 for width in self.widths):
            raise ValueError("Use at least two U-Net widths, each a positive multiple of eight")


class CameraEncoder(nn.Module):
    """Compress each view to learned keypoints and global visual features."""

    output_dim = 96

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2),
            nn.GroupNorm(8, 32),
            nn.Mish(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.Mish(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.Mish(),
        )
        self.keypoints = nn.Conv2d(64, 16, 1)

    def forward(self, image: Tensor) -> Tensor:
        features = self.features(image)
        keypoints = self.keypoints(features).float()
        height, width = keypoints.shape[-2:]
        probabilities = keypoints.flatten(2).softmax(dim=-1).reshape_as(keypoints)
        x = torch.linspace(-1, 1, width, device=image.device)
        y = torch.linspace(-1, 1, height, device=image.device)
        keypoint_x = probabilities.sum(dim=-2) @ x
        keypoint_y = probabilities.sum(dim=-1) @ y
        pooled = features.mean(dim=(-2, -1))
        return torch.cat((keypoint_x, keypoint_y, pooled), dim=-1)


class ConditionalBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, cond_dim: int) -> None:
        super().__init__()
        groups = min(8, out_channels // 2)
        self.input = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, 5, padding=2),
            nn.GroupNorm(groups, out_channels),
        )
        self.film = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, 2 * out_channels))
        self.output = nn.Sequential(
            nn.Mish(),
            nn.Conv1d(out_channels, out_channels, 5, padding=2),
            nn.GroupNorm(groups, out_channels),
            nn.Mish(),
        )
        self.residual = (
            nn.Identity() if in_channels == out_channels else nn.Conv1d(in_channels, out_channels, 1)
        )

    def forward(self, x: Tensor, condition: Tensor) -> Tensor:
        scale, bias = self.film(condition).unsqueeze(-1).chunk(2, dim=1)
        hidden = self.input(x) * (1 + scale) + bias
        return self.residual(x) + self.output(hidden)


class ConditionalUNet(nn.Module):
    """FiLM-conditioned 1D U-Net over the action horizon."""

    def __init__(self, n_joints: int, widths: tuple[int, ...], obs_dim: int) -> None:
        super().__init__()
        time_dim = 64
        cond_dim = obs_dim + time_dim
        self.register_buffer("frequencies", torch.exp(torch.linspace(0, -math.log(10000), time_dim // 2)))
        self.time_encoder = nn.Sequential(
            nn.Linear(time_dim, 4 * time_dim), nn.Mish(), nn.Linear(4 * time_dim, time_dim),
        )
        self.input = nn.Conv1d(n_joints, widths[0], 1)
        levels = list(zip(widths, widths[1:]))
        self.encoders = nn.ModuleList(ConditionalBlock(shallow, shallow, cond_dim) for shallow, _ in levels)
        self.down = nn.ModuleList(nn.Conv1d(shallow, deep, 4, stride=2, padding=1) for shallow, deep in levels)
        self.middle = ConditionalBlock(widths[-1], widths[-1], cond_dim)
        self.up = nn.ModuleList(
            nn.ConvTranspose1d(deep, shallow, 4, stride=2, padding=1)
            for shallow, deep in reversed(levels)
        )
        self.decoders = nn.ModuleList(
            ConditionalBlock(2 * shallow, shallow, cond_dim) for shallow, _ in reversed(levels)
        )
        self.output = nn.Conv1d(widths[0], n_joints, 1)
        self.stride = 2 ** len(levels)

    def forward(self, actions: Tensor, timestep: Tensor, observation: Tensor) -> Tensor:
        phases = timestep[:, None] * self.frequencies
        time_features = self.time_encoder(torch.cat((phases.sin(), phases.cos()), dim=-1))
        condition = torch.cat((observation, time_features), dim=-1)

        horizon = actions.size(1)
        x = F.pad(actions.transpose(1, 2), (0, -horizon % self.stride), mode="replicate")
        x = self.input(x)
        skips = []
        for encoder, downsample in zip(self.encoders, self.down):
            x = encoder(x, condition)
            skips.append(x)
            x = downsample(x)
        x = self.middle(x, condition)
        for upsample, decoder, skip in zip(self.up, self.decoders, reversed(skips)):
            x = decoder(torch.cat((upsample(x), skip), dim=1), condition)
        return self.output(x)[..., :horizon].transpose(1, 2)


class DiffusionPolicy(nn.Module):
    def __init__(self, config: DiffusionPolicyConfig, stats: dict[str, Tensor]) -> None:
        super().__init__()
        self.config = config
        self.cameras = nn.ModuleList(CameraEncoder() for _ in config.image_keys)
        obs_dim = stats["state_mean"].numel() + len(config.image_keys) * CameraEncoder.output_dim
        self.denoiser = ConditionalUNet(config.n_joints, config.widths, obs_dim)
        for name in ("state_mean", "state_std", "action_mean", "action_std"):
            self.register_buffer(name, stats[name].detach().clone(), persistent=False)

        # Cosine DDPM, corresponding to CDP's squaredcos_cap_v2 schedule.
        t = torch.linspace(0, 1, config.diffusion_steps + 1, dtype=torch.float64)
        alpha_bar = torch.cos((t + 0.008) / 1.008 * math.pi / 2).square()
        betas = (1 - alpha_bar[1:] / alpha_bar[:-1]).clamp(max=0.999)
        self.register_buffer("alpha_bar", (1 - betas).cumprod(dim=0).float(), persistent=False)

    def _stats(self) -> dict[str, Tensor]:
        return {
            "state_mean": self.state_mean,
            "state_std": self.state_std,
            "action_mean": self.action_mean,
            "action_std": self.action_std,
        }

    def _encode_observation(self, batch: dict[str, Tensor]) -> Tensor:
        state = normalize_state(batch["observation.state"], self._stats())
        features = [state]
        for key, encoder in zip(self.config.image_keys, self.cameras):
            image = F.interpolate(
                batch[key], size=(self.config.image_size, self.config.image_size),
                mode="bilinear", align_corners=False, antialias=True,
            )
            features.append(encoder(image))
        return torch.cat(features, dim=-1)

    def forward(self, batch: dict[str, Tensor]) -> Tensor:
        actions = normalize_action(batch["action"], self._stats())
        noise = torch.randn_like(actions)
        timestep = torch.randint(self.config.diffusion_steps, (len(actions),), device=actions.device)
        alpha_bar = self.alpha_bar[timestep, None, None]
        noisy_actions = alpha_bar.sqrt() * actions + (1 - alpha_bar).sqrt() * noise
        predicted_noise = self.denoiser(noisy_actions, timestep, self._encode_observation(batch))

        # A Parquet tail is padded with its own last action; exclude those targets from MSE.
        valid = ~batch["action_is_pad"].unsqueeze(-1)
        squared_error = (predicted_noise - noise).square().masked_fill(~valid, 0)
        return squared_error.sum() / (valid.sum() * actions.size(-1)).clamp_min(1)

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], inference_steps: int | None = None) -> Tensor:
        """Return a (batch, horizon, joints) chunk in the Parquet's goal_norm units."""
        if inference_steps is None:
            inference_steps = min(16, self.config.diffusion_steps)
        if not 1 <= inference_steps <= self.config.diffusion_steps:
            raise ValueError("Inference steps must be between 1 and diffusion_steps")

        observation = self._encode_observation(batch)
        actions = torch.randn(
            len(observation), self.config.horizon, self.config.n_joints, device=observation.device,
        )
        schedule = torch.linspace(
            self.config.diffusion_steps - 1, 0, inference_steps, device=actions.device,
        ).round().long()
        next_alphas = torch.cat((self.alpha_bar[schedule[1:]], self.alpha_bar.new_ones(1)))
        # Deterministic DDIM updates after sampling the initial Gaussian trajectory.
        for timestep, next_alpha in zip(schedule, next_alphas):
            alpha = self.alpha_bar[timestep]
            noise = self.denoiser(actions, timestep.expand(len(actions)), observation)
            original = (actions - (1 - alpha).sqrt() * noise) / alpha.sqrt()
            actions = next_alpha.sqrt() * original + (1 - next_alpha).sqrt() * noise
        return unnormalize_action(actions, self._stats())

    def save_pretrained(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.json").write_text(json.dumps(asdict(self.config), indent=2) + "\n")
        save_file(self.state_dict(), str(path / "model.safetensors"))
        save_stats(self._stats(), path / "stats.safetensors")

    @classmethod
    def from_pretrained(cls, path: str | Path) -> DiffusionPolicy:
        path = Path(path)
        config = json.loads((path / "config.json").read_text())
        config["image_keys"] = tuple(config["image_keys"])
        config["widths"] = tuple(config["widths"])
        model = cls(DiffusionPolicyConfig(**config), load_stats(path / "stats.safetensors"))
        model.load_state_dict(load_file(str(path / "model.safetensors")))
        return model.eval()
