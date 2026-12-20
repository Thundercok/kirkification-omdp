"""HuggingFace Diffusers LoRA fine-tuning wrapper for OMDP analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from peft import LoraConfig, get_peft_model
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm.auto import tqdm
from transformers import AutoTokenizer, CLIPTextModel

from omdp.config import OMDPConfig
from omdp.logging import setup_logger
from omdp.utils.common import ensure_dirs, get_device

logger = setup_logger("omdp.train")


class DiffusionDataset(Dataset):
    """Loads image-caption pairs from metadata.jsonl for diffusion training."""

    def __init__(self, data_dir: str | Path, tokenizer: Any, resolution: int = 512):
        self.data_dir = Path(data_dir)
        self.tokenizer = tokenizer
        self.resolution = resolution
        self.entries: list[dict[str, Any]] = []

        jsonl_path = self.data_dir / "metadata.jsonl"
        if not jsonl_path.exists():
            raise FileNotFoundError(f"metadata.jsonl not found in: {self.data_dir}")

        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.entries.append(json.loads(line))

        self.transform = transforms.Compose(
            [
                transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.CenterCrop(resolution),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ]
        )

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        entry = self.entries[idx]
        img_path = self.data_dir / entry["file_name"]

        try:
            image = Image.open(img_path).convert("RGB")
            pixel_values = self.transform(image)
        except Exception as exc:
            logger.warning("Error loading %s: %s. Replacing with zero tensor.", img_path, exc)
            pixel_values = torch.zeros((3, self.resolution, self.resolution))

        caption = entry.get("text", "a professional portrait photograph")
        inputs = self.tokenizer(
            caption,
            max_length=self.tokenizer.model_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        return {
            "pixel_values": pixel_values,
            "input_ids": inputs.input_ids.squeeze(0),
        }


def train_lora(
    data_dir: str | Path,
    output_dir: str | Path,
    config: OMDPConfig,
    max_steps_override: int | None = None,
) -> dict[str, Any]:
    """Execute LoRA fine-tuning on a single mixed dataset split."""
    train_cfg = config.training
    base_model = train_cfg.base_model
    resolution = train_cfg.resolution
    batch_size = train_cfg.train_batch_size
    grad_accum_steps = train_cfg.gradient_accumulation_steps
    learning_rate = train_cfg.learning_rate
    max_train_steps = max_steps_override if max_steps_override is not None else train_cfg.max_train_steps

    device = get_device(config.project.device)
    out_path = Path(output_dir)
    ensure_dirs(out_path)

    logger.info("Target Device: %s | Base Model: %s", device, base_model)
    logger.info(
        "Training LoRA rank=%d, alpha=%d on '%s' -> '%s'",
        train_cfg.lora_rank,
        train_cfg.lora_alpha,
        data_dir,
        out_path,
    )

    tokenizer = AutoTokenizer.from_pretrained(base_model, subfolder="tokenizer")
    noise_scheduler = DDPMScheduler.from_pretrained(base_model, subfolder="scheduler")

    text_encoder = CLIPTextModel.from_pretrained(base_model, subfolder="text_encoder").to(device)
    vae = AutoencoderKL.from_pretrained(base_model, subfolder="vae").to(device)
    unet = UNet2DConditionModel.from_pretrained(base_model, subfolder="unet").to(device)

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)

    lora_config = LoraConfig(
        r=train_cfg.lora_rank,
        lora_alpha=train_cfg.lora_alpha,
        init_lora_weights="gaussian",
        target_modules=train_cfg.target_modules,
        lora_dropout=train_cfg.lora_dropout,
    )
    unet = get_peft_model(unet, lora_config)
    unet.print_trainable_parameters()

    dataset = DiffusionDataset(data_dir=data_dir, tokenizer=tokenizer, resolution=resolution)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    optimizer = torch.optim.AdamW(
        [p for p in unet.parameters() if p.requires_grad],
        lr=learning_rate,
        weight_decay=1e-2,
    )

    global_step = 0
    progress_bar = tqdm(total=max_train_steps, desc="LoRA Training Steps")
    unet.train()
    scaling_factor = 0.18215

    while global_step < max_train_steps:
        for batch in dataloader:
            pixel_values = batch["pixel_values"].to(device)
            input_ids = batch["input_ids"].to(device)

            with torch.no_grad():
                latents = vae.encode(pixel_values).latent_dist.sample() * scaling_factor
                noise = torch.randn_like(latents)
                timesteps = torch.randint(
                    0,
                    noise_scheduler.config.num_train_timesteps,
                    (latents.shape[0],),
                    device=device,
                ).long()
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
                encoder_hidden_states = text_encoder(input_ids)[0]

            model_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample
            loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")
            (loss / grad_accum_steps).backward()

            if (global_step + 1) % grad_accum_steps == 0 or (global_step + 1) == max_train_steps:
                torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

            global_step += 1
            progress_bar.update(1)
            progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})

            if global_step >= max_train_steps:
                break

    progress_bar.close()

    logger.info("Saving fine-tuned LoRA weights to: %s", out_path)
    unet.save_pretrained(str(out_path))

    train_metadata = {
        "base_model": base_model,
        "max_train_steps": max_train_steps,
        "learning_rate": learning_rate,
        "lora_rank": train_cfg.lora_rank,
        "lora_alpha": train_cfg.lora_alpha,
        "data_dir": str(data_dir),
        "output_dir": str(out_path),
    }
    (out_path / "training_config.json").write_text(
        json.dumps(train_metadata, indent=2), encoding="utf-8"
    )
    logger.info("LoRA training finished.")
    return train_metadata


def train_all_alphas(
    config: OMDPConfig,
    mixed_dir: str | Path | None = None,
    checkpoints_dir: str | Path | None = None,
    max_steps_override: int | None = None,
) -> list[dict[str, Any]]:
    """Train a LoRA checkpoint for every `alpha_*` split found in mixed_dir."""
    mixed_root = Path(mixed_dir or config.paths.mixed_dir)
    ckpt_root = Path(checkpoints_dir or config.paths.checkpoints_dir)

    alpha_dirs = sorted(p for p in mixed_root.glob("alpha_*") if p.is_dir())
    if not alpha_dirs:
        raise FileNotFoundError(f"No alpha_* split directories found in: {mixed_root}")

    results: list[dict[str, Any]] = []
    for alpha_dir in alpha_dirs:
        ckpt_out = ckpt_root / f"lora_{alpha_dir.name}"
        results.append(
            train_lora(
                data_dir=alpha_dir,
                output_dir=ckpt_out,
                config=config,
                max_steps_override=max_steps_override,
            )
        )
    return results
