# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Autoregressive hand-pose video inference."""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Protocol

import torch
import torch.nn.functional as F

ACTION_DIM = 57
CHUNK_SIZE = 16


class VideoBackend(Protocol):
    def generate(
        self,
        frame: torch.Tensor,
        episode_frame: torch.Tensor,
        actions: torch.Tensor,
        prompt: str,
        seed: int,
        num_steps: int,
        guidance: float,
        episode_guidance: float,
        shift: float,
        sigma_max: float,
    ) -> torch.Tensor:
        """Return RGB float [3,17,H,W] in [0,1] from uint8 [3,1,H,W]."""

    def check_video(self, index: int, frames: torch.Tensor) -> torch.Tensor:
        """Apply the runtime's output guardrail to delivered frames."""


class DistributedCheckpointBackend:
    """Load a local distributed checkpoint with the bundled inference runtime."""

    def __init__(
        self,
        checkpoint: Path,
        config_file: Path,
        output_dir: Path,
        fps: int,
        image_size: str,
        vae_path: Path | None = None,
        processor_path: Path | None = None,
    ) -> None:
        self.fps = fps
        self.image_size = image_size
        if vae_path is None or not vae_path.is_file():
            raise FileNotFoundError("A local video decoder weight file is required")
        from .runtime.inference.common import init
        init.init_script()
        from .runtime.inference import action as action_module
        from .runtime.inference import args as args_module
        from .runtime.inference import inference as inference_module
        self.build_action_batch = action_module.build_action_batch
        self.build_episode_condition_cfg_postprocess = action_module.build_episode_condition_cfg_postprocess
        self.finalize_data_batch = inference_module._finalize_data_batch
        self.model_mode = args_module.ModelMode.FORWARD_DYNAMICS
        overrides = [
            f"model.config.tokenizer.vae_path={vae_path}",
            "model.config.tokenizer.bucket_name=",
        ]
        if processor_path is not None:
            overrides.extend(
                [
                    "model.config.vlm_config.tokenizer.repository=null",
                    "model.config.vlm_config.tokenizer.revision=null",
                    f"model.config.vlm_config.tokenizer.tokenizer_type={processor_path}",
                ]
            )
        setup = args_module.OmniSetupOverrides(
            checkpoint_path=str(checkpoint),
            config_file=str(config_file),
            output_dir=output_dir,
            experiment_overrides=overrides,
            guardrails=False,
            dp_shard_size=1,
            dp_replicate_size=1,
            cp_size=1,
            cfgp_size=1,
            use_torch_compile=False,
        ).build_setup()
        init.init_output_dir(setup.output_dir)
        self.pipe = setup.get_inference_cls().create(setup)
        if self.pipe.num_replicas != 1 or self.pipe.index_in_replica != 0:
            raise ValueError("This command requires one inference process; run with a single GPU")
        config = self.pipe.model.config
        if not config.action_gen or config.max_action_dim < ACTION_DIM:
            raise ValueError("Checkpoint must support at least 57 hand-pose action dimensions")
        if not getattr(config.diffusion_expert_config, "enable_episode_condition_null", False):
            raise ValueError("Fixed episode conditioning requires enable_episode_condition_null=True")

    @torch.inference_mode()
    def generate(
        self,
        frame: torch.Tensor,
        episode_frame: torch.Tensor,
        actions: torch.Tensor,
        prompt: str,
        seed: int,
        num_steps: int,
        guidance: float,
        episode_guidance: float,
        shift: float,
        sigma_max: float,
    ) -> torch.Tensor:
        model = self.pipe.model
        if frame.ndim != 4 or frame.shape[:2] != (3, 1) or frame.dtype != torch.uint8:
            raise ValueError("Expected RGB uint8 conditioning frame [3,1,H,W]")
        if episode_frame.shape != frame.shape or episode_frame.dtype != torch.uint8:
            raise ValueError("Fixed episode frame must match the rolling RGB frame")
        self.pipe._run_text_guardrail("hand_pose_rollout", prompt)
        padded_actions = F.pad(actions.float(), (0, model.config.max_action_dim - ACTION_DIM))
        batch = self.build_action_batch(
            video=frame,
            action=padded_actions,
            raw_action_dim=ACTION_DIM,
            prompt=prompt,
            view_point="ego_view",
            domain_name="hand_pose",
            model_mode=self.model_mode,
            action_chunk_size=CHUNK_SIZE,
            fps=self.fps,
            resolution=self.image_size,
            input_video_key=model.input_video_key,
            device="cuda",
            preserve_input_resolution=True,
            episode_condition_frame=episode_frame,
            drop_episode_condition=False,
        )
        batch = self.finalize_data_batch(batch, batch_size=1, model=model)
        distilled = model.config.fixed_step_sampler_config is not None
        outputs = model.generate_samples_from_batch(
            batch,
            sampler=model.fixed_step_sampler if distilled else None,
            guidance=1.0 if distilled else guidance,
            seed=[seed],
            n_sample=1,
            num_steps=num_steps,
            shift=shift,
            sigma_max=sigma_max,
            normalize_cfg=False,
            velocity_postprocess_builder=self.build_episode_condition_cfg_postprocess(
                episode_guidance=episode_guidance
            ),
        )
        return ((1 + model.decode(outputs["vision"][0])) / 2).clamp(0, 1)[0]

    def check_video(self, index: int, frames: torch.Tensor) -> torch.Tensor:
        checked = self.pipe._run_video_guardrail(f"hand_pose_chunk_{index:04d}", frames.float() / 255)
        return (checked.clamp(0, 1) * 255).round().to(torch.uint8).cpu()


@dataclass(frozen=True)
class VideoChunk:
    index: int
    seed: int
    frames: torch.Tensor
    prompt: str
    source_frame_start: int
    source_frame_end: int


def stream_rollout(
    backend: VideoBackend,
    chunks,
    *,
    prompt: str | None = None,
    seed: int = 0,
    num_steps: int = 30,
    guidance: float = 1.0,
    episode_guidance: float = 1.0,
    shift: float = 10.0,
    sigma_max: float = 80.0,
) -> Iterator[VideoChunk]:
    frame = None
    episode_frame = None
    previous_end = None
    previous_time = None
    for index, chunk in enumerate(chunks):
        if index == 0:
            frame = chunk["first_frame"]
            if frame is None:
                raise ValueError("First chunk requires an observation")
            episode_frame = frame.clone()
        elif chunk["first_frame"] is not None:
            raise ValueError("Later chunks must not include observations")
        if previous_end is not None and (
            chunk["source_frame_start"] != previous_end or abs(chunk["start_timestamp"] - previous_time) > 2e-4
        ):
            raise ValueError("Action chunks must be continuous")
        actions = chunk["action"]
        if (
            actions.shape != (CHUNK_SIZE, ACTION_DIM)
            or not torch.isfinite(actions).all()
            or actions.min() < -1
            or actions.max() > 1
        ):
            raise ValueError("Expected normalized finite actions [16,57] in [-1,1]")
        caption = chunk["ai_caption"] if prompt is None else prompt
        assert episode_frame is not None
        with torch.inference_mode():
            clip = backend.generate(
                frame,
                episode_frame,
                actions,
                caption,
                seed + index,
                num_steps,
                guidance,
                episode_guidance,
                shift,
                sigma_max,
            )
        if clip.shape != (3, CHUNK_SIZE + 1, *frame.shape[-2:]) or not torch.isfinite(clip).all():
            raise ValueError(f"Backend returned invalid video shape or values: {tuple(clip.shape)}")
        clip = clip.clamp(0, 1)
        # The model's decoded tail remains the next condition; output filtering
        # only changes the frames delivered to the video writer.
        new_frame = (clip[:, -1:] * 255).round().to(torch.uint8).cpu().clone()
        frames = (clip[:, 1:] * 255).round().to(torch.uint8).cpu()
        if index == 0:
            frames = torch.cat((frame.cpu(), frames), dim=1)
        frames = backend.check_video(index, frames)
        frame = new_frame
        previous_end = chunk["source_frame_end"]
        previous_time = chunk["end_timestamp"]
        yield VideoChunk(index, seed + index, frames, caption, chunk["source_frame_start"], previous_end)
    if frame is None:
        raise ValueError("No action chunks supplied")
