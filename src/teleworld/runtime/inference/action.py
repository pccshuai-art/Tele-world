# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

import torch

from teleworld.runtime.data.generator.action.action_processing import (
    ActionProcessingRecord,
    make_batched_action_processing_fields,
    pad_action_to_max_dim,
)
from teleworld.runtime.data.generator.action.domain_utils import EMBODIMENT_TO_RAW_ACTION_DIM, get_domain_id
from teleworld.runtime.data.generator.action.json_formatter import ActionPromptJsonFormatter
from teleworld.runtime.data.generator.action.transforms import (
    build_sequence_plan_from_mode,
    find_closest_target_size,
    reflection_pad_to_target,
)
from teleworld.runtime.inference.args import ModelMode
from teleworld.runtime.inference.vision import read_media_frames
from teleworld.runtime.utils import log
from teleworld.runtime.utils.generator.data_utils import get_vision_data_resolution


def _load_actions(
    action_path: Path | str | None,
    model_mode: ModelMode,
    action_chunk_size: int,
    max_action_dim: int,
    raw_action_dim: int | None,
) -> torch.Tensor:
    """Load actions from JSON (or zeros for policy mode and inverse dynamics mode). Returns padded action tensor."""
    match model_mode:
        case ModelMode.FORWARD_DYNAMICS:
            assert action_path is not None, "action_path is required for forward_dynamics mode"
            p = Path(str(action_path))
            raw = torch.tensor(json.loads(p.read_text()), dtype=torch.float32)
            raw_dim = raw.shape[-1]
            assert raw_dim == raw_action_dim, (
                f"Raw action dimension from file ({raw_dim}) does not match expected dimension ({raw_action_dim})"
            )
            return pad_action_to_max_dim(raw, max_action_dim)
        case ModelMode.WAM | ModelMode.INVERSE_DYNAMICS:
            assert raw_action_dim is not None, "raw_action_dim is required for policy and inverse_dynamics modes"
            return torch.zeros(action_chunk_size, max_action_dim, dtype=torch.float32)
        case _:
            raise ValueError(f"Unsupported action model_mode: {model_mode}")


def _format_prompt(
    prompt: str,
    view_point: str,
    video: torch.Tensor,
    action: torch.Tensor,
    fps: torch.Tensor,
    image_size: torch.Tensor,
) -> str:
    """Helper function to build the action prompt with optional duration and resolution info."""
    data_dict = {
        "viewpoint": view_point,
        "ai_caption": prompt.strip(),
        "video": video,
        "action": action,
        "conditioning_fps": fps,
        "image_size": image_size,
    }
    prompt_json_formatter = ActionPromptJsonFormatter()
    ai_caption = prompt_json_formatter(data_dict)[prompt_json_formatter.caption_key]
    if isinstance(ai_caption, dict):
        ai_caption = json.dumps(ai_caption)
    return ai_caption


def build_action_batch(
    *,
    video: torch.Tensor,
    action: torch.Tensor,
    raw_action_dim: int,
    prompt: str,
    view_point: str,
    domain_name: str,
    model_mode: ModelMode,
    action_chunk_size: int,
    fps: int,
    resolution: str | None = None,
    input_video_key: str,
    batch_size: int = 1,
    device: Any = "cuda",
    preserve_input_resolution: bool = False,
    episode_condition_frame: torch.Tensor | None = None,
    drop_episode_condition: bool = False,
) -> dict:
    """Build an Action data batch from pre-loaded video and action tensors."""
    if episode_condition_frame is not None:
        if episode_condition_frame.ndim != 4 or episode_condition_frame.shape[:2] != (3, 1):
            raise ValueError(
                "episode_condition_frame must have shape [3,1,H,W], "
                f"got {tuple(episode_condition_frame.shape)}"
            )
    target_frames = action_chunk_size + 1
    _, num_frames, h, w = video.shape

    if num_frames < target_frames:
        pad = video[:, -1:].repeat(1, target_frames - num_frames, 1, 1)
        video = torch.cat([video, pad], dim=1)
    elif num_frames > target_frames:
        video = video[:, :target_frames]

    if preserve_input_resolution:
        video_padded = video
        episode_condition_padded = episode_condition_frame
        padded_image_size = torch.tensor([h, w, h, w], dtype=torch.float32)
        if episode_condition_padded is not None and episode_condition_padded.shape[-2:] != (h, w):
            raise ValueError(
                "episode_condition_frame must be [3,1,H,W] and match video when preserving resolution, "
                f"got {tuple(episode_condition_padded.shape)} vs video H,W={(h, w)}"
            )
    else:
        if resolution is None:
            resolution = get_vision_data_resolution((h, w))

        target_w, target_h = find_closest_target_size(h, w, resolution)
        pad_dict: dict[str, Any] = {"video": video}
        pad_keys = ["video"]
        if episode_condition_frame is not None:
            pad_dict["episode_condition_frame"] = episode_condition_frame
            pad_keys.append("episode_condition_frame")
        reflection_pad_to_target(
            pad_dict, pad_keys, keep_aspect_ratio=True, target_w=target_w, target_h=target_h
        )
        video_padded = pad_dict["video"]
        episode_condition_padded = pad_dict.get("episode_condition_frame")
        padded_image_size = pad_dict["image_size"]

    sequence_plan = build_sequence_plan_from_mode(
        mode=model_mode.value,
        video_length=target_frames,
        action_length=action_chunk_size,
        has_text=True,
    )
    if episode_condition_padded is not None:
        sequence_plan.episode_condition_item_index = 0
        sequence_plan.chunk_condition_item_index = 1
        sequence_plan.drop_episode_condition = drop_episode_condition

    vision_items = (
        [episode_condition_padded, video_padded] if episode_condition_padded is not None else [video_padded]
    )

    ai_caption = _format_prompt(
        prompt=prompt,
        view_point=view_point,
        video=video_padded,
        action=action,
        fps=torch.tensor(fps, dtype=torch.float32),
        image_size=padded_image_size,
    )

    action_processing_record = ActionProcessingRecord(
        raw_action_dim=raw_action_dim,
        action_normalizer=None,
    )

    return {
        input_video_key: [list(vision_items) for _ in range(batch_size)],
        "action": [[action]] * batch_size,
        **make_batched_action_processing_fields(action_processing_record, batch_size),
        "mode": [model_mode.value] * batch_size,
        "ai_caption": [ai_caption] * batch_size,
        "prompt": [prompt] * batch_size,
        "conditioning_fps": [torch.tensor(fps, dtype=torch.float32)] * batch_size,
        "image_size": padded_image_size.unsqueeze(0).to(device=device),
        "domain_id": [torch.tensor(get_domain_id(domain_name), dtype=torch.long)] * batch_size,
        "sequence_plan": [replace(sequence_plan) for _ in range(batch_size)],
    }


def build_episode_condition_cfg_postprocess(*, episode_guidance: float) -> Callable[..., Any] | None:
    """Build per-step CFG that drops only the fixed episode-first-frame condition."""
    if episode_guidance == 1.0:
        return None

    def builder(*, model, net, cond_tokens, sequence_plans, gen_data_clean):
        if not any(plan.episode_condition_item_index is not None for plan in sequence_plans):
            log.warning(
                "episode_guidance != 1.0 but the batch has no episode condition; using one inference branch"
            )
            return None
        null_plans = [
            replace(
                plan,
                drop_episode_condition=plan.episode_condition_item_index is not None,
                corrupt_chunk_condition=False,
            )
            for plan in sequence_plans
        ]

        def postprocess(cond_v, noise_x, timestep):
            null_v = model._get_velocity(
                net=net,
                noise_x=noise_x,
                timestep=timestep,
                text_tokens=cond_tokens,
                sequence_plans=null_plans,
                gen_data_clean=gen_data_clean,
                skip_text_tokens=False,
                has_noisy_actions=False,
            )
            return [
                null_i + episode_guidance * (cond_i - null_i)
                for cond_i, null_i in zip(cond_v, null_v, strict=True)
            ]

        return postprocess

    return builder


def get_action_sample_data(
    model_config: Any,
    *,
    batch_size: int,
    prompt: str,
    vision_path: Path,
    model_mode: ModelMode,
    action_path: Path | None,
    domain_name: str,
    view_point: str = "ego_view",
    resolution: str,
    action_chunk_size: int,
    max_action_dim: int,
    fps: int,
    device: Any,
) -> dict:
    """Load observation image/video + optional actions and build an Action inference batch."""
    domain_name = domain_name.lower().strip()
    if domain_name not in EMBODIMENT_TO_RAW_ACTION_DIM:
        raise ValueError(
            f"invalid domain_name {domain_name!r}; expected one of {sorted(EMBODIMENT_TO_RAW_ACTION_DIM.keys())}"
        )

    raw_action_dim = EMBODIMENT_TO_RAW_ACTION_DIM[domain_name]
    frames, _ = read_media_frames(Path(vision_path), max_frames=action_chunk_size + 1)
    assert action_path is not None or raw_action_dim is not None, (
        "Either action_path or raw_action_dim must be provided"
    )
    action = _load_actions(action_path, model_mode, action_chunk_size, max_action_dim, raw_action_dim)

    return build_action_batch(
        video=frames,
        action=action,
        raw_action_dim=raw_action_dim,
        prompt=prompt,
        view_point=view_point,
        domain_name=domain_name,
        model_mode=model_mode,
        action_chunk_size=action_chunk_size,
        fps=fps,
        resolution=resolution,
        input_video_key=model_config.input_video_key,
        batch_size=batch_size,
        device=device,
    )
