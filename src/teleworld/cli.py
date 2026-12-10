# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Run fixed first-frame hand-pose video inference from teleworld episodes."""

import argparse
import json
import os
from pathlib import Path

import imageio.v2 as imageio
import torch

from .episode import TeleWorldEpisodeReader
from .rollout import CHUNK_SIZE, DistributedCheckpointBackend, stream_rollout


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True, help="One episode or one task directory")
    parser.add_argument("--checkpoint-path", type=Path, required=True, help="Local distributed model checkpoint")
    parser.add_argument("--config-file", type=Path, help="Matching JSON or YAML model config")
    parser.add_argument("--vae-path", type=Path, help="Local video decoder weights")
    parser.add_argument("--processor-path", type=Path, help="Local model processor and tokenizer directory")
    parser.add_argument("--output-dir", "-o", type=Path, required=True)
    parser.add_argument("--episode-indices", type=int, nargs="*")
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--max-chunks", type=int)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--image-size", choices=("480",), default="480")
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-steps", type=int, default=30)
    parser.add_argument("--guidance", type=float, default=1.0)
    parser.add_argument("--episode-guidance", type=float, default=1.0)
    parser.add_argument("--shift", type=float, default=10.0)
    parser.add_argument("--sigma-max", type=float, default=80.0)
    parser.add_argument(
        "--extrinsic-direction", choices=("source_to_reference", "reference_to_source"), default="source_to_reference"
    )
    parser.add_argument("--invalid-frame-policy", choices=("stop", "error"), default="stop")
    parser.add_argument("--save-chunks", action="store_true")
    args = parser.parse_args()
    if args.fps < 1 or args.num_steps < 1 or args.sigma_max <= 0:
        parser.error("fps, num-steps and sigma-max must be positive")
    if not 0 <= args.guidance <= 7 or not 0 <= args.episode_guidance <= 7:
        parser.error("guidance and episode-guidance must be within [0, 7]")
    if args.max_episodes is not None and args.max_episodes < 1 or args.max_chunks is not None and args.max_chunks < 1:
        parser.error("max-episodes and max-chunks must be positive")
    checkpoint = args.checkpoint_path.expanduser().resolve()
    if (checkpoint / "model").is_dir():
        checkpoint = checkpoint / "model"
    if not checkpoint.is_dir() or not (checkpoint / ".metadata").is_file() or not any(checkpoint.glob("*.distcp")):
        parser.error(f"Expected a local distributed checkpoint directory: {checkpoint}")
    args.checkpoint_path = checkpoint
    candidates = (checkpoint / "config.json", checkpoint.parent / "config.json")
    args.config_file = (
        args.config_file.expanduser().resolve()
        if args.config_file
        else next((p for p in candidates if p.is_file()), None)
    )
    if args.config_file is None or not args.config_file.is_file():
        parser.error("A matching config.json or --config-file is required")
    if args.vae_path:
        args.vae_path = args.vae_path.expanduser().resolve()
    else:
        args.vae_path = checkpoint.parent.parent / "wan22_vae" / "Wan2.2_VAE.pth"
    if not args.vae_path.is_file():
        parser.error(f"Local video decoder weights not found: {args.vae_path}; pass --vae-path")
    if args.processor_path is not None:
        args.processor_path = args.processor_path.expanduser().resolve()
        if not args.processor_path.is_dir() or not (args.processor_path / "processor_config.json").is_file():
            parser.error(f"Local processor directory is invalid: {args.processor_path}")
    return args


def prepared_chunks(reader, episode, max_chunks):
    spatial = {}
    for chunk in reader.iter_episode_chunks(episode, max_chunks=max_chunks):
        frame = chunk["first_frame"]
        if frame is not None:
            if frame.shape != (3, 1, 480, 640):
                raise ValueError(f"Expected RGB seed image [3,1,480,640], got {tuple(frame.shape)}")
            chunk["first_frame"] = frame.contiguous()
            spatial = {
                "original_size_hw": (480, 640),
                "spatial_image_size": torch.tensor([480, 640, 480, 640], dtype=torch.float32),
            }
        chunk.update(spatial)
        yield chunk


def run_episode(reader, backend, episode, args):
    output = args.output_dir / f"episode_{episode:06d}.mp4"
    if output.is_file():
        print(f"Skipping {output}")
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.stem}.{os.getpid()}.tmp.mp4")
    writer = None
    metadata = []
    num_frames = 0
    source = {}

    def chunks():
        for chunk in prepared_chunks(reader, episode, args.max_chunks):
            source.update(
                {
                    key: chunk[key]
                    for key in (
                        "original_source_frame_start",
                        "original_source_frame_end",
                        "first_pose_source_index",
                        "start_timestamp",
                        "end_timestamp",
                    )
                }
            )
            yield chunk

    try:
        for chunk in stream_rollout(
            backend,
            chunks(),
            prompt=args.prompt,
            seed=args.seed,
            num_steps=args.num_steps,
            guidance=args.guidance,
            episode_guidance=args.episode_guidance,
            shift=args.shift,
            sigma_max=args.sigma_max,
        ):
            frames = chunk.frames.permute(1, 2, 3, 0).contiguous().numpy()
            if writer is None:
                writer = imageio.get_writer(
                    temporary,
                    fps=args.fps,
                    codec="libx264",
                    pixelformat="yuv420p",
                    macro_block_size=1,
                    ffmpeg_params=["-crf", "17", "-preset", "fast"],
                )
            for frame in frames:
                writer.append_data(frame)
            num_frames += len(frames)
            metadata.append(
                {
                    "index": chunk.index,
                    "seed": chunk.seed,
                    "prompt": chunk.prompt,
                    "source_frame_start": chunk.source_frame_start,
                    "source_frame_end": chunk.source_frame_end,
                    **source,
                }
            )
            if args.save_chunks:
                preview_dir = output.with_suffix("")
                preview_dir.mkdir(exist_ok=True)
                imageio.mimwrite(
                    preview_dir / f"chunk_{chunk.index:04d}.mp4",
                    frames,
                    fps=args.fps,
                    codec="libx264",
                    pixelformat="yuv420p",
                    macro_block_size=1,
                )
            print(f"Episode {episode}: chunk {chunk.index}, output frames {num_frames}")
    finally:
        if writer is not None:
            writer.close()
    if writer is None:
        raise ValueError(f"Episode {episode} produced no chunks")
    details = {
        "dataset_root": str(args.dataset_root.expanduser().resolve()),
        "dataset_format": "teleworld",
        "view": "top_head",
        "extrinsic_direction": args.extrinsic_direction,
        "invalid_frame_policy": args.invalid_frame_policy,
        "episode_index": episode,
        "checkpoint_path": str(args.checkpoint_path),
        "fps": args.fps,
        "num_output_frames": num_frames,
        "output_size_hw": [480, 640],
        "output_pixel_format": "yuv420p",
        "action_chunk_size": CHUNK_SIZE,
        "action_normalization": "quantile",
        "fixed_episode_condition": True,
        "episode_guidance": args.episode_guidance,
        "num_steps": args.num_steps,
        "guidance": args.guidance,
        "shift": args.shift,
        "sigma_max": args.sigma_max,
        "chunks": metadata,
    }
    output.with_suffix(".json").write_text(json.dumps(details, indent=2))
    temporary.replace(output)
    print(f"Saved {output}")


def main():
    args = parse_args()
    reader = TeleWorldEpisodeReader(
        args.dataset_root,
        fps=args.fps,
        chunk_length=CHUNK_SIZE,
        prompt=args.prompt,
        extrinsic_direction=args.extrinsic_direction,
        invalid_frame_policy=args.invalid_frame_policy,
    )
    available = set(reader.rollout_episode_indices)
    episodes = sorted(available) if args.episode_indices is None else args.episode_indices
    if not episodes or len(set(episodes)) != len(episodes):
        raise ValueError("Select at least one unique episode ID")
    if args.max_episodes is not None:
        episodes = episodes[: args.max_episodes]
    for episode in episodes:
        if episode not in available:
            raise ValueError(f"Episode {episode} has no complete hand-pose chunk")
        next(reader.iter_episode_chunks(episode, max_chunks=args.max_chunks))
    backend = DistributedCheckpointBackend(
        args.checkpoint_path,
        args.config_file,
        args.output_dir,
        args.fps,
        args.image_size,
        args.vae_path,
        args.processor_path,
    )
    for episode in episodes:
        run_episode(reader, backend, episode, args)


if __name__ == "__main__":
    main()
