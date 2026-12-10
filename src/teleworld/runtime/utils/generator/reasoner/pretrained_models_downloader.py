# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Resolve local processor files for offline inference."""

from pathlib import Path


def maybe_download_hf_model_from_s3(name, *args, **kwargs):
    path = Path(name).expanduser()
    if not path.is_dir():
        raise FileNotFoundError(f"Local processor directory required: {path}")
    return str(path.resolve())
