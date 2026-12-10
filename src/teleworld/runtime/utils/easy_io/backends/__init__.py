# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from teleworld.runtime.utils.flags import TRAINING
from teleworld.runtime.utils.easy_io.backends.base_backend import BaseStorageBackend
from teleworld.runtime.utils.easy_io.backends.http_backend import HTTPBackend
from teleworld.runtime.utils.easy_io.backends.local_backend import LocalBackend
from teleworld.runtime.utils.easy_io.backends.registry_utils import backends, prefix_to_backends, register_backend

__all__ = [
    "BaseStorageBackend",
    "LocalBackend",
    "HTTPBackend",
    "register_backend",
    "backends",
    "prefix_to_backends",
]

if TRAINING:
    from teleworld.runtime.utils.easy_io.backends.boto3_backend import Boto3Backend
    from teleworld.runtime.utils.easy_io.backends.msc_backend import MSCBackend

    __all__ += [
        "Boto3Backend",
        "MSCBackend",
    ]
