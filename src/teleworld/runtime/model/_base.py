# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import torch


class ImaginaireModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.parallel_dims = None
