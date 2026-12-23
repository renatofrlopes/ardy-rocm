# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified for ROCm support by the ardy-rocm project.

"""ARDY: text-to-motion generation."""

from ._compat import ensure_distributed_nn as _ensure_distributed_nn

_ensure_distributed_nn()
