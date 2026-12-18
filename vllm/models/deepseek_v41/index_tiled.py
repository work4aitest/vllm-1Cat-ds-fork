# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_INDEX_TILED: register-tiled decode index scorer (v41idx.so).

Replaces torch.ops.v41k.index_scores_decode (the decode branch of
attention_ops.select_packed_positions) with v41idx.index_scores_tiled:

  - a persistent grid (<= 2 CTAs per SM) over the live 64-key blocks only,
    instead of capacity / 32 CTAs that mostly read positions and exit
    (25.6 / 48.9 us per call at short context, PROF1103b / lc-prof L0);
  - each thread owns one token x all heads x 4 keys, so a shared-memory load
    feeds 8-16 FMAs instead of 0.5 (497 / 1061 us per call at 300K keys).

Numerics: BITWISE. Every (row, key) dot product is the reference's single
fmaf chain over d = 0..127 on the same values (keys rounded to fp16 first),
and the relu / fp16 weight product / head-sum epilogue is the reference's.

  VLLM_V41_INDEX_TILED=0  off (default): this module is never imported.
  VLLM_V41_INDEX_TILED=1  on: decode index scores come from v41idx.so.
  VLLM_V41_INDEX_TILED_LIB  the .so; default benchmarks/deepseek_v41/v41idx/
                        build/v41idx.so beside VLLM_V41K_LIB's v41k directory.

Fail fast: with the knob on, the library loads at import (a missing .so
raises OSError at boot) and a call the kernel does not take (heads other than
4 or 8, more than 64 rows) raises; nothing falls back silently. The knobs are
read with os.getenv so envs.py stays untouched.
"""

from __future__ import annotations

import os

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_KNOB = os.getenv("VLLM_V41_INDEX_TILED", "0")
if _KNOB not in ("0", "1"):
    raise ValueError(f"VLLM_V41_INDEX_TILED must be 0 or 1, got {_KNOB!r}")
HEADS = (4, 8)
MAX_ROWS = 64
_STATE: dict = {"active": False}


def library_path() -> str:
    explicit = os.getenv("VLLM_V41_INDEX_TILED_LIB")
    if explicit:
        return explicit
    v41k = os.getenv("VLLM_V41K_LIB")
    if v41k:
        # .../benchmarks/deepseek_v41/<v41k dir>/build/v41k.so -> .../deepseek_v41
        root = os.path.dirname(os.path.dirname(os.path.dirname(v41k)))
    else:
        root = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..",
            "..",
            "..",
            "benchmarks",
            "deepseek_v41",
        )
    return os.path.join(root, "v41idx", "build", "v41idx.so")


def load() -> str:
    path = library_path()
    torch.ops.load_library(path)  # raises OSError when the .so is missing
    if not hasattr(torch.ops.v41idx, "index_scores_tiled"):
        raise RuntimeError(f"VLLM_V41_INDEX_TILED=1: {path} has no v41idx ops")
    logger.info("V4.1 indexer: v41idx library loaded from %s", path)
    return path


if _KNOB == "1":
    LIBRARY = load()


def scores(out, q, w, keys, positions, heads, ratio):
    """out[t, n] for n < (positions[T - 1] + 1) // ratio, bitwise as
    torch.ops.v41k.index_scores_decode(out, q, w, keys, positions, heads,
    ratio)."""
    if heads not in HEADS or out.shape[0] * heads > MAX_ROWS:
        raise ValueError(
            "VLLM_V41_INDEX_TILED=1: the tiled scorer takes 4 or 8 index heads "
            f"per rank and at most {MAX_ROWS} rows; got heads={heads}, "
            f"tokens={out.shape[0]}"
        )
    if not _STATE["active"]:
        _STATE["active"] = True
        logger.info(
            "V4.1 indexer: v41idx tiled decode scorer active (heads %d)", heads
        )
    torch.ops.v41idx.index_scores_tiled(out, q, w, keys, positions, heads, ratio)
