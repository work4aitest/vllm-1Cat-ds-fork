#!/usr/bin/env python3
"""Minimal 8-GPU NCCL allreduce correctness + bandwidth smoke test.

Deliberately tiny (max 64 MiB) so it can run beside production TP4 allreduce:
each rank allocates one CUDA context (~300-500 MB) plus a few MiB of buffers.

Run:  torchrun --nproc_per_node=8 /tmp/nccl_smoke.py
"""
import os
import time

import torch
import torch.distributed as dist

SIZES_MIB = (1, 16, 64)


def main() -> None:
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    name = torch.cuda.get_device_name(local)
    cap = torch.cuda.get_device_capability(local)
    gpu = f"{name} sm{cap[0]}{cap[1]}"

    if rank == 0:
        print(f"world={world} backend={dist.get_backend()} nccl={torch.cuda.nccl.version()}")

    failures: list[str] = []
    bw_rows: list[tuple[int, float]] = []

    # --- correctness 1: rank-identity sum -------------------------------------
    # Every rank contributes its own id, so the sum is world*(world-1)/2.
    x = torch.full((4096,), float(rank), device=dev, dtype=torch.float32)
    dist.all_reduce(x, op=dist.ReduceOp.SUM)
    want = float(world * (world - 1) // 2)
    if not torch.equal(x, torch.full_like(x, want)):
        failures.append(f"rank_id_sum got {x[0].item()} want {want}")

    # --- correctness 2: per-size one-shot allreduce ---------------------------
    # A FRESH buffer of ones: exactly one allreduce must yield exactly `world`.
    # This must use its own buffer -- repeating allreduce on one buffer would
    # multiply by world**iters and tell us nothing about the same thing.
    for mib in SIZES_MIB:
        v = torch.ones(mib * 1024 * 1024 // 4, device=dev, dtype=torch.float32)
        dist.all_reduce(v, op=dist.ReduceOp.SUM)
        if not torch.equal(v, torch.full_like(v, float(world))):
            failures.append(f"ones_sum_{mib}MiB got {v[0].item()} want {world}")
        del v

    # --- bandwidth ------------------------------------------------------------
    # Separate buffers from the correctness phase; values are garbage after a
    # few iterations, which is fine -- only timing is measured here.
    for mib in SIZES_MIB:
        n = mib * 1024 * 1024 // 4
        t = torch.ones(n, device=dev, dtype=torch.float32)
        iters = 20 if mib <= 16 else 10
        dist.barrier()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(iters):
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        # Ring allreduce moves 2*(N-1)/N bytes of the payload per rank.
        moved = 2.0 * (world - 1) / world * t.numel() * 4 * iters
        bw_rows.append((mib, moved / elapsed / 1e9))
        del t
        torch.cuda.empty_cache()

    # --- report ---------------------------------------------------------------
    for mib, bw in bw_rows:
        print(f"[rank {rank}] {gpu} allreduce_{mib}MiB = {bw:.2f} GB/s")

    if failures:
        print(f"[rank {rank}] FAILURES: {failures}")
    else:
        print(f"[rank {rank}] ALL OK — correctness and bandwidth complete")

    dist.barrier()
    dist.destroy_process_group()

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
