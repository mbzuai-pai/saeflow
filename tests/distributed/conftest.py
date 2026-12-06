"""Helpers for spawning gloo worker processes."""

from __future__ import annotations

import os
import socket
from pathlib import Path

import pytest
import torch.multiprocessing as mp


def free_port() -> int:
    """Return a port the OS has just confirmed is free."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def spawn(worker, world_size: int, *args, timeout: float = 300.0) -> None:
    """Run ``worker(rank, world_size, port, *args)`` in ``world_size`` processes.

    Parameters
    ----------
    worker
        A module-level function; it must be importable for ``spawn`` to pickle.
    world_size
        Number of processes.
    *args
        Extra arguments forwarded to the worker.
    timeout
        Seconds to wait for the processes to finish.
    """
    context = mp.get_context("spawn")
    port = free_port()
    processes = []
    for rank in range(world_size):
        process = context.Process(target=_entrypoint, args=(worker, rank, world_size, port, args))
        process.start()
        processes.append(process)
    failures = []
    for rank, process in enumerate(processes):
        process.join(timeout=timeout)
        if process.is_alive():
            process.terminate()
            failures.append(f"rank {rank} timed out after {timeout}s")
        elif process.exitcode != 0:
            failures.append(f"rank {rank} exited with code {process.exitcode}")
    if failures:
        pytest.fail("; ".join(failures))


def _entrypoint(worker, rank: int, world_size: int, port: int, args: tuple) -> None:
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        WORLD_SIZE=str(world_size),
        LOCAL_RANK=str(rank),
        OMP_NUM_THREADS="1",
    )
    import torch

    torch.set_num_threads(1)
    worker(rank, world_size, Path(args[0]), *args[1:])
