"""Read-only device admission pieces for two independently isolated workers."""

from __future__ import annotations

import re

from tools.student_feasibility.runtime_14b_r3 import GIB

GPU_UUIDS = (
    "GPU-34646ab9-ec19-ca63-0dfb-bdbf2e1a977b",
    "GPU-aa216da4-ec97-3a00-c0e0-1d658433b27e",
)


def require_headroom(expected: str, visible: str, probe: str) -> None:
    """Check the physical UUID selected before Torch import and launch headroom."""
    if expected not in GPU_UUIDS or visible != expected:
        raise ValueError("exact physical UUID mapping")
    uuid, free = (item.strip() for item in probe.strip().split(","))
    if uuid != expected or int(free) * 1024**2 < 40 * GIB:
        raise ValueError("pinned GPU with at least 40 GiB free required")


def require_logical_device(expected: str, count: int, logical_uuid: str, bf16: bool) -> None:
    match = re.fullmatch(r"(?:GPU-)?([0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})", logical_uuid)
    if (
        expected not in GPU_UUIDS
        or count != 1
        or match is None
        or "GPU-" + match.group(1) != expected
        or not bf16
    ):
        raise ValueError("logical cuda:0 must be the assigned A6000 with BF16")
