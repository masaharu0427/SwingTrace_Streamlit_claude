"""Match the number of compute threads to the CPUs this container may actually use.

Inside a Docker container (Hugging Face Spaces), os.cpu_count() reports every CPU of the
host, while the Space itself is limited to a few vCPUs. Libraries that size their thread
pools from the host count (OpenCV, OpenMP, MKL) then run far more threads than there are
CPUs, and the threads slow each other down. Import this module before cv2 / numpy / torch.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def cpu_limit() -> int:
    """CPUs available to this process, honouring cgroup quotas (v2 and v1)."""
    try:
        available = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        available = os.cpu_count() or 1
    quota = None
    try:
        text = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if text and text[0] != "max":
            quota = int(text[0]) / int(text[1])
    except (OSError, ValueError, IndexError, ZeroDivisionError):
        try:
            value = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
            period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
            if value > 0 and period > 0:
                quota = value / period
        except (OSError, ValueError):
            pass
    if quota is not None:
        available = min(available, max(1, math.ceil(quota - 0.01)))
    return max(1, available)


def configure_threads() -> int:
    """Set the thread-count variables (unless already set) and return the CPU count used."""
    override = os.environ.get("SWINGTRACE_THREADS", "")
    threads = int(override) if override.isdigit() and int(override) > 0 else cpu_limit()
    for name in THREAD_VARIABLES:
        os.environ.setdefault(name, str(threads))
    return threads
