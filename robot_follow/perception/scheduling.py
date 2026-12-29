"""Prefer performance cores for vision workers on hybrid Linux CPUs."""
import os
from contextlib import contextmanager
from pathlib import Path

_CORE_LIST = Path('/sys/bus/event_source/devices/cpu_core/cpus')


def _cpu_list(raw):
    cores = set()
    for part in raw.strip().split(','):
        first, _, last = part.partition('-')
        cores.update(range(int(first), int(last or first) + 1))
    return cores


@contextmanager
def vision_cores(enabled):
    # pid 0 means this thread. MediaPipe workers inherit its mask at creation.
    # Never expand the caller's CPU set or change a running servo thread.
    original = None
    if enabled and hasattr(os, 'sched_setaffinity'):
        try:
            allowed = os.sched_getaffinity(0)
            preferred = allowed & _cpu_list(_CORE_LIST.read_text())
            if len(preferred) >= 2 and preferred != allowed:
                os.sched_setaffinity(0, preferred)
                original = allowed
        except (OSError, ValueError):
            pass  # Other CPU topologies and restricted containers use OS scheduling.
    try:
        yield
    finally:
        if original is not None:
            os.sched_setaffinity(0, original)
