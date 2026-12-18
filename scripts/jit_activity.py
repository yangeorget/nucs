###############################################################################
# __   _            _____    _____
# | \ | |          / ____|  / ____|
# |  \| |  _   _  | |      | (___
# | . ` | | | | | | |       \___ \
# | |\  | | |_| | | |____   ____) |
# |_| \_|  \__,_|  \_____| |_____/
#
# Fast constraint solving in Python  - https://github.com/yangeorget/nucs
#
# Copyright 2024-2026 - Yan Georget
###############################################################################
"""
Counts the work of the Numba JIT during a timed region, so that a benchmark can tell when its time includes it.

Numba takes its compiler lock for each compilation and each load from the cache. Both occur at the first call of a
jitted function in a process, also with a warm cache: about 5 ms to load the search loop on queens 8, 1.3 s to compile
it. A region with no lock event did no JIT work.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from numba.core import event  # type: ignore

LOCK_EVENT = "numba:compiler_lock"  # a compilation or a load from the cache
COMPILE_EVENT = "numba:compile"  # a compilation only: a load from the cache returns before this event


class JitActivity(event.Listener):  # type: ignore[misc]
    """
    Counts the events of the JIT in a region: lock_nb counts the compilations and the loads, compile_nb the
    compilations.
    """

    def __init__(self) -> None:
        self.lock_nb = 0
        self.compile_nb = 0

    def on_start(self, ev: Any) -> None:
        if ev.kind == LOCK_EVENT:
            self.lock_nb += 1
        else:
            self.compile_nb += 1

    def on_end(self, ev: Any) -> None:
        pass

    def as_dict(self) -> dict[str, int]:
        """
        Returns the counts, as the runners print them in their JSON.

        :return: the number of lock events and the number of compilations
        :rtype: dict[str, int]
        """
        return {"jit_lock_nb": self.lock_nb, "jit_compile_nb": self.compile_nb}


@contextmanager
def watch_jit() -> Iterator[JitActivity]:
    """
    Counts the events of the JIT in the region of the with statement.

    :return: the counts, which are complete when the region ends
    :rtype: Iterator[JitActivity]
    """
    activity = JitActivity()
    with event.install_listener(LOCK_EVENT, activity), event.install_listener(COMPILE_EVENT, activity):
        yield activity
