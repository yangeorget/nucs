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
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import CodeType, FrameType, SimpleNamespace

import pytest

from nucs.constants import DOMAIN_MAX
from nucs.examples.queens.queens_problem import QueensProblem
from nucs.solvers import interrupter as interrupter_module
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver
from nucs.solvers.interrupter import INTERRUPTION_DEADLINE, INTERRUPTION_EXTERNAL, Interrupter
from nucs.solvers.neighborhoods import RandomNeighborhood
from nucs.solvers.restart_policies import RESTART_LUBY, RestartPolicy
from nucs.solvers.solver import OPTIM_PRUNE


class TestInterrupter:
    def test_disarm_before_the_timeout_cancels_the_deadline(self) -> None:
        """A deadline disarmed before it expires never writes its cell, so it cannot stop a later search."""
        interrupter = Interrupter()
        disarm = interrupter.arm_deadline(0.05)
        disarm()
        time.sleep(0.1)  # past the timeout: a timer still armed would have written its cell by now
        assert interrupter.cells.tolist() == [False, False]

    def test_disarm_while_the_timer_writes_leaves_no_deadline(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A deadline disarmed while its timer is writing leaves its cell clear: disarm waits for the timer to end."""
        writing = threading.Event()

        class SlowTimer(threading.Timer):
            # holds the callback between its start and its write: the window in which disarm runs below
            def __init__(self, interval: float, function: Callable[[], None]) -> None:
                def slow() -> None:
                    writing.set()
                    time.sleep(0.02)
                    function()

                super().__init__(interval, slow)

        monkeypatch.setattr(interrupter_module, "threading", SimpleNamespace(Timer=SlowTimer))
        interrupter = Interrupter()
        disarm = interrupter.arm_deadline(0.0)
        assert writing.wait(1)
        disarm()
        time.sleep(0.04)  # past the write of a timer that disarm did not wait for
        assert interrupter.cells.tolist() == [False, False]

    def test_find_best_stops_at_the_deadline_when_the_timer_does_not_fire(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The solver checks the deadline at each return to Python: a late timer does not delay the end of the search."""

        class SilentTimer(threading.Timer):
            # never fires, as a timer thread that does not get the GIL: without the JIT, a 0.1 s timer fired after up
            # to 5 s while the restart loop of an LNS ran
            def start(self) -> None:
                pass

            def join(self, timeout: float | None = None) -> None:
                pass

        def lns_solver() -> BacktrackSolver:
            # an LNS that fixes all the variables: only the deadline ends it, and it returns to Python at each restart
            return BacktrackSolver(
                QueensProblem(6),
                log_level="ERROR",
                restart_policy=RestartPolicy(RESTART_LUBY, 1),
                neighborhood=RandomNeighborhood(range(6), 100),
            )

        # the same search with the real timer first: with a cold cache, the compilation must not fall in the timed part
        lns_solver().find_best(0, DOMAIN_MAX, OPTIM_PRUNE, timeout=0.05)
        solver = lns_solver()
        # before the fix, nothing else stops this search: the watchdog makes the test fail and not hang
        watchdog = threading.Timer(3.0, solver.interrupt)
        monkeypatch.setattr(interrupter_module, "threading", SimpleNamespace(Timer=SilentTimer))
        watchdog.start()
        try:
            start = time.perf_counter()
            solver.find_best(0, DOMAIN_MAX, OPTIM_PRUNE, timeout=0.05)
            elapsed = time.perf_counter() - start
        finally:
            watchdog.cancel()
        assert solver.interrupted
        assert not solver.interrupter.cells[INTERRUPTION_EXTERNAL], "the watchdog stopped the search, not the deadline"
        assert elapsed < 1.0

    def test_interrupt_inside_disarm_is_kept(self) -> None:
        """An interrupt() that runs in the middle of disarm, as a signal handler can, is not lost."""
        # a signal handler runs on the main thread between two bytecodes, also during a lock: call interrupt() at each
        # bytecode of disarm
        opcode_nb = self.interrupt_inside_disarm(-1)
        assert opcode_nb > 0
        for position in range(opcode_nb):
            self.interrupt_inside_disarm(position)

    def interrupt_inside_disarm(self, position: int) -> int:
        """
        Calls interrupt() at one bytecode of the disarm of an expired deadline and checks the interruption stays.

        :param position: the index of the bytecode of disarm before which interrupt() runs, -1 for no interrupt()
        :type position: int

        :return: the number of bytecodes that disarm ran
        :rtype: int
        """
        interrupter = Interrupter()
        disarm = interrupter.arm_deadline(0.0)
        start = time.monotonic()
        while not interrupter.cells[INTERRUPTION_DEADLINE] and time.monotonic() - start < 1:
            time.sleep(0.001)
        assert interrupter.cells.tolist() == [False, True]
        with call_before_bytecode(disarm.__code__, position, interrupter.interrupt) as opcode_nb:
            disarm()
        expected = [False, False] if position < 0 else [True, False]
        assert interrupter.cells.tolist() == expected, f"interrupt() at bytecode {position} of disarm"
        return opcode_nb[0]


@contextmanager
def call_before_bytecode(code: CodeType, position: int, callback: Callable[[], None]) -> Iterator[list[int]]:
    """
    Traces the frames of a code object and calls a function before one of its bytecodes, as a signal handler can run.

    :param code: the code object whose frames are traced
    :type code: CodeType
    :param position: the index of the bytecode before which the function is called, -1 for no call
    :type position: int
    :param callback: the function to call
    :type callback: Callable[[], None]

    :return: a one-cell list that holds the number of bytecodes the traced frames ran, once the block is over
    :rtype: Iterator[list[int]]
    """
    opcode_nb = [0]

    def trace_opcodes(frame: FrameType, event: str, _arg: object) -> Callable | None:
        frame.f_trace_opcodes = True  # ignored when set at the call event, from Python 3.14
        if event == "opcode":
            if opcode_nb[0] == position:
                callback()
            opcode_nb[0] += 1
        return trace_opcodes

    def trace_calls(frame: FrameType, _event: str, _arg: object) -> Callable | None:
        return trace_opcodes if frame.f_code is code else None

    # Python 3.12 turns on opcode events only at a settrace after the first f_trace_opcodes of the process
    frame = sys._getframe()
    frame.f_trace_opcodes = True
    frame.f_trace_opcodes = False
    previous_trace = sys.gettrace()
    sys.settrace(trace_calls)
    try:
        yield opcode_nb
    finally:
        sys.settrace(previous_trace)
