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
The interruption of a search: a two-cell array that the compiled search reads at each node, one cell for each writer,
interrupt() and a deadline.
"""

import threading
import time
from collections.abc import Callable

import numpy as np

# one flag for each writer; the search stops when one of them is set
INTERRUPTION_EXTERNAL = 0  # final: all the later searches stop too
INTERRUPTION_DEADLINE = 1  # cleared at the end of its search
INTERRUPTION_WIDTH = 2


class Interrupter:
    """
    Asks a search in compiled code to stop at its next node.

    run_search_loop returns to Python only at a solution, a restart or the growth of an array, so a cell that it reads at
    each node is the only way to stop it in between. interrupt() writes its cell for good; a deadline writes its own cell for one search. With one cell per writer,
    the clear of a deadline cannot erase an interrupt().
    """

    def __init__(self) -> None:
        """
        Initializes an interrupter that asks nothing yet.
        """
        # read at each node, written from another thread
        self.cells = np.zeros(INTERRUPTION_WIDTH, dtype=np.bool)
        # the perf_counter value of the armed deadline, None when no deadline is armed
        self.deadline: float | None = None

    def interrupt(self) -> None:
        """
        Asks the search to stop at its next node, and all the later searches to stop at once.

        Safe from another thread or a signal handler: it takes no lock, it only writes its cell.
        """
        self.cells[INTERRUPTION_EXTERNAL] = True

    def arm_deadline(self, timeout: float | None) -> Callable[[], None]:
        """
        Starts a timer that stops the search at its next node after the timeout.

        A clock check at each return to Python is not sufficient: a call that finds no solution (a proof, an infeasible
        subtree) may never return. So the timer writes a cell that the compiled search reads; check_deadline writes the
        same cell at each return to Python, because the timer thread can get the GIL late. The returned function cancels
        the timer and clears its cell, and keeps the cell of interrupt().

        :param timeout: the search budget in seconds, or None for an unbounded search
        :type timeout: Optional[float]

        :return: the function to call once the search is over
        :rtype: Callable[[], None]
        """
        if timeout is None:
            return lambda: None

        def expire() -> None:
            self.cells[INTERRUPTION_DEADLINE] = True

        self.deadline = time.perf_counter() + max(timeout, 0.0)
        timer = threading.Timer(max(timeout, 0.0), expire)
        timer.daemon = True
        timer.start()

        def disarm() -> None:
            timer.cancel()
            # after the join, only the clear below writes the cell
            timer.join()
            self.deadline = None
            self.cells[INTERRUPTION_DEADLINE] = False

        return disarm

    def check_deadline(self) -> None:
        """
        Writes the cell of the deadline when the armed deadline has passed.

        The solver calls it each time the compiled search returns to Python. The timer thread can get the GIL late:
        without the JIT, a timer of 0.1 s fired after up to 5 s while the restart loop of an LNS ran.
        """
        if self.deadline is not None and time.perf_counter() >= self.deadline:
            self.cells[INTERRUPTION_DEADLINE] = True
