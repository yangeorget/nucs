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
Drives a built :class:`FznModel` through a :class:`BacktrackSolver`, or an :class:`LcgSolver` on request, and streams
the solutions.
"""

import logging
import signal
import socket
import threading
import time
from typing import TextIO

from numpy.typing import NDArray

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN
from nucs.fzn.errors import FznUnsupportedError
from nucs.fzn.model import FznModel
from nucs.fzn.output import print_search_complete, print_solution, print_unknown, print_unsatisfiable
from nucs.fzn.search_annotations import (
    RELAX_AND_RECONSTRUCT,
    free_search_heuristics,
    neighborhood_of,
    search_heuristics,
    search_options,
    warm_start_values,
)
from nucs.heuristics.domain.random_value_dom_heuristic import RANDOM_SEED_MAX, seed_random
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver
from nucs.solvers.lcg.lcg_solver import LcgSolver
from nucs.solvers.restart_policies import RestartPolicy
from nucs.solvers.solver import OPTIM_PRUNE
from nucs.solvers.tree_search_solver import TreeSearchSolver
from nucs.statistics import (
    STATS_LBL_PROPAGATOR_FILTER_NB,
    STATS_LBL_PROPAGATOR_INCONSISTENCY_NB,
    STATS_LBL_SOLUTION_NB,
    STATS_LBL_SOLVER_CHOICE_DEPTH,
    STATS_LBL_SOLVER_CHOICE_NB,
    STATS_LBL_SOLVER_ELAPSED_TIME,
    STATS_LBL_SOLVER_RESTART_NB,
    STATS_LCG_LBL_CONFLICT_NB,
)

logger = logging.getLogger(__name__)


def run(
    model: FznModel,
    out: TextIO,
    all_solutions: bool = False,
    num_solutions: int | None = None,
    statistics: bool = False,
    output_mode: str = "item",
    output_objective: bool = False,
    intermediate_solutions: bool = False,
    time_limit_ms: int | None = None,
    stop_on_sigterm: bool = False,
    last_conflict: bool | None = None,
    free_search: bool = False,
    restart: RestartPolicy | None = None,
    lcg: bool | None = None,
    random_seed: int | None = None,
    start_time: float | None = None,
) -> None:
    """
    Solves the model and writes the FlatZinc solution stream.

    All the output that the FlatZinc interface defines goes to ``out``; stderr is for diagnostics.

    :param model: the built model
    :type model: FznModel
    :param out: the solution output stream
    :type out: TextIO
    :param all_solutions: whether to enumerate every solution (satisfy) or stream the improving ones
        (optimization)
    :type all_solutions: bool
    :param num_solutions: the maximum number of solutions to print (satisfy only), or None for one
    :type num_solutions: Optional[int]
    :param statistics: whether to print solver statistics
    :type statistics: bool
    :param output_mode: the solution output format, one of ``item``, ``dzn`` or ``json``
    :type output_mode: str
    :param output_objective: whether to include the objective value in each solution (optimization only)
    :type output_objective: bool
    :param intermediate_solutions: whether to stream the improving solutions of an optimization problem
    :type intermediate_solutions: bool
    :param time_limit_ms: the wall-clock budget in milliseconds, or None for an unbounded search
    :type time_limit_ms: Optional[int]
    :param stop_on_sigterm: whether SIGTERM stops the search as a time limit would, which installs a process-wide
        signal handler and so is for the executable only
    :type stop_on_sigterm: bool
    :param last_conflict: whether the search branches first on the variable of the last refuted decision, or None for
        the mode's default (see search_options)
    :type last_conflict: Optional[bool]
    :param free_search: whether to ignore how the search annotations branch and use the solver's own heuristics
        instead (see free_search_heuristics)
    :type free_search: bool
    :param restart: the restart policy, or None for the mode's default (see search_options)
    :type restart: Optional[RestartPolicy]
    :param lcg: whether an LcgSolver, which learns a clause from each failure, solves the model instead of a
        BacktrackSolver, or None for the mode's default: LcgSolver with free_search, BacktrackSolver otherwise (see
        search_options)
    :type lcg: Optional[bool]
    :param random_seed: the seed of the random choices of the search (indomain_random), from 0 to RANDOM_SEED_MAX, or
        None to leave it as it is
    :type random_seed: Optional[int]
    :param start_time: the value of time.perf_counter() when the run started to read the model, for the initTime
        statistic, or None to count from the call of this function
    :type start_time: Optional[float]
    """
    if start_time is None:
        start_time = time.perf_counter()
    # before the solver, which copies the domains at init
    objective_var = None
    if model.solve.kind in ("minimize", "maximize"):
        if model.solve.objective is None:
            raise FznUnsupportedError("an optimization objective is required")
        objective_var = model.var_index_of(model.solve.objective)
    # before the solver: a constant in a warm start adds a variable
    warm_values = warm_start_values(model)
    last_conflict, restart_policy, lcg = search_options(model, free_search, last_conflict, restart, lcg)
    searches = free_search_heuristics(model, lcg) if free_search else search_heuristics(model)
    neighborhood = None if free_search else neighborhood_of(model, 0 if random_seed is None else random_seed)
    solver: TreeSearchSolver
    if lcg:
        if neighborhood is not None:
            # a fixing at the root would be a fact of level 0, and the learned clauses would remove solutions of the
            # next neighborhoods
            logger.warning(f"LcgSolver does not support {RELAX_AND_RECONSTRUCT}: searching without it")
        solver = LcgSolver(
            model.problem,
            searches=searches,
            log_level="ERROR",
            restart_policy=restart_policy,
            last_conflict=last_conflict,
        )
    else:
        solver = BacktrackSolver(
            model.problem,
            searches=searches,
            log_level="ERROR",
            restart_policy=restart_policy,
            last_conflict=last_conflict,
            neighborhood=neighborhood,
        )
    for variable, value in warm_values.items():
        solver.saved_values[variable] = value  # DOM_HEURISTIC_SAVED_VALUE tries it first
    if stop_on_sigterm:
        _interrupt_on_sigterm(solver)
    if random_seed is not None:
        if not 0 <= random_seed <= RANDOM_SEED_MAX:
            # Numba takes the seed modulo 2^32: two seeds would give the same search
            raise ValueError(f"the random seed {random_seed} is not between 0 and {RANDOM_SEED_MAX}")
        seed_random(random_seed)
    timeout = None if time_limit_ms is None else time_limit_ms / 1000
    init_time = time.perf_counter() - start_time
    if model.solve.kind == "satisfy":
        _run_satisfy(model, solver, out, all_solutions, num_solutions, output_mode, timeout)
    else:
        assert objective_var is not None
        _run_optimize(
            model,
            solver,
            objective_var,
            out,
            output_mode,
            output_objective,
            all_solutions or intermediate_solutions or timeout is not None,
            timeout,
        )
    if statistics:
        _print_statistics(solver, out, init_time)


def _interrupt_on_sigterm(solver: TreeSearchSolver) -> None:
    """
    Makes SIGTERM interrupt the search, so that the run still prints its best solution, its terminator and its
    statistics.

    MiniZinc sends SIGTERM about a second after its limit, then SIGKILL a second later. A Python handler runs only when
    the main thread is back in the interpreter, which a compiled search may not be in time. The C-level handler writes
    the wakeup fd at once, so a thread that waits on it interrupts the solver at once.

    :param solver: the solver to interrupt
    :type solver: TreeSearchSolver
    """
    reader, writer = socket.socketpair()
    writer.setblocking(False)
    signal.set_wakeup_fd(writer.fileno())
    signal.signal(signal.SIGTERM, lambda _signum, _frame: solver.interrupt())

    def watch(reader: socket.socket, _writer: socket.socket) -> None:
        # the wakeup fd gets each signal that has a Python handler
        while reader.recv(1)[0] != signal.SIGTERM:
            pass
        solver.interrupt()

    # the thread keeps the writer: if collected, the writer would close the wakeup fd
    threading.Thread(target=watch, args=(reader, writer), name="fzn-nucs-sigterm", daemon=True).start()


def _run_optimize(
    model: FznModel,
    solver: TreeSearchSolver,
    objective_var: int,
    out: TextIO,
    output_mode: str,
    output_objective: bool,
    intermediate_solutions: bool,
    timeout: float | None,
) -> None:
    """
    Prints the optimum, or all the better solutions.

    By default, only the optimum is printed; ``-a`` and ``-i`` ask for each better solution as it is found. The
    search-complete marker comes when the optimum is proven, the unsatisfiable marker when there is no solution.

    A time limit also prints each solution: MiniZinc can kill the run before the end, and an unprinted best solution
    would be lost.

    The search runs in ``OPTIM_PRUNE`` mode: the bound is applied to the choice points, and the search resumes where it
    was.

    :param model: the built model
    :type model: FznModel
    :param solver: the solver
    :type solver: TreeSearchSolver
    :param objective_var: the NuCS variable index of the objective
    :type objective_var: int
    :param out: the solution output stream
    :type out: TextIO
    :param output_mode: the solution output format, one of ``item``, ``dzn`` or ``json``
    :type output_mode: str
    :param output_objective: whether to include the objective value in each solution
    :type output_objective: bool
    :param intermediate_solutions: whether to print every improving solution rather than only the optimum
    :type intermediate_solutions: bool
    :param timeout: the wall-clock budget in seconds, or None for an unbounded search
    :type timeout: Optional[float]
    """
    solutions = solver.optimize(
        objective_var,
        bound=DOMAIN_MIN if model.solve.kind == "minimize" else DOMAIN_MAX,
        mode=OPTIM_PRUNE,
        timeout=timeout,
    )
    best = None
    printed = False
    for solution in solutions:
        if intermediate_solutions:
            _print_optimization_solution(model, solution, objective_var, out, output_mode, output_objective)
            printed = True
        else:
            best = solution  # get_solution gives a copy, which the search does not overwrite
    # the solver stops the iteration when the budget runs out
    proven = not solver.interrupted
    if best is not None:
        _print_optimization_solution(model, best, objective_var, out, output_mode, output_objective)
        printed = True
    if printed:
        if proven:
            print_search_complete(out)
    elif proven:
        print_unsatisfiable(out)
    else:
        print_unknown(out)
    out.flush()


def _print_optimization_solution(
    model: FznModel,
    solution: NDArray,
    objective_var: int,
    out: TextIO,
    output_mode: str,
    output_objective: bool,
) -> None:
    """
    Prints one solution of an optimization problem, with its objective value when requested.

    :param model: the built model
    :type model: FznModel
    :param solution: the solution
    :type solution: NDArray
    :param objective_var: the NuCS variable index of the objective
    :type objective_var: int
    :param out: the solution output stream
    :type out: TextIO
    :param output_mode: the solution output format, one of ``item``, ``dzn`` or ``json``
    :type output_mode: str
    :param output_objective: whether to include the objective value
    :type output_objective: bool
    """
    objective_value = int(solution[objective_var]) if output_objective else None
    print_solution(model, solution, out, output_mode, objective_value)
    out.flush()


def _run_satisfy(
    model: FznModel,
    solver: TreeSearchSolver,
    out: TextIO,
    all_solutions: bool,
    num_solutions: int | None,
    output_mode: str,
    timeout: float | None,
) -> None:
    """
    Iterates satisfy solutions honoring the all/limit flags and prints the appropriate terminators.

    :param model: the built model
    :type model: FznModel
    :param solver: the solver
    :type solver: TreeSearchSolver
    :param out: the solution output stream
    :type out: TextIO
    :param all_solutions: whether to enumerate every solution
    :type all_solutions: bool
    :param num_solutions: the maximum number of solutions, or None for one
    :type num_solutions: Optional[int]
    :param output_mode: the solution output format, one of ``item``, ``dzn`` or ``json``
    :type output_mode: str
    :param timeout: the wall-clock budget in seconds, or None for an unbounded search
    :type timeout: Optional[float]
    """
    limit = None if all_solutions else (num_solutions if num_solutions is not None else 1)
    found = False
    exhausted = False
    for count, solution in enumerate(solver.solve(timeout=timeout), start=1):
        print_solution(model, solution, out, output_mode)
        found = True
        if limit is not None and count >= limit:
            break
    else:
        exhausted = not solver.interrupted
    if not found:
        print_unknown(out) if solver.interrupted else print_unsatisfiable(out)
    elif exhausted:
        print_search_complete(out)
    out.flush()


def _print_statistics(solver: TreeSearchSolver, out: TextIO, init_time: float) -> None:
    """
    Prints the statistics as MiniZinc comment lines on stdout.

    The FlatZinc interface reads them on stdout: ``minizinc -s --solver nucs`` does not see stderr. The block comes
    after the search.

    The standard statistics come first: nodes are the choices, failures are the conflicts of LcgSolver or the failed
    propagator calls of BacktrackSolver, times are in seconds. The NuCS counters follow.

    :param solver: the solver
    :type solver: TreeSearchSolver
    :param out: the solution output stream
    :type out: TextIO
    :param init_time: the seconds from the start of the run to the start of the search
    :type init_time: float
    """
    statistics = solver.get_statistics_as_dictionary()
    standard = {
        "solutions": statistics[STATS_LBL_SOLUTION_NB],
        "nodes": statistics[STATS_LBL_SOLVER_CHOICE_NB],
        "failures": statistics.get(STATS_LCG_LBL_CONFLICT_NB, statistics[STATS_LBL_PROPAGATOR_INCONSISTENCY_NB]),
        "restarts": statistics[STATS_LBL_SOLVER_RESTART_NB],
        "peakDepth": statistics[STATS_LBL_SOLVER_CHOICE_DEPTH],
        "propagations": statistics[STATS_LBL_PROPAGATOR_FILTER_NB],
        "variables": solver.problem.domain_nb,
        "propagators": solver.problem.propagator_nb,
        "initTime": round(init_time, 3),
        "solveTime": statistics[STATS_LBL_SOLVER_ELAPSED_TIME] / 1000,
    }
    out.writelines(f"%%%mzn-stat: {key}={value}\n" for key, value in (standard | statistics).items())
    out.write("%%%mzn-stat-end\n")
    out.flush()
