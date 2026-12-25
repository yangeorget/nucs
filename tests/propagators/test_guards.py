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
import random
from collections.abc import Sequence

import numpy as np
import pytest

from nucs.constants import EVENT_MASK_MIN_MAX
from nucs.problems.problem import OFFSETS_STATE, Problem
from nucs.propagators.guards import guard_inner_value, guard_unbound, write_guard
from nucs.propagators.linear_neq_c_propagator import compute_domains_linear_neq_c
from nucs.propagators.propagators import (
    ALG_LEQ_C,
    ALG_LINEAR_NEQ_C,
    ALG_NEQ,
    get_complexity_linear,
    get_triggers_min_max,
    register_propagator,
)
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver
from nucs.solvers.buckets import STORAGE_OFFSET
from nucs.solvers.lcg.lcg_solver import LcgSolver
from nucs.solvers.propagation_steps import update_propagators
from nucs.solvers.searches import Search
from nucs.solvers.tree_search_solver import TreeSearchSolver
from nucs.statistics import STATS_ALG_IDX_FILTER_NB, STATS_ALG_WIDTH, STATS_IDX_SOLVER_CHOICE_NB, STATS_MAX

INT32_MAX = np.iinfo(np.int32).max
INT32_MIN = np.iinfo(np.int32).min


class TestGuards:
    @pytest.mark.parametrize(
        "guard,domain,woken",
        [
            # a new state block has no guard, also for the smallest minimum
            (None, (INT32_MIN, 10), True),
            (None, (-5, 5), True),
            # the two bounds must be strictly outside
            ((4, 4), (3, 5), False),
            ((4, 4), (4, 5), True),
            ((4, 4), (3, 4), True),
            ((-4, -4), (-5, 0), False),
            ((-4, -4), (-4, 0), True),
            # each side has its own value
            ((6, 2), (5, 3), False),
            ((6, 2), (6, 7), True),
            ((6, 2), (1, 2), True),
            # the int32 limits
            ((INT32_MAX, INT32_MIN), (0, 0), False),
            ((INT32_MIN, INT32_MIN), (INT32_MIN, 0), True),
        ],
    )
    def test_update_propagators(self, guard: tuple[int, int] | None, domain: tuple[int, int], woken: bool) -> None:
        problem = Problem([(0, 1), (0, 1), (0, 1)])
        problem.add_propagator(ALG_LEQ_C, [2, 0], [0])  # not on x1
        problem.add_propagator(ALG_NEQ, [0, 1])
        solver = BacktrackSolver(problem, log_level="ERROR")
        if guard is not None:
            start, end = problem.offsets[1:3, OFFSETS_STATE]
            write_guard(solver.state[start:end], 2, 1, *guard)
        solver.triggered_propagators[:] = 0
        solver.state[2:4] = domain
        update_propagators(
            solver.state,
            solver.triggered_propagators,
            solver.entailed,
            problem.triggers,
            problem.triggers_offsets,
            problem.propagator_infos,
            1,
            EVENT_MASK_MIN_MAX,
            -1,
        )
        assert solver.triggered_propagators[STORAGE_OFFSET + problem.propagator_nb :][:2].tolist() == [0, woken]

    @pytest.mark.parametrize("bounds", [(0, 1), (0, 2), (-3, 4), (INT32_MIN, INT32_MAX), (INT32_MAX - 1, INT32_MAX)])
    def test_guard_unbound(self, bounds: tuple[int, int]) -> None:
        # the guard accepts the domain that it was written for, and no bound domain
        state = np.zeros(2, dtype=np.int32)
        guard_unbound(state, 1, 0, np.array(bounds, dtype=np.int32))
        middle = (bounds[0] + bounds[1]) >> 1
        expected = np.zeros(2, dtype=np.int32)
        write_guard(expected, 1, 0, middle + 1, middle)
        assert state.tolist() == expected.tolist()
        assert bounds[0] < middle + 1 and bounds[1] > middle

    def test_guards_are_the_last_cells(self) -> None:
        # a report cell, then the guards of x0 and x1
        state = np.full(5, 7, dtype=np.int32)
        guard_inner_value(state, 2, 1, 3)
        assert state[:3].tolist() == [7, 7, 7]
        assert state[4] == 3

    @pytest.mark.parametrize("solver_class", [BacktrackSolver, LcgSolver])
    @pytest.mark.parametrize("algorithm,parameters", [(ALG_NEQ, []), (ALG_LINEAR_NEQ_C, [1, -1, 0])])
    def test_forbidden_value_that_becomes_a_bound(
        self, solver_class: type[TreeSearchSolver], algorithm: int, parameters: list[int]
    ) -> None:
        # x != y with x = 5, and z <= y: the decision z = 5 gives y >= 5, and x != y must then give y >= 6. A propagator
        # that wakes only when a variable becomes bound misses it, and makes 54 choices with BacktrackSolver and 49 with
        # LcgSolver. Without the guards, the 48 choices need 36 calls.
        problem = Problem([(5, 5), (0, 9), (0, 9)])
        problem.add_propagator(algorithm, [0, 1], parameters)
        problem.add_propagator(ALG_LEQ_C, [2, 1], [0])
        solver = solver_class(problem, searches=[Search([2, 1])], log_level="ERROR")
        solutions = [tuple(solution) for solution in solver.solve()]
        assert sorted(solutions) == [(5, y, z) for y in range(10) for z in range(y + 1) if y != 5]
        assert solver.statistics[STATS_IDX_SOLVER_CHOICE_NB] == 48
        assert _get_call_nb(solver) == 22

    @pytest.mark.parametrize("seed", range(10))
    def test_guards_keep_the_search(self, seed: int) -> None:
        # the guards remove only calls that change nothing: the search must be the same as without them, also after the
        # backtracks, which do not restore the guards. The number of calls is not compared: a skipped call also changes
        # the order of the queue, and the model of the seed 3 makes more calls with the guards
        unguarded = register_propagator(
            get_triggers_min_max,
            get_complexity_linear,
            compute_domains_linear_neq_c,
            get_state_fct=get_state_unused_guards,
            reports_changes=True,
        )
        results = []
        for algorithm in (unguarded, ALG_LINEAR_NEQ_C):
            rng = random.Random(seed)
            problem = Problem([(0, rng.randint(2, 6)) for _ in range(6)])
            for _ in range(6):
                variables = [rng.randrange(6) for _ in range(rng.randint(2, 3))]  # with copies
                coefficients = [rng.choice([-2, -1, 1, 2]) for _ in variables]
                problem.add_propagator(algorithm, variables, [*coefficients, rng.randint(-2, 6)])
            for _ in range(3):
                problem.add_propagator(ALG_LEQ_C, sorted(rng.sample(range(6), 2)), [rng.randint(0, 1)])  # no cycle
            solver = BacktrackSolver(problem, log_level="ERROR")
            solutions = [tuple(solution) for solution in solver.solve()]
            results.append((solutions, solver.statistics[STATS_IDX_SOLVER_CHOICE_NB]))
        assert results[1] == results[0]


def get_state_unused_guards(n: int, parameters: Sequence[int]) -> tuple[int, int]:
    return 0, 1 + 2 * n  # the report cell, and the cells of the guards that the engine does not read


def _get_call_nb(solver: TreeSearchSolver) -> int:
    """
    Returns the number of calls of the first propagator of the problem, and of those with the same algorithm.
    """
    algorithm = solver.problem.propagators[0][1]
    return int(solver.statistics[STATS_MAX + STATS_ALG_WIDTH * algorithm + STATS_ALG_IDX_FILTER_NB])
