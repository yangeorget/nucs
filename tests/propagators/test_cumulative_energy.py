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
# Copyright 2024-2027 - Yan Georget
###############################################################################
import random

import numpy as np
import pytest

from nucs.constants import (
    DOMAIN_MAX,
    DOMAIN_MIN,
    PROP_CONSISTENCY,
    PROP_INCONSISTENCY,
    STATE_REPORT,
)
from nucs.problems.problem import Problem
from nucs.propagators.cumulative_energy_propagator import (
    LONGEST_WAIT,
    PATIENCE,
    compute_domains_cumulative_energy,
    filter_energy,
)
from nucs.propagators.propagators import ALG_CUMULATIVE_ENERGY, ALG_CUMULATIVE_GENERAL
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver
from nucs.solvers.lcg.lcg_solver import LcgSolver
from nucs.solvers.solver import Solver
from tests.propagators.propagator_test import PropagatorTest
from tests.propagators.test_cumulative_general import is_schedule

# no task has a compulsory part, but over [3, 6) task 1 uses 1 of the 3 units, so task 0 starts at 4, not at 3
MOVE = [(3, 8), (3, 4), (3, 3), (1, 1), (1, 1), (1, 1), (1, 1)]
# the same tasks, already at their fixpoint
NO_MOVE = [(4, 8), *MOVE[1:]]


class TestCumulativeEnergy(PropagatorTest):
    @pytest.mark.parametrize(
        "domains,parameters,consistency_result,expected_domains",
        [
            (MOVE, [], PROP_CONSISTENCY, [[4, 8], [3, 4], [3, 3], [1, 1], [1, 1], [1, 1], [1, 1]]),
            # ... and the mirror: over [3, 6), task 0 must end at 5 or before
            (
                [(-2, 3), (4, 5), (3, 3), (1, 1), (1, 1), (1, 1), (1, 1)],
                [],
                PROP_CONSISTENCY,
                [[-2, 2], [4, 5], [3, 3], [1, 1], [1, 1], [1, 1], [1, 1]],
            ),
            # the smallest duration, the smallest demand and the largest capacity count: with them, all is free
            (
                [(3, 8), (3, 4), (1, 3), (1, 1), (1, 1), (0, 1), (1, 2)],
                [],
                PROP_CONSISTENCY,
                [[3, 8], [3, 4], [1, 3], [1, 1], [1, 1], [0, 1], [1, 2]],
            ),
            # three tasks of 2 units of time in [0, 5): 6 units for 5
            ([*[(0, 3)] * 3, *[(2, 2)] * 3, *[(1, 1)] * 3, (1, 1)], [], PROP_INCONSISTENCY, None),
            # no interval is overloaded, but task 2 cannot start before 1, nor after 0
            ([(0, 1), (2, 3), (0, 1), (2, 2), (2, 2), (2, 2), *[(1, 1)] * 3, (1, 1)], [], PROP_INCONSISTENCY, None),
        ],
    )
    def test_compute_domains(
        self,
        domains: list[int | tuple[int, int]],
        parameters: list[int],
        consistency_result: int,
        expected_domains: list[list[int]] | None,
    ) -> None:
        self.assert_compute_domains(
            compute_domains_cumulative_energy, domains, parameters, consistency_result, expected_domains
        )

    def test_soundness_against_brute_force(self) -> None:
        # long tasks with few compulsory parts; the explanations are checked too
        rng = random.Random(20270102)
        for _ in range(1000):
            n = rng.randint(2, 4)
            bounds = [(lo, lo + rng.randint(0, 4)) for lo in rng.choices(range(4), k=n)]
            bounds += [(lo, lo + rng.choice([0, 0, 0, 1])) for lo in rng.choices(range(1, 6), k=n)]
            bounds += [(lo, lo + rng.choice([0, 0, 0, 1])) for lo in rng.choices(range(1, 4), k=n)]
            capacity = rng.randint(1, 4)
            bounds.append((capacity, capacity))
            self.assert_sound_against_brute_force(compute_domains_cumulative_energy, bounds, [], is_schedule)

    def test_explanations_against_brute_force(self) -> None:
        # all the sub-boxes, also those that no search reaches; a demand and the capacity are free
        root = [(0, 4), (1, 4), (0, 3), (2, 2), (2, 2), (1, 1), (1, 1), (1, 2), (1, 1), (1, 2)]
        self.assert_explanations_against_brute_force(compute_domains_cumulative_energy, root, [], is_schedule)

    @pytest.mark.parametrize(
        "domains,literal,expected_rows",
        [
            # the interval [3, 5): task 1 runs in it, so task 0 cannot start at 2 or 3, where it fills it; task 2 is after
            # the interval
            (
                [(3, 8), (3, 4), (9, 20), (3, 3), (1, 1), (4, 4), *[(1, 1)] * 3, (1, 1)],
                (0, DOMAIN_MIN, 4),
                [
                    *[(0, DOMAIN_MIN, 2), (3, DOMAIN_MIN, 3), (6, DOMAIN_MIN, 1)],
                    *[(1, DOMAIN_MIN, 3), (1, DOMAIN_MAX, 4), (4, DOMAIN_MIN, 1), (7, DOMAIN_MIN, 1)],
                    (9, DOMAIN_MAX, 1),
                ],
            ),
            # 8 units of time for the 5 of [0, 5): one task of 2 units is not needed, and the others have no spare unit
            (
                [*[(0, 3)] * 4, *[(2, 2)] * 4, *[(1, 1)] * 4, (1, 1)],
                (-1, DOMAIN_MIN, 0),
                [
                    *[row for i in (1, 2, 3) for row in ((i, DOMAIN_MIN, 0), (i, DOMAIN_MAX, 3))],
                    *[row for i in (1, 2, 3) for row in ((4 + i, DOMAIN_MIN, 2), (8 + i, DOMAIN_MIN, 1))],
                    (12, DOMAIN_MAX, 1),
                ],
            ),
        ],
    )
    def test_explain(
        self,
        domains: list[tuple[int, int]],
        literal: tuple[int, int, int],
        expected_rows: list[tuple[int, int, int]],
    ) -> None:
        self.assert_explain(compute_domains_cumulative_energy, domains, [], literal, expected_rows)

    def test_filter_energy_against_the_rule(self) -> None:
        # the sweep over the ends of the intervals and the early exit of the loop over the tasks change no deduction
        rng = random.Random(20261215)
        for _ in range(2000):
            n = rng.randint(1, 5)
            p = np.array([rng.randint(0, 4) for _ in range(n)], dtype=np.int64)
            h = np.array([rng.randint(0, 3) for _ in range(n)], dtype=np.int64)
            est = np.array([rng.randint(0, 6) for _ in range(n)], dtype=np.int64)
            lst = np.array([e + rng.randint(0, 4) for e in est], dtype=np.int64)
            capacity = rng.randint(1, 4)
            expected_est, expected_lst = est.copy(), lst.copy()
            expected = _filter_energy_plain(expected_est, expected_lst, p, h, n, capacity)
            actual_est, actual_lst = est.copy(), lst.copy()
            actual = filter_energy(actual_est, actual_lst, p, h, n, capacity)
            instance = f"{est.tolist()} {lst.tolist()} {p.tolist()} {h.tolist()} {capacity}"
            assert (actual >= 0) == expected, instance
            if expected:
                assert actual_est.tolist() == expected_est.tolist(), instance
                assert actual_lst.tolist() == expected_lst.tolist(), instance
                assert actual == ((actual_est != est) | (actual_lst != lst)).sum(), instance

    def test_the_wait_grows_while_the_calls_change_nothing(self) -> None:
        state = np.zeros(3, dtype=np.int32)
        for _ in range(PATIENCE):
            assert not self._narrows(NO_MOVE, state)
        waits = []
        for _ in range(12):
            # a call that can narrow tells that the propagator works again; the next one that cannot continues the wait
            probe = state.copy()
            wait = 0
            while not self._narrows(MOVE, probe):
                wait += 1
            waits.append(wait)
            for _ in range(wait + 1):
                assert not self._narrows(NO_MOVE, state)
        assert waits == [min(1 << i, LONGEST_WAIT) for i in range(12)]

    def test_a_useful_call_ends_the_wait(self) -> None:
        state = np.zeros(3, dtype=np.int32)
        for _ in range(PATIENCE + 1):  # the last one is skipped
            assert not self._narrows(NO_MOVE, state)
        assert self._narrows(MOVE, state)
        for _ in range(PATIENCE - 1):
            assert not self._narrows(NO_MOVE, state)
        assert self._narrows(MOVE, state)

    @staticmethod
    def _narrows(domains: list[tuple[int, int]], state: np.ndarray) -> bool:
        """
        Calls the propagator, and tells whether it narrowed a domain. Its report must agree.
        """
        bounds = np.array(domains, dtype=np.int32)
        before = bounds.copy()
        state[STATE_REPORT] = 1  # as the engine does
        assert compute_domains_cumulative_energy(bounds, np.empty(0, dtype=np.int32), state) == PROP_CONSISTENCY
        narrowed = not np.array_equal(before, bounds)
        assert bool(state[STATE_REPORT]) == narrowed
        return narrowed

    @pytest.mark.parametrize("solver_class", [BacktrackSolver, LcgSolver])
    def test_the_rule_loses_no_solution(self, solver_class: type[Solver]) -> None:
        # five tasks that use 10 of the 12 units of a capacity of 2 during 6 units of time: the rule works in the search, and
        # it skips calls, so each schedule must come one time, with and without it
        durations, demands = [3, 2, 2, 1, 1], [1, 1, 1, 2, 1]
        found = []
        for energy in (False, True):
            problem = Problem([(0, 6 - d) for d in durations])
            constants = problem.add_variables([*durations, *demands, 2])
            variables = [*range(5), *range(constants, constants + 11)]
            problem.add_propagator(ALG_CUMULATIVE_GENERAL, variables)
            if energy:
                problem.add_propagator(ALG_CUMULATIVE_ENERGY, variables, redundant=True)
            solver = solver_class(problem, log_level="ERROR")
            found.append(sorted(tuple(solution[:5]) for solution in solver.find_all()))
        assert len(found[0]) > 0
        assert found[0] == found[1]

    def test_the_debug_mode_accepts_the_explanations(self) -> None:
        # the debug mode calls the propagator on assignments, so a call must refuse an overload of fixed starts too
        durations = [2, 5, 3]
        problem = Problem([(0, 10 - d) for d in durations])
        constants = problem.add_variables([*durations, 3, 2, 3, 3])
        variables = [*range(3), *range(constants, constants + 7)]
        problem.add_propagator(ALG_CUMULATIVE_GENERAL, variables)
        problem.add_propagator(ALG_CUMULATIVE_ENERGY, variables, redundant=True)
        # the order of the three tasks is free, and they have no slack: 2 + 5 + 3 = 10
        assert len(LcgSolver(problem, debug=True, log_level="ERROR").find_all()) == 6


def _filter_energy_plain(est: np.ndarray, lst: np.ndarray, p: np.ndarray, h: np.ndarray, n: int, capacity: int) -> bool:
    """
    Applies the energetic rule with no shortcut, in O(n^3): the reference of test_filter_energy_against_the_rule.
    """
    tasks = [i for i in range(n) if p[i] > 0 and h[i] > 0]
    lefts = sorted({t for i in tasks for t in (est[i], lst[i], est[i] + p[i])})
    rights = sorted({t for i in tasks for t in (est[i] + p[i], lst[i] + p[i], lst[i])})
    new_est, new_lst = est.copy(), lst.copy()
    for t1 in lefts:
        for t2 in rights:
            if t2 <= t1:
                continue
            length = t2 - t1
            cap_energy = capacity * length
            works = [max(0, min(length, p[j], est[j] + p[j] - t1, t2 - lst[j])) for j in range(n)]
            energy = sum(int(h[j]) * works[j] for j in tasks)
            if energy > cap_energy:
                return False
            for i in tasks:
                avail = cap_energy - (energy - h[i] * works[i])
                if avail < 0:
                    continue
                slack = avail // h[i]
                left_intersection = min(est[i] + p[i], t2) - max(est[i], t1)
                if left_intersection > 0 and h[i] * left_intersection > avail:
                    new_est[i] = max(new_est[i], t2 - slack)
                right_intersection = min(lst[i] + p[i], t2) - max(lst[i], t1)
                if right_intersection > 0 and h[i] * right_intersection > avail:
                    new_lst[i] = min(new_lst[i], t1 + slack - p[i])
    est[:] = new_est
    lst[:] = new_lst
    return True
