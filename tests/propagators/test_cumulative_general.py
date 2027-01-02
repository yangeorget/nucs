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

import pytest

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN, PROP_CONSISTENCY, PROP_ENTAILMENT, PROP_INCONSISTENCY
from nucs.problems.problem import Problem
from nucs.propagators.cumulative_general_propagator import (
    compute_domains_cumulative_general,
    is_vacuous_cumulative_general,
)
from nucs.propagators.propagators import ALG_CUMULATIVE_GENERAL
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver
from tests.propagators.propagator_test import PropagatorTest


class TestCumulativeGeneral(PropagatorTest):
    @pytest.mark.parametrize(
        "domains,parameters,consistency_result,expected_domains",
        [
            # task 0 runs during [2, 3) whatever its start: the peak raises the capacity
            (
                [(0, 2), (0, 9), (3, 3), (1, 1), (2, 2), (1, 1), (1, 3)],
                [],
                PROP_CONSISTENCY,
                [[0, 2], [0, 9], [3, 3], [1, 1], [2, 2], [1, 1], [2, 3]],
            ),
            # task 0 is at [2, 5): task 1 cannot start in 1..4 (its smallest duration is 2), so it starts at 5 or later
            (
                [(2, 2), (1, 9), (3, 3), (2, 4), (1, 1), (1, 1), (1, 1)],
                [],
                PROP_CONSISTENCY,
                [[2, 2], [5, 9], [3, 3], [2, 4], [1, 1], [1, 1], [1, 1]],
            ),
            # ... and the mirror: it cannot start in 1..4, so it starts at 0
            (
                [(2, 2), (0, 4), (3, 3), (2, 2), (1, 1), (1, 1), (1, 1)],
                [],
                PROP_ENTAILMENT,
                [[2, 2], [0, 0], [3, 3], [2, 2], [1, 1], [1, 1], [1, 1]],
            ),
            # no place for task 1, which can have no demand: it gets none, and nothing is left to check
            (
                [(0, 0), (1, 3), (5, 5), (1, 1), (1, 1), (0, 1), (1, 1)],
                [],
                PROP_ENTAILMENT,
                [[0, 0], [1, 3], [5, 5], [1, 1], [1, 1], [0, 0], [1, 1]],
            ),
            # the best place for task 1 leaves 2 units, at the time 3
            (
                [(0, 0), (1, 3), (3, 3), (1, 1), (2, 2), (0, 9), (3, 3)],
                [],
                PROP_CONSISTENCY,
                [[0, 0], [1, 3], [3, 3], [1, 1], [2, 2], [0, 3], [3, 3]],
            ),
            # task 1 starts at 0 or 1, before task 0: its longest place is [0, 4)
            (
                [(4, 4), (0, 1), (2, 2), (1, 9), (1, 1), (1, 1), (1, 1)],
                [],
                PROP_CONSISTENCY,
                [[4, 4], [0, 1], [2, 2], [1, 4], [1, 1], [1, 1], [1, 1]],
            ),
            # two tasks that run at the same time
            ([(0, 0), (0, 0), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1)], [], PROP_INCONSISTENCY, None),
            # task 1 has no start
            ([(1, 1), (0, 2), (2, 2), (2, 2), (1, 1), (1, 1), (1, 1)], [], PROP_INCONSISTENCY, None),
            # a demand larger than the capacity
            ([(0, 9), (2, 2), (3, 4), (1, 2)], [], PROP_INCONSISTENCY, None),
            # ... which is possible when the duration is 0
            ([(0, 9), (0, 2), (3, 3), (1, 2)], [], PROP_CONSISTENCY, [[0, 9], [0, 2], [3, 3], [1, 2]]),
            # the two tasks can run together
            (
                [(0, 9), (0, 9), (1, 4), (1, 4), (1, 2), (1, 2), (4, 5)],
                [],
                PROP_ENTAILMENT,
                [[0, 9], [0, 9], [1, 4], [1, 4], [1, 2], [1, 2], [4, 5]],
            ),
            # one call fixes the tasks 2 and 3 where they overlap: not entailed, and the next call fails
            (
                [
                    (2, 3),
                    (2, 2),
                    (4, 6),
                    (2, 5),
                    (2, 2),
                    (1, 1),
                    (2, 2),
                    (2, 2),
                    (3, 3),
                    (1, 1),
                    (3, 3),
                    (1, 1),
                    (3, 3),
                ],
                [],
                PROP_INCONSISTENCY,
                None,
            ),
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
            compute_domains_cumulative_general, domains, parameters, consistency_result, expected_domains
        )

    def test_soundness_against_brute_force(self) -> None:
        # the durations and the demands are often fixed, else the boxes have no compulsory part
        rng = random.Random(20270101)
        for _ in range(3000):
            n = rng.randint(1, 3)
            bounds = [(lo, lo + rng.randint(0, 3)) for lo in rng.choices(range(4), k=n)]
            bounds += [(lo, lo + rng.choice([0, 0, 1])) for lo in rng.choices(range(4), k=n)]
            bounds += [(lo, lo + rng.choice([0, 0, 1])) for lo in rng.choices(range(3), k=n)]
            capacity = rng.randint(1, 3)
            bounds.append((capacity, capacity + rng.choice([0, 0, 1])))
            self.assert_sound_against_brute_force(compute_domains_cumulative_general, bounds, [], is_schedule)

    def test_explanations_against_brute_force(self) -> None:
        # a demand, a duration and the capacity are free: all the sub-boxes, also those that no search reaches
        root = [(0, 3), (0, 3), (1, 2), (2, 2), (1, 1), (0, 2), (1, 2)]
        self.assert_explanations_against_brute_force(compute_domains_cumulative_general, root, [], is_schedule)

    @pytest.mark.parametrize(
        "domains,literal,expected_rows",
        [
            # the time 2 explains a start of 3 or more; the capacity could be 1 with these demands, so 0 is not needed
            (
                [(0, 2), (1, 9), (0, 9), (5, 5), (2, 2), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1)],
                (1, DOMAIN_MIN, 3),
                [
                    *[(0, DOMAIN_MIN, -2), (0, DOMAIN_MAX, 2), (3, DOMAIN_MIN, 5), (6, DOMAIN_MIN, 1)],
                    *[(1, DOMAIN_MIN, 1), (4, DOMAIN_MIN, 2), (7, DOMAIN_MIN, 1), (9, DOMAIN_MAX, 1)],
                ],
            ),
            # three tasks at the time 0, and two are enough for the failure
            (
                [(0, 0), (0, 0), (0, 0), (1, 1), (1, 1), (1, 1), (1, 1), (2, 2), (2, 2), (3, 3)],
                (-1, DOMAIN_MIN, 0),
                [
                    *[(1, DOMAIN_MIN, 0), (1, DOMAIN_MAX, 0), (4, DOMAIN_MIN, 1), (7, DOMAIN_MIN, 2)],
                    *[(2, DOMAIN_MIN, 0), (2, DOMAIN_MAX, 0), (5, DOMAIN_MIN, 1), (8, DOMAIN_MIN, 2)],
                    (9, DOMAIN_MAX, 3),
                ],
            ),
            # task 3 has no start because of task 2; task 0 has one, and its walk must leave no row for task 1
            (
                [(0, 1), (1, 1), (10, 10), (9, 12), (1, 1), (3, 3), (9, 9), (2, 2), *[(1, 1)] * 5],
                (-1, DOMAIN_MIN, 0),
                [
                    *[(3, DOMAIN_MIN, 9), (3, DOMAIN_MAX, 12), (7, DOMAIN_MIN, 2), (11, DOMAIN_MIN, 1)],
                    *[(2, DOMAIN_MIN, 4), (2, DOMAIN_MAX, 10), (6, DOMAIN_MIN, 9), (10, DOMAIN_MIN, 1)],
                    (12, DOMAIN_MAX, 1),
                ],
            ),
            # no demand for task 1: it starts while task 0 runs
            (
                [(0, 0), (1, 3), (9, 9), (1, 1), (1, 1), (0, 1), (1, 1)],
                (5, DOMAIN_MAX, 0),
                [
                    *[(0, DOMAIN_MIN, -5), (0, DOMAIN_MAX, 1), (2, DOMAIN_MIN, 9), (4, DOMAIN_MIN, 1)],
                    *[(1, DOMAIN_MIN, 1), (1, DOMAIN_MAX, 3), (3, DOMAIN_MIN, 1), (6, DOMAIN_MAX, 1)],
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
        self.assert_explain(compute_domains_cumulative_general, domains, [], literal, expected_rows)

    @pytest.mark.parametrize(
        "domains,vacuous",
        [
            # the third task has no duration, so its demand does not count: 1 + 2 units at most
            ([(0, 3), (0, 3), (0, 3), (1, 2), (1, 2), (0, 0), (1, 1), (0, 2), (5, 5), (3, 4)], True),
            ([(0, 3), (0, 3), (0, 3), (1, 2), (1, 2), (0, 0), (1, 1), (0, 2), (5, 5), (2, 4)], False),
            # no task has a duration: a negative capacity is violated by a use of 0
            ([(0, 3), (0, 3), (0, 0), (0, 0), (9, 9), (9, 9), (0, 0)], True),
            ([(0, 3), (0, 3), (0, 0), (0, 0), (9, 9), (9, 9), (-1, -1)], False),
        ],
    )
    def test_is_vacuous(self, domains: list[tuple[int, int]], vacuous: bool) -> None:
        assert is_vacuous_cumulative_general(len(domains), [], domains) == vacuous
        problem = Problem(domains)
        problem.add_propagator(ALG_CUMULATIVE_GENERAL, range(len(domains)))
        assert problem.propagator_nb == (0 if vacuous else 1)
        if vacuous:  # post the propagator without the check: it must remove no solution
            posted = Problem(domains)
            posted.propagators.append((list(range(len(domains))), ALG_CUMULATIVE_GENERAL, []))
            posted.propagator_nb += 1
            dropped_solution_nb = len(BacktrackSolver(problem, log_level="ERROR").find_all())
            assert len(BacktrackSolver(posted, log_level="ERROR").find_all()) == dropped_solution_nb

    def test_find_all(self) -> None:
        # two tasks of 1 unit of time in 0..2 on a capacity of 1: 6 schedules when both have a demand, 9 in each of the
        # 3 other cases
        problem = Problem([(0, 2), (0, 2), (1, 1), (1, 1), (0, 1), (0, 1), (1, 1)])
        problem.add_propagator(ALG_CUMULATIVE_GENERAL, range(7))
        assert len(BacktrackSolver(problem).find_all()) == 6 + 3 * 9


def is_schedule(point: tuple[int, ...]) -> bool:
    """
    Tells whether the tasks never use more than the capacity. The use is the largest at the start of a task.
    """
    n = len(point) // 3
    tasks = list(zip(point[:n], point[n : 2 * n], point[2 * n : 3 * n], strict=True))
    return all(sum(r for s, d, r in tasks if s <= t < s + d) <= point[3 * n] for t in point[:n])
