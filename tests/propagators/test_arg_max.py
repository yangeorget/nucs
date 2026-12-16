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
import random

import pytest

from nucs.constants import PROP_CONSISTENCY, PROP_ENTAILMENT, PROP_INCONSISTENCY
from nucs.problems.problem import Problem
from nucs.propagators.arg_max_propagator import compute_domains_arg_max
from nucs.propagators.propagators import ALG_ARG_MAX
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver
from nucs.statistics import STATS_IDX_SOLUTION_NB
from tests.propagators.propagator_test import PropagatorTest, random_bounds


class TestArgMax(PropagatorTest):
    @pytest.mark.parametrize(
        "domains,parameters,consistency_result,expected_domains",
        [
            # x_0 cannot reach x_1, and x_1 caps x_0 and x_1 because x_2 can be the first maximum
            ([(0, 2), (3, 4), (1, 5), (0, 2)], [0], PROP_CONSISTENCY, [[0, 2], [3, 4], [1, 5], [1, 2]]),
            # the same, with an index set that starts at 1
            ([(0, 2), (3, 4), (1, 5), (1, 3)], [1], PROP_CONSISTENCY, [[0, 2], [3, 4], [1, 5], [2, 3]]),
            # a fixed index after x_0 must be larger than the minimum of x_0
            ([(2, 4), (0, 6), (0, 3), (1, 1)], [0], PROP_CONSISTENCY, [[2, 4], [3, 6], [0, 3], [1, 1]]),
            # the tie-break: an x_j before the first maximum is below it
            ([(0, 9), (0, 9), (1, 1)], [0], PROP_CONSISTENCY, [[0, 8], [1, 9], [1, 1]]),
            # a fixed index before the first largest minimum must reach it
            ([(0, 5), (3, 3), (0, 0)], [0], PROP_ENTAILMENT, [[3, 5], [3, 3], [0, 0]]),
            # x_1 cannot be larger than x_0
            ([(5, 5), (0, 5), (1, 1)], [0], PROP_INCONSISTENCY, None),
            # the index is out of the index set
            ([(0, 1), (2, 3)], [0], PROP_INCONSISTENCY, None),
            # only x_1 can be the first maximum, and no x_j can beat it
            ([(1, 2), (5, 6), (3, 5), (0, 2)], [0], PROP_ENTAILMENT, [[1, 2], [5, 6], [3, 5], [1, 1]]),
            # already at the fixpoint
            ([(0, 3), (0, 3), (0, 1)], [0], PROP_CONSISTENCY, [[0, 3], [0, 3], [0, 1]]),
        ],
    )
    def test_compute_domains(
        self,
        domains: list[int | tuple[int, int]],
        parameters: list[int],
        consistency_result: int,
        expected_domains: list[list[int]] | None,
    ) -> None:
        self.assert_compute_domains(compute_domains_arg_max, domains, parameters, consistency_result, expected_domains)

    def test_soundness_against_brute_force(self) -> None:
        # the propagator is sound and bounds consistent; the index bounds go one step out of the index set on each
        # side, to examine the offset
        rng = random.Random(20261216)
        for _ in range(500):
            n = rng.randint(1, 4)
            offset = rng.randint(-2, 2)

            def is_solution(p: tuple[int, ...], n: int = n, offset: int = offset) -> bool:
                return p[n] == offset + p[:n].index(max(p[:n]))

            bounds = random_bounds(rng, n, 0, 4) + random_bounds(rng, 1, offset - 1, offset + n)
            self.assert_sound_against_brute_force(compute_domains_arg_max, bounds, [offset], is_solution)
            self.assert_bounds_consistent_against_brute_force(compute_domains_arg_max, bounds, [offset], is_solution)

    @pytest.mark.parametrize("index,solution_nb", [((0, 2), 27), ((1, 1), 8)])
    def test_solve_all(self, index: tuple[int, int], solution_nb: int) -> None:
        # with index = 1: x_1 > x_0 and x_1 >= x_2, 2 solutions for x_1 = 1 and 6 for x_1 = 2
        problem = Problem(domains=[(0, 2), (0, 2), (0, 2), index])
        problem.add_propagator(ALG_ARG_MAX, [0, 1, 2, 3], [0])
        solver = BacktrackSolver(problem)
        solver.solve_all()
        assert solver.statistics[STATS_IDX_SOLUTION_NB] == solution_nb
