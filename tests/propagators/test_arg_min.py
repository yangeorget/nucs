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

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN, PROP_CONSISTENCY, PROP_ENTAILMENT, PROP_INCONSISTENCY
from nucs.problems.problem import Problem
from nucs.propagators.arg_min_propagator import compute_domains_arg_min
from nucs.propagators.propagators import ALG_ARG_MIN
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver
from nucs.statistics import STATS_IDX_SOLUTION_NB
from tests.propagators.propagator_test import PropagatorTest, random_bounds


class TestArgMin(PropagatorTest):
    @pytest.mark.parametrize(
        "domains,parameters,consistency_result,expected_domains",
        [
            # x_0 cannot go down to x_1
            ([(4, 6), (1, 2), (0, 4), (0, 2)], [0], PROP_CONSISTENCY, [[4, 6], [1, 2], [0, 4], [1, 2]]),
            # the same, with an index set that starts at -1
            ([(4, 6), (1, 2), (0, 4), (-1, 1)], [-1], PROP_CONSISTENCY, [[4, 6], [1, 2], [0, 4], [0, 1]]),
            # the tie-break: an x_j before the first minimum is above it
            ([(0, 9), (0, 9), (1, 1)], [0], PROP_CONSISTENCY, [[1, 9], [0, 8], [1, 1]]),
            # a fixed index before the first smallest maximum must reach it
            ([(1, 6), (3, 3), (0, 0)], [0], PROP_ENTAILMENT, [[1, 3], [3, 3], [0, 0]]),
            # x_1 cannot be smaller than x_0
            ([(0, 5), (5, 5), (1, 1)], [0], PROP_INCONSISTENCY, None),
            # only x_1 can be the first minimum, and no x_j can beat it
            ([(4, 5), (0, 1), (1, 3), (0, 2)], [0], PROP_ENTAILMENT, [[4, 5], [0, 1], [1, 3], [1, 1]]),
        ],
    )
    def test_compute_domains(
        self,
        domains: list[int | tuple[int, int]],
        parameters: list[int],
        consistency_result: int,
        expected_domains: list[list[int]] | None,
    ) -> None:
        self.assert_compute_domains(compute_domains_arg_min, domains, parameters, consistency_result, expected_domains)

    def test_soundness_against_brute_force(self) -> None:
        # the propagator is sound and bounds consistent; the index bounds go one step out of the index set on each
        # side, to examine the offset
        rng = random.Random(20261216)
        for _ in range(500):
            n = rng.randint(1, 4)
            offset = rng.randint(-2, 2)

            def is_solution(p: tuple[int, ...], n: int = n, offset: int = offset) -> bool:
                return p[n] == offset + p[:n].index(min(p[:n]))

            bounds = random_bounds(rng, n, 0, 4) + random_bounds(rng, 1, offset - 1, offset + n)
            self.assert_sound_against_brute_force(compute_domains_arg_min, bounds, [offset], is_solution)
            self.assert_bounds_consistent_against_brute_force(compute_domains_arg_min, bounds, [offset], is_solution)

    @pytest.mark.parametrize(
        "domains,parameters,literal,expected_rows",
        [
            # positions before the index: x_first and the bound of each position
            ([(4, 6), (1, 2), (0, 4), (0, 2)], [0], (3, DOMAIN_MIN, 1), [(1, DOMAIN_MAX, 3), (0, DOMAIN_MIN, 4)]),
            # a failure: the bound of the index, and the only position left
            (
                [(0, 5), (5, 5), (1, 1)],
                [0],
                (-1, DOMAIN_MIN, 0),
                [(2, DOMAIN_MIN, 1), (0, DOMAIN_MAX, 5), (1, DOMAIN_MIN, 5)],
            ),
        ],
    )
    def test_explain(
        self,
        domains: list[tuple[int, int]],
        parameters: list[int],
        literal: tuple[int, int, int],
        expected_rows: list[tuple[int, int, int]],
    ) -> None:
        self.assert_explain(compute_domains_arg_min, domains, parameters, literal, expected_rows)

    @pytest.mark.parametrize(
        "root,offset", [([(0, 2), (0, 2), (0, 2), (0, 2)], 0), ([(1, 3), (0, 2), (1, 3), (-1, 1)], -1)]
    )
    def test_explanations_against_brute_force(self, root: list[tuple[int, int]], offset: int) -> None:
        self.assert_explanations_against_brute_force(
            compute_domains_arg_min, root, [offset], lambda p: p[-1] == offset + p[:-1].index(min(p[:-1]))
        )

    @pytest.mark.parametrize("index,solution_nb", [((0, 2), 27), ((1, 1), 8)])
    def test_solve_all(self, index: tuple[int, int], solution_nb: int) -> None:
        # with index = 1: x_1 < x_0 and x_1 <= x_2, 2 solutions for x_1 = 1 and 6 for x_1 = 0
        problem = Problem(domains=[(0, 2), (0, 2), (0, 2), index])
        problem.add_propagator(ALG_ARG_MIN, [0, 1, 2, 3], [0])
        solver = BacktrackSolver(problem)
        solver.solve_all()
        assert solver.statistics[STATS_IDX_SOLUTION_NB] == solution_nb
