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

import numpy as np
import pytest

from nucs.constants import PROP_CONSISTENCY, PROP_ENTAILMENT, PROP_INCONSISTENCY
from nucs.problems.problem import Problem
from nucs.propagators.lexleq_propagator import STATE_Q, STATE_R, compute_domains_lexleq, get_state_lexleq
from nucs.propagators.propagators import ALG_LEXLEQ
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver
from nucs.statistics import STATS_IDX_SOLUTION_NB
from tests.propagators.propagator_test import PropagatorTest, random_bounds


class TestLexleq(PropagatorTest):
    @pytest.mark.parametrize(
        "domains,parameters,consistency_result,expected_domains",
        [
            ([(0, 1), 0, 1, 1], [], PROP_ENTAILMENT, [[0, 1], [0, 0], [1, 1], [1, 1]]),
            ([(0, 1), (0, 1), (0, 1), (0, 1)], [], PROP_CONSISTENCY, [[0, 1], [0, 1], [0, 1], [0, 1]]),
            ([0, 0, 0, 0], [], PROP_ENTAILMENT, None),
            ([0, 0, 0, 1], [], PROP_ENTAILMENT, None),
            ([0, 0, 1, 0], [], PROP_ENTAILMENT, None),
            ([0, 0, 1, 1], [], PROP_ENTAILMENT, None),
            ([0, 1, 0, 0], [], PROP_INCONSISTENCY, None),
            ([0, 1, 0, 1], [], PROP_ENTAILMENT, None),
            ([0, 1, 1, 0], [], PROP_ENTAILMENT, None),
            ([0, 1, 1, 1], [], PROP_ENTAILMENT, None),
            ([1, 0, 0, 0], [], PROP_INCONSISTENCY, None),
            ([1, 0, 0, 1], [], PROP_INCONSISTENCY, None),
            ([1, 0, 1, 0], [], PROP_ENTAILMENT, None),
            ([1, 0, 1, 1], [], PROP_ENTAILMENT, None),
            ([1, 1, 0, 0], [], PROP_INCONSISTENCY, None),
            ([1, 1, 0, 1], [], PROP_INCONSISTENCY, None),
            ([1, 1, 1, 0], [], PROP_INCONSISTENCY, None),
            ([1, 1, 1, 1], [], PROP_ENTAILMENT, None),
            # n=3, exercises compute_domains_2 while loop body (all 4 equal at position 1)
            (
                [(0, 2), 5, (0, 2), (0, 2), 5, (0, 2)],
                [],
                PROP_CONSISTENCY,
                [[0, 2], [5, 5], [0, 2], [0, 2], [5, 5], [0, 2]],
            ),
            # n=3, routes to compute_domains_2's x[i,DOMAIN_MIN] > y[i,DOMAIN_MAX] branch (forces xq < yq)
            (
                [(0, 2), (3, 5), 0, (0, 2), (0, 2), 5],
                [],
                PROP_CONSISTENCY,
                [[0, 1], [3, 5], [0, 0], [1, 2], [0, 2], [5, 5]],
            ),
            # n=3, routes to compute_domains_3 via x[i,DOMAIN_MAX] == y[i,DOMAIN_MIN] branch
            (
                [(0, 2), (0, 2), 0, (0, 2), (2, 5), 5],
                [],
                PROP_CONSISTENCY,
                [[0, 2], [0, 2], [0, 0], [0, 2], [2, 5], [5, 5]],
            ),
            # n=4, exercises compute_domains_3 while loop body
            (
                [(0, 2), (0, 2), 5, 0, (0, 2), (2, 5), 5, 5],
                [],
                PROP_CONSISTENCY,
                [[0, 2], [0, 2], [5, 5], [0, 0], [0, 2], [2, 5], [5, 5], [5, 5]],
            ),
            # n=4, exercises compute_domains_4 while loop body and forces xq < yq
            (
                [(0, 2), (2, 5), 5, 5, (0, 2), (0, 2), 5, 0],
                [],
                PROP_CONSISTENCY,
                [[0, 1], [2, 5], [5, 5], [5, 5], [1, 2], [0, 2], [5, 5], [0, 0]],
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
        self.assert_compute_domains(compute_domains_lexleq, domains, parameters, consistency_result, expected_domains)

    def test_solve_1(self) -> None:
        problem = Problem(domains=[(0, 1), (0, 1), (0, 1), (0, 1)])
        problem.add_propagator(ALG_LEXLEQ, [0, 1, 2, 3])
        solver = BacktrackSolver(problem)
        solver.solve_all()
        assert solver.statistics[STATS_IDX_SOLUTION_NB] == 10

    def test_solve_2(self) -> None:
        problem = Problem(domains=[(1, 1), (0, 1), (0, 1), (0, 1)])
        problem.add_propagator(ALG_LEXLEQ, [0, 1, 2, 3])
        solver = BacktrackSolver(problem)
        solver.solve_all()
        assert solver.statistics[STATS_IDX_SOLUTION_NB] == 3

    def test_soundness_against_brute_force(self) -> None:
        rng = random.Random(20260918)
        for _ in range(1000):
            n = rng.randint(1, 3)

            def is_solution(p: tuple[int, ...], n: int = n) -> bool:
                return p[:n] <= p[n:]

            self.assert_sound_against_brute_force(
                compute_domains_lexleq, random_bounds(rng, 2 * n, 0, 3), [], is_solution
            )

    @pytest.mark.parametrize("backtrack", [False, True])
    def test_scan_positions_are_sound(self, backtrack: bool) -> None:
        # the state has no live set, but the check is the same one: a call that starts at the saved positions q and r
        # must give the result of a call that starts at 0
        for seed in range(400):
            rng = np.random.default_rng(seed)
            n = int(rng.integers(3, 6))
            mins = rng.integers(0, 2, 2 * n)
            domains = np.stack([mins, mins + rng.integers(0, 3, 2 * n)], axis=1).astype(np.int32)
            self.assert_live_set_is_sound(compute_domains_lexleq, domains, [], rng, backtrack, f"seed {seed}")

    def test_scan_positions_are_saved(self) -> None:
        # a scan that starts at 0 again gives the same result, only slower
        # x0 = y0 is enforced, x1 <= y1 can be strict, x2 = y2 are ground, x3 <= y3 can be strict
        domains = np.array([(2, 3), (0, 2), (1, 1), (0, 2), (0, 2), (0, 2), (1, 1), (0, 2)], dtype=np.int32)
        prop_state = np.zeros(sum(get_state_lexleq(len(domains), [])), dtype=np.int32)
        assert compute_domains_lexleq(domains, np.empty(0, dtype=np.int32), prop_state) == PROP_CONSISTENCY
        assert (prop_state[STATE_Q], prop_state[STATE_R]) == (1, 3)
