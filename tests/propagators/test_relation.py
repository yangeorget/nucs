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

from nucs.constants import LOG_LEVEL_ERROR, PROP_CONSISTENCY, PROP_ENTAILMENT, PROP_INCONSISTENCY
from nucs.problems.problem import Problem
from nucs.propagators.propagators import ALG_RELATION
from nucs.propagators.relation_propagator import (
    STATE_DEAD_NB,
    STATE_LIVE,
    compute_domains_relation,
    get_state_relation,
)
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver
from tests.propagators.propagator_test import PropagatorTest, random_bounds


class TestRelation(PropagatorTest):
    @pytest.mark.parametrize(
        "domains,parameters,consistency_result,expected_domains",
        [
            ([(-5, 5), (-5, 5)], [0, 7, 1, 4, 2, -7, 3, 3], PROP_CONSISTENCY, [[1, 3], [3, 4]]),
            (
                [(0, 3), (0, 3), (1, 8)],
                [
                    0,
                    1,
                    0,
                    0,
                    2,
                    0,
                    0,
                    3,
                    0,
                    1,
                    1,
                    1,
                    1,
                    2,
                    2,
                    1,
                    3,
                    3,
                    2,
                    1,
                    2,
                    2,
                    2,
                    4,
                    2,
                    3,
                    6,
                    3,
                    1,
                    3,
                    3,
                    2,
                    6,
                    3,
                    3,
                    9,
                ],
                PROP_CONSISTENCY,
                [[1, 3], [1, 3], [1, 6]],
            ),
            ([(0, 3), (0, 3)], [4, 5], PROP_INCONSISTENCY, None),
            ([(0, 3), (0, 3)], [1, 2], PROP_ENTAILMENT, [[1, 1], [2, 2]]),
            ([0, 1, (0, 5)], [0, 1, 0, 0, 2, 1, 0, 3, 2, 1, 2, 3, 1, 3, 4, 2, 3, 5], PROP_ENTAILMENT, None),
            ([0, 2, (0, 5)], [0, 1, 0, 0, 2, 1, 0, 3, 2, 1, 2, 3, 1, 3, 4, 2, 3, 5], PROP_ENTAILMENT, None),
            ([0, 3, (0, 5)], [0, 1, 0, 0, 2, 1, 0, 3, 2, 1, 2, 3, 1, 3, 4, 2, 3, 5], PROP_ENTAILMENT, None),
            ([2, 3, (0, 5)], [0, 1, 0, 0, 2, 1, 0, 3, 2, 1, 2, 3, 1, 3, 4, 2, 3, 5], PROP_ENTAILMENT, None),
            ([1, 3, (0, 5)], [0, 1, 0, 0, 2, 1, 0, 3, 2, 1, 2, 3, 1, 3, 4, 2, 3, 5], PROP_ENTAILMENT, None),
            ([1, 2, (0, 5)], [0, 1, 0, 0, 2, 1, 0, 3, 2, 1, 2, 3, 1, 3, 4, 2, 3, 5], PROP_ENTAILMENT, None),
        ],
    )
    def test_compute_domains(
        self,
        domains: list[int | tuple[int, int]],
        parameters: list[int],
        consistency_result: int,
        expected_domains: list[list[int]] | None,
    ) -> None:
        self.assert_compute_domains(compute_domains_relation, domains, parameters, consistency_result, expected_domains)

    def test_find_all_no_variable(self) -> None:
        # no allowed tuple, so no solution; it divided by zero
        problem = Problem([(0, 1)])
        problem.add_propagator(ALG_RELATION, [], [])
        assert BacktrackSolver(problem, log_level=LOG_LEVEL_ERROR).find_all() == []

    def test_soundness_against_brute_force(self) -> None:
        rng = random.Random(20260918)
        for _ in range(1000):
            n = rng.randint(1, 3)
            tuples = {tuple(rng.randint(0, 3) for _ in range(n)) for _ in range(rng.randint(1, 8))}
            parameters = [value for t in sorted(tuples) for value in t]

            def is_solution(p: tuple[int, ...], tuples: set[tuple[int, ...]] = tuples) -> bool:
                return p in tuples

            self.assert_sound_against_brute_force(
                compute_domains_relation, random_bounds(rng, n, 0, 3), parameters, is_solution
            )

    @pytest.mark.parametrize("backtrack", [False, True])
    def test_live_set_is_sound(self, backtrack: bool) -> None:
        # the brute-force test uses a new block for each call, so it checks only a live set with all the tuples
        for seed in range(200):
            rng = np.random.default_rng(seed)
            n = int(rng.integers(2, 4))
            tuples = np.unique(rng.integers(0, 6, (30, n)), axis=0)
            rng.shuffle(tuples)  # the order of the tuples gives the order of the swaps
            domains = np.array([(0, 5)] * n, dtype=np.int32)
            self.assert_live_set_is_sound(
                compute_domains_relation, domains, tuples.flatten().tolist(), rng, backtrack, f"seed {seed}"
            )

    def test_live_set_has_only_the_valid_tuples(self) -> None:
        # the scan tests each live tuple, so a live set that keeps an invalid tuple gives the same result, only slower
        tuples = [(0, 7), (1, 4), (2, -7), (3, 3), (4, 0)]
        parameters = np.array(tuples, dtype=np.int32).flatten()
        prop_state = np.zeros(sum(get_state_relation(2, parameters.tolist())), dtype=np.int32)
        for domains, valid in (([(0, 3), (0, 9)], {0, 1, 3}), ([(1, 3), (0, 9)], {1, 3})):
            domains_arr = np.array(domains, dtype=np.int32)
            assert compute_domains_relation(domains_arr, parameters, prop_state) == PROP_CONSISTENCY
            live_nb = len(tuples) - prop_state[STATE_DEAD_NB]
            assert set(prop_state[STATE_LIVE : STATE_LIVE + live_nb].tolist()) == valid

    @pytest.mark.parametrize("content", [0, 1_000_000, -1_000_000])
    def test_compute_domains_writes_the_scratch_bounds_before_it_reads_them(self, content: int) -> None:
        # the hint cells after the permutation hold the bounds of the valid tuples only during a call: their content
        # before the call must not change the result
        parameters = [0, 7, 1, 4, 2, -7, 3, 3]
        n, tuple_nb = 2, 4
        trailed_nb, hint_nb = get_state_relation(n, parameters)
        assert trailed_nb + hint_nb == STATE_LIVE + tuple_nb + 2 * n
        prop_state = np.zeros(trailed_nb + hint_nb, dtype=np.int32)
        prop_state[STATE_LIVE + tuple_nb :] = content
        domains = np.array([[-5, 5], [-5, 5]], dtype=np.int32)
        assert compute_domains_relation(domains, np.array(parameters, dtype=np.int32), prop_state) == PROP_CONSISTENCY
        assert domains.tolist() == [[1, 3], [3, 4]]
