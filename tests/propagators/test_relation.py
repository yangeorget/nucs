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
from nucs.propagators.relation_propagator import STATE_LIVE, compute_domains_relation, get_state_relation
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

    @pytest.mark.parametrize("content", [0, 1_000_000, -1_000_000])
    def test_compute_domains_writes_the_scratch_bounds_before_it_reads_them(self, content: int) -> None:
        # the hint cells after the live permutation hold the bounds of the valid tuples during a call only: whatever
        # they hold before the call, the result is the same. A call that read them first would keep 0 as a bound
        parameters = [0, 7, 1, 4, 2, -7, 3, 3]
        n, tuple_nb = 2, 4
        trailed_nb, hint_nb = get_state_relation(n, parameters)
        assert trailed_nb + hint_nb == STATE_LIVE + tuple_nb + 2 * n
        prop_state = np.zeros(trailed_nb + hint_nb, dtype=np.int32)
        prop_state[STATE_LIVE + tuple_nb :] = content
        domains = np.array([[-5, 5], [-5, 5]], dtype=np.int32)
        assert compute_domains_relation(domains, np.array(parameters, dtype=np.int32), prop_state) == PROP_CONSISTENCY
        assert domains.tolist() == [[1, 3], [3, 4]]
