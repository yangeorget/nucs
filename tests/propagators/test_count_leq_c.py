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

import numpy as np
import pytest

from nucs.constants import PROP_CONSISTENCY, PROP_ENTAILMENT, PROP_INCONSISTENCY
from nucs.propagators.count_leq_c_propagator import compute_domains_count_leq_c
from tests.propagators.propagator_test import PropagatorTest


class TestCountLeqC(PropagatorTest):
    @pytest.mark.parametrize(
        "domains,parameters,consistency_result,expected_domains",
        [
            # c below 0: no domain moves a count, so only the test before the scan finds it
            ([(1, 3), (2, 4)], [2, -1], PROP_INCONSISTENCY, None),
            # c at least n: entailed before the scan
            ([(1, 3), (2, 4)], [2, 2], PROP_ENTAILMENT, [[1, 3], [2, 4]]),
            (
                [(1, 4), (3, 5), (3, 6), (6, 8), 3, 5],
                [5, 0],
                PROP_INCONSISTENCY,
                None,
            ),
            (
                [(1, 4), (3, 5), (3, 6), (6, 8), 3, 5],
                [5, 1],
                PROP_CONSISTENCY,
                [[1, 4], [3, 4], [3, 6], [6, 8], [3, 3], [5, 5]],
            ),
            (
                [(1, 4), (3, 5), (3, 5), (6, 8), 3, 5],
                [5, 1],
                PROP_ENTAILMENT,
                [[1, 4], [3, 4], [3, 4], [6, 8], [3, 3], [5, 5]],
            ),
            (
                [(3, 7), (6, 8), (6, 8), (1, 2)],
                [5, 1],
                PROP_ENTAILMENT,
                [[3, 7], [6, 8], [6, 8], [1, 2]],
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
            compute_domains_count_leq_c, domains, parameters, consistency_result, expected_domains
        )

    @pytest.mark.parametrize("backtrack", [False, True])
    def test_live_set_is_sound(self, backtrack: bool) -> None:
        # 100 seeds: n straddles LIVE_SET_MIN_ARITY, so both the plain scan and the live set are well sampled
        for seed in range(100):
            rng = np.random.default_rng(seed)
            n = int(rng.integers(3, 40))
            a = int(rng.integers(0, 5))
            c = int(rng.integers(0, n + 1))
            domains = np.empty((n, 2), dtype=np.int32)
            for i in range(n):
                lo = int(rng.integers(0, 5))
                domains[i] = (lo, lo + int(rng.integers(0, 5)))
            self.assert_live_set_is_sound(compute_domains_count_leq_c, domains, [a, c], rng, backtrack, f"seed {seed}")
