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

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN, PROP_CONSISTENCY, PROP_ENTAILMENT, PROP_INCONSISTENCY
from nucs.propagators.neq_c_reif_propagator import compute_domains_neq_c_reif
from tests.propagators.propagator_test import PropagatorTest

INT32_MAX = np.iinfo(np.int32).max
INT32_MIN = np.iinfo(np.int32).min


class TestNeqCReif(PropagatorTest):
    @pytest.mark.parametrize("c", [-1, 0, 1, 2, 3])
    def test_bound_consistency_against_brute_force(self, c: int) -> None:
        # the reified propagator must compute the exact bound-consistent projection of b <=> (x != c)
        for b_dom in [(0, 0), (1, 1), (0, 1)]:
            for xl in range(-2, 5):
                for xu in range(xl, 5):
                    feasible = [
                        (bv, xv)
                        for bv in range(b_dom[0], b_dom[1] + 1)
                        for xv in range(xl, xu + 1)
                        if bv == (1 if xv != c else 0)
                    ]
                    domains = np.array([list(b_dom), [xl, xu]], dtype=np.int32)
                    status = compute_domains_neq_c_reif(
                        domains, np.array([c], dtype=np.int32), np.empty(0, dtype=np.int32)
                    )
                    if not feasible:
                        assert status == PROP_INCONSISTENCY, f"expected inconsistency b={b_dom} x={xl}..{xu} c={c}"
                        continue
                    assert status in (PROP_CONSISTENCY, PROP_ENTAILMENT)
                    bs = [t[0] for t in feasible]
                    xs = [t[1] for t in feasible]
                    assert domains[0, DOMAIN_MIN] == min(bs) and domains[0, DOMAIN_MAX] == max(bs), (
                        f"b for {xl}..{xu} c={c}"
                    )
                    assert domains[1, DOMAIN_MIN] == min(xs) and domains[1, DOMAIN_MAX] == max(xs), (
                        f"x for {xl}..{xu} c={c}"
                    )

    @pytest.mark.parametrize(
        "domains,parameters,consistency_result,expected_domains",
        [
            # b=1 (x != c): drop c from the bound; x no longer contains c, so x != c becomes entailed
            ([(1, 1), (2, 9)], [2], PROP_ENTAILMENT, [[1, 1], [3, 9]]),
            # b=1, c interior: bounds cannot remove it
            ([(1, 1), (0, 9)], [4], PROP_CONSISTENCY, [[1, 1], [0, 9]]),
            # b=1, x fixed to c at an int32 limit -> inconsistent
            ([(1, 1), (INT32_MAX, INT32_MAX)], [INT32_MAX], PROP_INCONSISTENCY, None),
            ([(1, 1), (INT32_MIN, INT32_MIN)], [INT32_MIN], PROP_INCONSISTENCY, None),
            # b=0 (x == c): fix x to c
            ([(0, 0), (0, 9)], [4], PROP_ENTAILMENT, [[0, 0], [4, 4]]),
            # b=0 but c not in x -> inconsistent
            ([(0, 0), (5, 9)], [4], PROP_INCONSISTENCY, None),
            # b free, x does not contain c -> b = 1
            ([(0, 1), (5, 9)], [4], PROP_ENTAILMENT, [[1, 1], [5, 9]]),
            # b free, x fixed to c -> b = 0
            ([(0, 1), (4, 4)], [4], PROP_ENTAILMENT, [[0, 0], [4, 4]]),
            # b free, x straddles c -> undecided
            ([(0, 1), (0, 9)], [4], PROP_CONSISTENCY, [[0, 1], [0, 9]]),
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
            compute_domains_neq_c_reif, domains, parameters, consistency_result, expected_domains
        )

    @pytest.mark.parametrize("c", [-1, 0, 2, 3, 4])
    def test_explanations_against_brute_force(self, c: int) -> None:
        # c below, inside and above the root box of x
        self.assert_explanations_against_brute_force(
            compute_domains_neq_c_reif, [(0, 1), (0, 3)], [c], lambda point: point[0] == (point[1] != c)
        )

    @pytest.mark.parametrize(
        "domains,parameters,literal,expected_rows",
        [
            # b is 0: x is c
            ([(0, 0), (0, 5)], [3], (1, DOMAIN_MAX, 3), [(0, DOMAIN_MAX, 0)]),
            # b is 1: the minimum of x was c
            ([(1, 1), (3, 5)], [3], (1, DOMAIN_MIN, 4), [(0, DOMAIN_MIN, 1), (1, DOMAIN_MIN, 3)]),
            # b is 1: the maximum of x was c
            ([(1, 1), (1, 3)], [3], (1, DOMAIN_MAX, 2), [(0, DOMAIN_MIN, 1), (1, DOMAIN_MAX, 3)]),
            # x is above c: b is 1
            ([(0, 1), (4, 6)], [3], (0, DOMAIN_MIN, 1), [(1, DOMAIN_MIN, 4)]),
            # x is c: b is 0
            ([(0, 1), (3, 3)], [3], (0, DOMAIN_MAX, 0), [(1, DOMAIN_MIN, 3), (1, DOMAIN_MAX, 3)]),
            # b is 0 and x has no c: failure
            ([(0, 0), (0, 2)], [3], (-1, DOMAIN_MIN, 0), [(0, DOMAIN_MAX, 0), (1, DOMAIN_MAX, 2)]),
            # b is 1 and x is c: failure
            ([(1, 1), (3, 3)], [3], (-1, DOMAIN_MIN, 0), [(0, DOMAIN_MIN, 1), (1, DOMAIN_MIN, 3), (1, DOMAIN_MAX, 3)]),
        ],
    )
    def test_explain(
        self,
        domains: list[tuple[int, int]],
        parameters: list[int],
        literal: tuple[int, int, int],
        expected_rows: list[tuple[int, int, int]],
    ) -> None:
        self.assert_explain(compute_domains_neq_c_reif, domains, parameters, literal, expected_rows)
