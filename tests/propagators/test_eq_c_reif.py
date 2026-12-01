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

import pytest

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN, PROP_CONSISTENCY, PROP_ENTAILMENT, PROP_INCONSISTENCY
from nucs.propagators.eq_c_reif_propagator import compute_domains_eq_c_reif
from tests.propagators.propagator_test import PropagatorTest


class TestEqCReif(PropagatorTest):
    @pytest.mark.parametrize(
        "domains,parameters,consistency_result,expected_domains",
        [
            ([(0, 1), (3, 5)], [4], PROP_CONSISTENCY, [[0, 1], [3, 5]]),
            ([(1, 1), (3, 5)], [4], PROP_ENTAILMENT, [[1, 1], [4, 4]]),
            ([(0, 1), (3, 5)], [6], PROP_ENTAILMENT, [[0, 0], [3, 5]]),
            ([(1, 1), (3, 5)], [6], PROP_INCONSISTENCY, None),
            # b=0, x[DOMAIN_MIN]==c -> x[DOMAIN_MIN] tightened, then x>c so b=0 entailed
            ([(0, 0), (4, 7)], [4], PROP_ENTAILMENT, [[0, 0], [5, 7]]),
            # b=0, x[DOMAIN_MAX]==c -> x[DOMAIN_MAX] tightened, then x<c so b=0 entailed
            ([(0, 0), (2, 4)], [4], PROP_ENTAILMENT, [[0, 0], [2, 3]]),
            # b=0, x fixed at c -> inconsistency after x[DOMAIN_MIN] += 1
            ([(0, 0), (4, 4)], [4], PROP_INCONSISTENCY, None),
            # b unknown, x fixed exactly at c -> b=1 entailed
            ([(0, 1), (4, 4)], [4], PROP_ENTAILMENT, [[1, 1], [4, 4]]),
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
            compute_domains_eq_c_reif, domains, parameters, consistency_result, expected_domains
        )

    @pytest.mark.parametrize("c", [-1, 0, 2, 3, 4])
    def test_explanations_against_brute_force(self, c: int) -> None:
        # c below, inside and above the root box of x
        self.assert_explanations_against_brute_force(
            compute_domains_eq_c_reif, [(0, 1), (0, 3)], [c], lambda point: point[0] == (point[1] == c)
        )

    @pytest.mark.parametrize(
        "domains,parameters,literal,expected_rows",
        [
            # b is 1: x is c
            ([(1, 1), (0, 5)], [3], (1, DOMAIN_MIN, 3), [(0, DOMAIN_MIN, 1)]),
            # b is 0: the minimum of x was c
            ([(0, 0), (3, 5)], [3], (1, DOMAIN_MIN, 4), [(0, DOMAIN_MAX, 0), (1, DOMAIN_MIN, 3)]),
            # b is 0: the maximum of x was c
            ([(0, 0), (1, 3)], [3], (1, DOMAIN_MAX, 2), [(0, DOMAIN_MAX, 0), (1, DOMAIN_MAX, 3)]),
            # x is above c: b is 0
            ([(0, 1), (4, 6)], [3], (0, DOMAIN_MAX, 0), [(1, DOMAIN_MIN, 4)]),
            # x is below c: b is 0
            ([(0, 1), (0, 2)], [3], (0, DOMAIN_MAX, 0), [(1, DOMAIN_MAX, 2)]),
            # x is c: b is 1
            ([(0, 1), (3, 3)], [3], (0, DOMAIN_MIN, 1), [(1, DOMAIN_MIN, 3), (1, DOMAIN_MAX, 3)]),
            # b is 1 and x has no c: failure
            ([(1, 1), (4, 6)], [3], (-1, DOMAIN_MIN, 0), [(0, DOMAIN_MIN, 1), (1, DOMAIN_MIN, 4)]),
            # b is 0 and x is c: failure
            ([(0, 0), (3, 3)], [3], (-1, DOMAIN_MIN, 0), [(0, DOMAIN_MAX, 0), (1, DOMAIN_MIN, 3), (1, DOMAIN_MAX, 3)]),
        ],
    )
    def test_explain(
        self,
        domains: list[tuple[int, int]],
        parameters: list[int],
        literal: tuple[int, int, int],
        expected_rows: list[tuple[int, int, int]],
    ) -> None:
        self.assert_explain(compute_domains_eq_c_reif, domains, parameters, literal, expected_rows)
