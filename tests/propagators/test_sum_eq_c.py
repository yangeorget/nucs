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
from nucs.propagators.sum_eq_c_propagator import compute_domains_sum_eq_c
from tests.propagators.propagator_test import PropagatorTest


class TestSumEqC(PropagatorTest):
    @pytest.mark.parametrize(
        "domains,parameters,consistency_result,expected_domains",
        [
            # normal pruning: each var squeezed by the residual
            ([(1, 5), (1, 5), (1, 5)], [4], PROP_CONSISTENCY, [[1, 2], [1, 2], [1, 2]]),
            # all bound, sum equals c
            ([(1, 1), (2, 2), (3, 3)], [6], PROP_ENTAILMENT, [[1, 1], [2, 2], [3, 3]]),
            # all bound, sum does not equal c
            ([(1, 1), (2, 2), (3, 3)], [7], PROP_INCONSISTENCY, None),
            # one var unbound: pinned to c - rest
            ([(2, 2), (3, 3), (0, 10)], [9], PROP_ENTAILMENT, [[2, 2], [3, 3], [4, 4]]),
            # infeasible: max sum below c
            ([(1, 2), (1, 2), (1, 2)], [10], PROP_INCONSISTENCY, None),
            # infeasible: min sum above c
            ([(5, 9), (5, 9), (5, 9)], [3], PROP_INCONSISTENCY, None),
            # already tight, no pruning possible
            ([(1, 5), (1, 5), (1, 5)], [9], PROP_CONSISTENCY, [[1, 5], [1, 5], [1, 5]]),
        ],
    )
    def test_compute_domains(
        self,
        domains: list[int | tuple[int, int]],
        parameters: list[int],
        consistency_result: int,
        expected_domains: list[list[int]] | None,
    ) -> None:
        self.assert_compute_domains(compute_domains_sum_eq_c, domains, parameters, consistency_result, expected_domains)

    @pytest.mark.parametrize("c", [0, 3, 5, 8])
    def test_explanations_against_brute_force(self, c: int) -> None:
        self.assert_explanations_against_brute_force(
            compute_domains_sum_eq_c, [(0, 3), (0, 3), (-1, 2)], [c], lambda point: sum(point) == c
        )

    @pytest.mark.parametrize(
        "domains,parameters,literal,expected_rows",
        [
            # the side <= gives the maximum of x
            ([(0, 9), (1, 2), (2, 3)], [6], (0, DOMAIN_MAX, 3), [(1, DOMAIN_MIN, 1), (2, DOMAIN_MIN, 2)]),
            # the side >= gives the minimum of x
            ([(0, 9), (1, 2), (2, 3)], [6], (0, DOMAIN_MIN, 1), [(1, DOMAIN_MAX, 2), (2, DOMAIN_MAX, 3)]),
            # a failure of the side <=
            (
                [(3, 9), (2, 9), (2, 9)],
                [6],
                (-1, DOMAIN_MIN, 0),
                [(0, DOMAIN_MIN, 3), (1, DOMAIN_MIN, 2), (2, DOMAIN_MIN, 2)],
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
        self.assert_explain(compute_domains_sum_eq_c, domains, parameters, literal, expected_rows)
