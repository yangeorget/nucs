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
from nucs.propagators.linear_geq_c_propagator import compute_domains_linear_geq_c
from tests.propagators.propagator_test import PropagatorTest


class TestLinearGeqC(PropagatorTest):
    @pytest.mark.parametrize(
        "domains,parameters,consistency_result,expected_domains",
        [
            # mixed-sign coefficients: x - y >= 1
            ([(1, 10), (1, 10)], [1, -1, 1], PROP_CONSISTENCY, [[2, 10], [1, 9]]),
            # positive coefficients pruning
            ([(5, 10), (5, 10), (5, 10)], [1, 1, 1, 27], PROP_CONSISTENCY, [[7, 10], [7, 10], [7, 10]]),
            # already entailed: min sum >= c
            ([(5, 10), (1, 2)], [1, 1, 6], PROP_ENTAILMENT, [[5, 10], [1, 2]]),
            # negative coefficient pruning: -x + y >= 5
            ([(0, 10), (0, 10)], [-1, 1, 5], PROP_CONSISTENCY, [[0, 5], [5, 10]]),
            # zero coefficient: x_1 ignored
            ([(0, 5), (0, 5), (0, 5)], [1, 0, 1, 8], PROP_CONSISTENCY, [[3, 5], [0, 5], [3, 5]]),
            # inconsistency: max reachable sum < c
            ([(0, 2), (0, 2)], [1, 1, 10], PROP_INCONSISTENCY, None),
            # inconsistency with negative coefficient: -x >= 1 with x in [2, 5]
            ([(2, 5)], [-1, 1], PROP_INCONSISTENCY, None),
            # no-op: not entailed, no tightening possible
            ([(0, 5), (0, 5)], [1, 1, 5], PROP_CONSISTENCY, [[0, 5], [0, 5]]),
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
            compute_domains_linear_geq_c, domains, parameters, consistency_result, expected_domains
        )

    @pytest.mark.parametrize("parameters", [[2, -1, 3, -2], [2, -1, 3, 2], [2, -1, 3, 5], [1, 0, -2, 1]])
    def test_explanations_against_brute_force(self, parameters: list[int]) -> None:
        self.assert_explanations_against_brute_force(
            compute_domains_linear_geq_c,
            [(0, 3), (0, 3), (-1, 2)],
            parameters,
            lambda point: sum(a * x for a, x in zip(parameters, point)) >= parameters[-1],
        )

    @pytest.mark.parametrize(
        "domains,parameters,literal,expected_rows",
        [
            # the minimum of x: the largest values of the other terms, -y at y >= 2 and 3z at z <= 3
            ([(0, 9), (2, 9), (0, 3)], [2, -1, 3, 10], (0, DOMAIN_MIN, 2), [(1, DOMAIN_MIN, 2), (2, DOMAIN_MAX, 3)]),
            # a failure: all the terms
            (
                [(0, 1), (5, 9), (0, 1)],
                [2, -1, 3, 10],
                (-1, DOMAIN_MIN, 0),
                [(0, DOMAIN_MAX, 1), (1, DOMAIN_MIN, 5), (2, DOMAIN_MAX, 1)],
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
        self.assert_explain(compute_domains_linear_geq_c, domains, parameters, literal, expected_rows)
