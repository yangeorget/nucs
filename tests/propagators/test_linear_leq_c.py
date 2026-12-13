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
from nucs.propagators.linear_leq_c_propagator import compute_domains_linear_leq_c
from tests.propagators.propagator_test import PropagatorTest


class TestLinearLeqC(PropagatorTest):
    @pytest.mark.parametrize(
        "domains,parameters,consistency_result,expected_domains",
        [
            # mixed-sign coefficients: x - y <= -1
            ([(1, 10), (1, 10)], [1, -1, -1], PROP_CONSISTENCY, [[1, 9], [2, 10]]),
            # positive coefficients pruning
            ([(1, 10), (1, 10)], [1, 1, 8], PROP_CONSISTENCY, [[1, 7], [1, 7]]),
            # already entailed: max sum <= c
            ([(2, 3), (1, 2)], [1, 1, 5], PROP_ENTAILMENT, [[2, 3], [1, 2]]),
            # negative coefficient pruning: -x + y <= -3
            ([(0, 10), (0, 10)], [-1, 1, -3], PROP_CONSISTENCY, [[3, 10], [0, 7]]),
            # zero coefficient: x_1 ignored
            ([(0, 5), (0, 5), (0, 5)], [1, 0, 1, 3], PROP_CONSISTENCY, [[0, 3], [0, 5], [0, 3]]),
            # inconsistency: min reachable sum > c
            ([(5, 9), (5, 9)], [1, 1, 5], PROP_INCONSISTENCY, None),
            # inconsistency with negative coefficient: -x <= -5 with x in [0, 2]
            ([(0, 2)], [-1, -5], PROP_INCONSISTENCY, None),
            # no-op: not entailed, no tightening possible
            ([(0, 3), (0, 3)], [1, 1, 4], PROP_CONSISTENCY, [[0, 3], [0, 3]]),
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
            compute_domains_linear_leq_c, domains, parameters, consistency_result, expected_domains
        )

    @pytest.mark.parametrize("parameters", [[2, -1, 3, -2], [2, -1, 3, 2], [2, -1, 3, 5], [1, 0, -2, 1]])
    def test_explanations_against_brute_force(self, parameters: list[int]) -> None:
        self.assert_explanations_against_brute_force(
            compute_domains_linear_leq_c,
            [(0, 3), (0, 3), (-1, 2)],
            parameters,
            lambda point: sum(a * x for a, x in zip(parameters, point)) <= parameters[-1],
        )

    @pytest.mark.parametrize(
        "domains,parameters,literal,expected_rows",
        [
            # the maximum of x: the smallest values of the other terms, -y at y <= 4 and 3z at z >= 1
            ([(0, 9), (0, 4), (1, 5)], [2, -1, 3, 10], (0, DOMAIN_MAX, 5), [(1, DOMAIN_MAX, 4), (2, DOMAIN_MIN, 1)]),
            # a negative factor: the minimum of y
            ([(3, 9), (0, 9), (2, 5)], [2, -1, 3, 10], (1, DOMAIN_MIN, 2), [(0, DOMAIN_MIN, 3), (2, DOMAIN_MIN, 2)]),
            # a failure: all the terms
            (
                [(5, 9), (0, 1), (1, 5)],
                [2, -1, 3, 10],
                (-1, DOMAIN_MIN, 0),
                [(0, DOMAIN_MIN, 5), (1, DOMAIN_MAX, 1), (2, DOMAIN_MIN, 1)],
            ),
            # a term with a zero factor has no literal
            ([(0, 9), (0, 9), (1, 5)], [1, 0, 1, 3], (0, DOMAIN_MAX, 2), [(2, DOMAIN_MIN, 1)]),
            # a literal on a term with no factor: no side bounds it, so the naive explanation
            (
                [(0, 9), (0, 9), (1, 5)],
                [1, 0, 1, 3],
                (1, DOMAIN_MIN, 1),
                [
                    (0, DOMAIN_MIN, 0),
                    (0, DOMAIN_MAX, 9),
                    (1, DOMAIN_MIN, 0),
                    (1, DOMAIN_MAX, 9),
                    (2, DOMAIN_MIN, 1),
                    (2, DOMAIN_MAX, 5),
                ],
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
        self.assert_explain(compute_domains_linear_leq_c, domains, parameters, literal, expected_rows)
