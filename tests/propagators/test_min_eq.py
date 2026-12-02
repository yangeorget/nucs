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

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN, PROP_CONSISTENCY, PROP_INCONSISTENCY
from nucs.propagators.min_eq_propagator import compute_domains_min_eq
from tests.propagators.propagator_test import PropagatorTest


class TestMinEq(PropagatorTest):
    @pytest.mark.parametrize(
        "domains,parameters,consistency_result,expected_domains",
        [
            ([(1, 4), (2, 5), (2, 6)], [], PROP_CONSISTENCY, [[2, 4], [2, 5], [2, 4]]),
            ([(1, 3), (3, 3), (4, 5)], [], PROP_INCONSISTENCY, None),
            ([(2, 4), (2, 5), (6, 8)], [], PROP_INCONSISTENCY, None),
            ([(0, 1), (0, 1), (1, 1)], [], PROP_CONSISTENCY, [[1, 1], [1, 1], [1, 1]]),
            ([(2, 3), (2, 3), (0, 1)], [], PROP_INCONSISTENCY, None),
            # another x_i can reach y_max, so x_0 is not the unique minimizer and must not be forced down
            ([(0, 10), (5, 5), (0, 10)], [], PROP_CONSISTENCY, [[0, 10], [5, 5], [0, 5]]),
            # x_0 cannot reach y_max, so x_1 is the unique minimizer and is forced to at most y_max
            ([(7, 10), (0, 4), (0, 3)], [], PROP_CONSISTENCY, [[7, 10], [0, 3], [0, 3]]),
        ],
    )
    def test_compute_domains(
        self,
        domains: list[int | tuple[int, int]],
        parameters: list[int],
        consistency_result: int,
        expected_domains: list[list[int]] | None,
    ) -> None:
        self.assert_compute_domains(compute_domains_min_eq, domains, parameters, consistency_result, expected_domains)

    @pytest.mark.parametrize(
        "root", [[(0, 2), (0, 3), (1, 3)], [(1, 3), (0, 1), (0, 2), (0, 3)], [(0, 3), (2, 3), (0, 2)]]
    )
    def test_explanations_against_brute_force(self, root: list[tuple[int, int]]) -> None:
        self.assert_explanations_against_brute_force(
            compute_domains_min_eq, root, [], lambda point: min(point[:-1]) == point[-1]
        )

    @pytest.mark.parametrize(
        "domains,parameters,literal,expected_rows",
        [
            # y <= 3: x0 <= 3
            ([(1, 3), (0, 9), (0, 9)], [], (2, DOMAIN_MAX, 3), [(0, DOMAIN_MAX, 3)]),
            # y >= 2: each x_i >= 2
            ([(2, 9), (3, 9), (0, 9)], [], (2, DOMAIN_MIN, 2), [(0, DOMAIN_MIN, 2), (1, DOMAIN_MIN, 2)]),
            # x0 >= 3: y >= 3
            ([(0, 9), (3, 9)], [], (0, DOMAIN_MIN, 3), [(1, DOMAIN_MIN, 3)]),
            # x0 <= 4: y <= 4, and x1 >= 5 cannot reach it
            ([(0, 9), (6, 9), (0, 4)], [], (0, DOMAIN_MAX, 4), [(2, DOMAIN_MAX, 4), (1, DOMAIN_MIN, 5)]),
            # a failure: all the x_i are above y
            (
                [(4, 9), (5, 9), (0, 3)],
                [],
                (-1, DOMAIN_MIN, 0),
                [(0, DOMAIN_MIN, 4), (1, DOMAIN_MIN, 4), (2, DOMAIN_MAX, 3)],
            ),
            # a failure: x0 is below y
            ([(0, 1), (5, 9), (3, 9)], [], (-1, DOMAIN_MIN, 0), [(0, DOMAIN_MAX, 2), (2, DOMAIN_MIN, 3)]),
        ],
    )
    def test_explain(
        self,
        domains: list[tuple[int, int]],
        parameters: list[int],
        literal: tuple[int, int, int],
        expected_rows: list[tuple[int, int, int]],
    ) -> None:
        self.assert_explain(compute_domains_min_eq, domains, parameters, literal, expected_rows)
