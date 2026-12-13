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
from nucs.propagators.max_eq_propagator import compute_domains_max_eq
from tests.propagators.propagator_test import PropagatorTest


class TestMaxEq(PropagatorTest):
    @pytest.mark.parametrize(
        "domains,parameters,consistency_result,expected_domains",
        [
            ([(1, 4), (2, 5), (0, 2)], [], PROP_CONSISTENCY, [[1, 2], [2, 2], [2, 2]]),
            ([(1, 4), (3, 5), (0, 2)], [], PROP_INCONSISTENCY, None),
            ([(2, 4), (2, 5), (0, 1)], [], PROP_INCONSISTENCY, None),
            ([(0, 1), (0, 1), (0, 0)], [], PROP_CONSISTENCY, [[0, 0], [0, 0], [0, 0]]),
            ([(0, 1), (0, 1), (2, 3)], [], PROP_INCONSISTENCY, None),
            # another x_i can reach y_min, so x_0 is not the unique maximizer and must not be forced up
            ([(0, 10), (5, 5), (0, 10)], [], PROP_CONSISTENCY, [[0, 10], [5, 5], [5, 10]]),
            # x_0 cannot reach y_min, so x_1 is the unique maximizer and is forced to at least y_min
            ([(0, 3), (6, 10), (7, 20)], [], PROP_CONSISTENCY, [[0, 3], [7, 10], [7, 10]]),
        ],
    )
    def test_compute_domains(
        self,
        domains: list[int | tuple[int, int]],
        parameters: list[int],
        consistency_result: int,
        expected_domains: list[list[int]] | None,
    ) -> None:
        self.assert_compute_domains(compute_domains_max_eq, domains, parameters, consistency_result, expected_domains)

    @pytest.mark.parametrize(
        "root", [[(0, 2), (0, 3), (1, 3)], [(1, 3), (0, 1), (0, 2), (0, 3)], [(0, 3), (2, 3), (0, 2)]]
    )
    def test_explanations_against_brute_force(self, root: list[tuple[int, int]]) -> None:
        self.assert_explanations_against_brute_force(
            compute_domains_max_eq, root, [], lambda point: max(point[:-1]) == point[-1]
        )

    @pytest.mark.parametrize(
        "domains,parameters,literal,expected_rows",
        [
            # y >= 3: x0 >= 3
            ([(3, 5), (0, 9), (0, 9)], [], (2, DOMAIN_MIN, 3), [(0, DOMAIN_MIN, 3)]),
            # y <= 5: each x_i <= 5
            ([(0, 5), (1, 4), (0, 9)], [], (2, DOMAIN_MAX, 5), [(0, DOMAIN_MAX, 5), (1, DOMAIN_MAX, 5)]),
            # x0 <= 6: y <= 6
            ([(0, 9), (0, 3), (0, 6)], [], (0, DOMAIN_MAX, 6), [(2, DOMAIN_MAX, 6)]),
            # x0 >= 5: y >= 5, and x1 <= 4 cannot reach it
            ([(0, 9), (0, 2), (5, 9)], [], (0, DOMAIN_MIN, 5), [(2, DOMAIN_MIN, 5), (1, DOMAIN_MAX, 4)]),
            # a failure: x0 is above y
            ([(7, 9), (0, 1), (0, 5)], [], (-1, DOMAIN_MIN, 0), [(0, DOMAIN_MIN, 6), (2, DOMAIN_MAX, 5)]),
            # a failure: all the x_i are below y
            (
                [(0, 2), (0, 3), (5, 9)],
                [],
                (-1, DOMAIN_MIN, 0),
                [(0, DOMAIN_MAX, 4), (1, DOMAIN_MAX, 4), (2, DOMAIN_MIN, 5)],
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
        self.assert_explain(compute_domains_max_eq, domains, parameters, literal, expected_rows)
