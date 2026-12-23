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
from nucs.propagators.add_c_eq_propagator import compute_domains_add_c_eq
from tests.propagators.propagator_test import PropagatorTest


class TestAddCEq(PropagatorTest):
    @pytest.mark.parametrize(
        "domains,parameters,consistency_result,expected_domains",
        [
            # x tightens from y
            ([(0, 5), (-10, 10)], [3], PROP_CONSISTENCY, [[0, 5], [3, 8]]),
            # y tightens from x; both sides shrink
            ([(-10, 10), (10, 20)], [5], PROP_CONSISTENCY, [[5, 10], [10, 15]]),
            # negative c
            ([(0, 10), (-100, 100)], [-2], PROP_CONSISTENCY, [[0, 10], [-2, 8]]),
            # already consistent: no change
            ([(2, 3), (5, 6)], [3], PROP_CONSISTENCY, [[2, 3], [5, 6]]),
            # inconsistency: y + c and x cannot meet
            ([(0, 5), (10, 20)], [3], PROP_INCONSISTENCY, None),
        ],
    )
    def test_compute_domains(
        self,
        domains: list[int | tuple[int, int]],
        parameters: list[int],
        consistency_result: int,
        expected_domains: list[list[int]] | None,
    ) -> None:
        self.assert_compute_domains(compute_domains_add_c_eq, domains, parameters, consistency_result, expected_domains)

    @pytest.mark.parametrize(
        "domains,parameters,literal,expected_rows",
        [
            # x <= y - 3
            ([(0, 9), (0, 8)], [3], (0, DOMAIN_MAX, 5), [(1, DOMAIN_MAX, 8)]),
            # x >= y - 3, a weaker literal than the bound of the call
            ([(0, 9), (5, 9)], [3], (0, DOMAIN_MIN, 1), [(1, DOMAIN_MIN, 4)]),
            # y <= x + 3
            ([(0, 5), (0, 9)], [3], (1, DOMAIN_MAX, 8), [(0, DOMAIN_MAX, 5)]),
            # y >= x + 3
            ([(2, 5), (0, 9)], [3], (1, DOMAIN_MIN, 5), [(0, DOMAIN_MIN, 2)]),
            # x + 3 is below y: failure
            ([(0, 5), (10, 20)], [3], (-1, DOMAIN_MIN, 0), [(0, DOMAIN_MAX, 5), (1, DOMAIN_MIN, 9)]),
            # x + 3 is above y: failure
            ([(9, 12), (0, 7)], [3], (-1, DOMAIN_MIN, 0), [(0, DOMAIN_MIN, 9), (1, DOMAIN_MAX, 11)]),
        ],
    )
    def test_explain(
        self,
        domains: list[tuple[int, int]],
        parameters: list[int],
        literal: tuple[int, int, int],
        expected_rows: list[tuple[int, int, int]],
    ) -> None:
        self.assert_explain(compute_domains_add_c_eq, domains, parameters, literal, expected_rows)
