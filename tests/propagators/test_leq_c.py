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
from nucs.propagators.leq_c_propagator import compute_domains_leq_c
from tests.propagators.propagator_test import PropagatorTest


class TestLeqC(PropagatorTest):
    @pytest.mark.parametrize(
        "domains,parameters,consistency_result,expected_domains",
        [
            ([(1, 10), (1, 10)], [0], PROP_CONSISTENCY, [[1, 10], [1, 10]]),
            ([(1, 10), (1, 10)], [-1], PROP_CONSISTENCY, [[1, 9], [2, 10]]),
            ([(2, 3), (4, 5)], [-1], PROP_ENTAILMENT, [[2, 3], [4, 5]]),
            ([(4, 5), (2, 3)], [0], PROP_INCONSISTENCY, None),
        ],
    )
    def test_compute_domains(
        self,
        domains: list[int | tuple[int, int]],
        parameters: list[int],
        consistency_result: int,
        expected_domains: list[list[int]] | None,
    ) -> None:
        self.assert_compute_domains(compute_domains_leq_c, domains, parameters, consistency_result, expected_domains)

    @pytest.mark.parametrize(
        "domains,parameters,literal,expected_rows",
        [
            # x <= y + 1
            ([(0, 9), (0, 4)], [1], (0, DOMAIN_MAX, 5), [(1, DOMAIN_MAX, 4)]),
            # y >= x - 1, a weaker literal than the bound of the call
            ([(6, 9), (0, 9)], [1], (1, DOMAIN_MIN, 3), [(0, DOMAIN_MIN, 4)]),
            # x is above y + 1: failure
            ([(8, 9), (0, 4)], [1], (-1, DOMAIN_MIN, 0), [(0, DOMAIN_MIN, 8), (1, DOMAIN_MAX, 6)]),
        ],
    )
    def test_explain(
        self,
        domains: list[tuple[int, int]],
        parameters: list[int],
        literal: tuple[int, int, int],
        expected_rows: list[tuple[int, int, int]],
    ) -> None:
        self.assert_explain(compute_domains_leq_c, domains, parameters, literal, expected_rows)
