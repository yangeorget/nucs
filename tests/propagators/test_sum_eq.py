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

import random

import pytest

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN, PROP_CONSISTENCY, PROP_ENTAILMENT, PROP_INCONSISTENCY
from nucs.propagators.sum_eq_propagator import compute_domains_sum_eq
from tests.propagators.propagator_test import PropagatorTest, random_bounds


class TestSumEq(PropagatorTest):
    @pytest.mark.parametrize(
        "domains,consistency_result,expected_domains",
        [
            # normal pruning: last var is the result
            ([(1, 10), (1, 10), (1, 10)], PROP_CONSISTENCY, [[1, 9], [1, 9], [2, 10]]),
            # all bound, sum matches result
            ([(2, 2), (3, 3), (5, 5)], PROP_ENTAILMENT, [[2, 2], [3, 3], [5, 5]]),
            # all bound, sum does not match
            ([(2, 2), (3, 3), (6, 6)], PROP_INCONSISTENCY, None),
            # only the result var unbound: pinned to exact sum
            ([(2, 2), (3, 3), (0, 10)], PROP_ENTAILMENT, [[2, 2], [3, 3], [5, 5]]),
            # only one sum var unbound: pinned to residual
            ([(2, 2), (0, 10), (5, 5)], PROP_ENTAILMENT, [[2, 2], [3, 3], [5, 5]]),
            # infeasible: max sum below result
            ([(1, 2), (1, 2), (10, 10)], PROP_INCONSISTENCY, None),
            # infeasible: min sum above result
            ([(5, 6), (5, 6), (1, 1)], PROP_INCONSISTENCY, None),
        ],
    )
    def test_compute_domains(
        self,
        domains: list[int | tuple[int, int]],
        consistency_result: int,
        expected_domains: list[list[int]] | None,
    ) -> None:
        self.assert_compute_domains(compute_domains_sum_eq, domains, [], consistency_result, expected_domains)

    def test_soundness_against_brute_force(self) -> None:
        rng = random.Random(20260918)
        for _ in range(1000):
            n = rng.randint(2, 4)
            bounds = random_bounds(rng, n - 1, -2, 3) + random_bounds(rng, 1, -3, 6)
            self.assert_sound_against_brute_force(compute_domains_sum_eq, bounds, [], lambda p: sum(p[:-1]) == p[-1])

    @pytest.mark.parametrize("z_bounds", [(0, 4), (1, 3), (2, 6)])
    def test_explanations_against_brute_force(self, z_bounds: tuple[int, int]) -> None:
        self.assert_explanations_against_brute_force(
            compute_domains_sum_eq, [(0, 2), (-1, 2), z_bounds], [], lambda point: point[0] + point[1] == point[2]
        )

    @pytest.mark.parametrize(
        "domains,parameters,literal,expected_rows",
        [
            # the minimum of the sum z
            ([(1, 3), (2, 4), (0, 9)], [], (2, DOMAIN_MIN, 3), [(0, DOMAIN_MIN, 1), (1, DOMAIN_MIN, 2)]),
            # the maximum of the sum z
            ([(1, 3), (2, 4), (0, 9)], [], (2, DOMAIN_MAX, 7), [(0, DOMAIN_MAX, 3), (1, DOMAIN_MAX, 4)]),
            # the maximum of a term x
            ([(0, 9), (2, 4), (0, 5)], [], (0, DOMAIN_MAX, 3), [(1, DOMAIN_MIN, 2), (2, DOMAIN_MAX, 5)]),
        ],
    )
    def test_explain(
        self,
        domains: list[tuple[int, int]],
        parameters: list[int],
        literal: tuple[int, int, int],
        expected_rows: list[tuple[int, int, int]],
    ) -> None:
        self.assert_explain(compute_domains_sum_eq, domains, parameters, literal, expected_rows)
