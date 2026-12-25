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
from nucs.propagators.element_l_eq_c_propagator import compute_domains_element_l_eq_c
from tests.propagators.propagator_test import PropagatorTest, random_bounds


class TestElementLEqC(PropagatorTest):
    @pytest.mark.parametrize(
        "domains,parameters,consistency_result,expected_domains",
        [
            ([(-1, 1), (1, 2), (0, 2)], [1], PROP_CONSISTENCY, [[-1, 1], [1, 2], [0, 1]]),
            ([(-4, -2), (1, 2), (0, 1)], [1], PROP_ENTAILMENT, [[-4, -2], [1, 1], [1, 1]]),
            ([(-4, -2), (1, 2), (0, 1)], [0], PROP_INCONSISTENCY, None),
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
            compute_domains_element_l_eq_c, domains, parameters, consistency_result, expected_domains
        )

    def test_soundness_against_brute_force(self) -> None:
        # l holds m values, i ranges one past each end of l
        rng = random.Random(20260918)
        for _ in range(1000):
            m = rng.randint(1, 3)
            c = rng.randint(0, 3)

            def is_solution(p: tuple[int, ...], m: int = m, c: int = c) -> bool:
                return 0 <= p[m] < m and p[p[m]] == c

            self.assert_sound_against_brute_force(
                compute_domains_element_l_eq_c,
                random_bounds(rng, m, 0, 3) + random_bounds(rng, 1, -1, m),
                [c],
                is_solution,
            )

    @pytest.mark.parametrize("root", [[(0, 2), (0, 2), (0, 2), (0, 2)], [(0, 1), (0, 2), (0, 1), (0, 2), (-1, 4)]])
    def test_guards_are_sound(self, root: list[tuple[int, int]]) -> None:
        self.assert_guards_are_sound(compute_domains_element_l_eq_c, root, [1])

    @pytest.mark.parametrize("c", [0, 1, 3])
    def test_explanations_against_brute_force(self, c: int) -> None:
        self.assert_explanations_against_brute_force(
            compute_domains_element_l_eq_c,
            [(0, 2), (1, 2), (0, 1), (-1, 3)],
            [c],
            lambda point: 0 <= point[-1] < len(point) - 1 and point[point[-1]] == c,
        )

    @pytest.mark.parametrize(
        "domains,parameters,literal,expected_rows",
        [
            # i >= 1: l0 has no 3
            ([(5, 6), (0, 9), (0, 9), (0, 2)], [3], (3, DOMAIN_MIN, 1), [(0, DOMAIN_MIN, 4)]),
            # l1 >= 3: i is 1
            ([(0, 9), (0, 9), (0, 9), (1, 1)], [3], (1, DOMAIN_MIN, 3), [(3, DOMAIN_MIN, 1), (3, DOMAIN_MAX, 1)]),
            # a failure: no element of the range of i has 3
            (
                [(5, 6), (0, 1), (0, 9), (0, 1)],
                [3],
                (-1, DOMAIN_MIN, 0),
                [(0, DOMAIN_MIN, 4), (1, DOMAIN_MAX, 2), (3, DOMAIN_MAX, 1)],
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
        self.assert_explain(compute_domains_element_l_eq_c, domains, parameters, literal, expected_rows)
