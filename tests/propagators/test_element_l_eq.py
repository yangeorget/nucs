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
from nucs.propagators.element_l_eq_propagator import compute_domains_element_l_eq
from tests.propagators.propagator_test import PropagatorTest, random_bounds


class TestElementLEq(PropagatorTest):
    @pytest.mark.parametrize(
        "domains,parameters,consistency_result,expected_domains",
        [
            ([(-1, 0), (1, 2), (0, 2), (-1, 1)], [], PROP_CONSISTENCY, [[-1, 0], [1, 2], [0, 1], [-1, 1]]),
            ([(-4, -2), (1, 2), (0, 1), (0, 1)], [], PROP_ENTAILMENT, [[-4, -2], [1, 1], [1, 1], [1, 1]]),
            (
                [3, 0, 1, 2, 4, (0, 4), (-2, 0)],
                [0],
                PROP_ENTAILMENT,
                [[3, 3], [0, 0], [1, 1], [2, 2], [4, 4], [1, 1], [0, 0]],
            ),
            ([(-4, -2), (1, 2), (0, 1), (0, 0)], [], PROP_INCONSISTENCY, None),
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
            compute_domains_element_l_eq, domains, parameters, consistency_result, expected_domains
        )

    def test_soundness_against_brute_force(self) -> None:
        # l holds m values, i ranges one past each end of l
        rng = random.Random(20260918)
        for _ in range(1000):
            m = rng.randint(1, 3)

            def is_solution(p: tuple[int, ...], m: int = m) -> bool:
                return 0 <= p[m] < m and p[p[m]] == p[m + 1]

            self.assert_sound_against_brute_force(
                compute_domains_element_l_eq,
                random_bounds(rng, m, 0, 3) + random_bounds(rng, 1, -1, m) + random_bounds(rng, 1, 0, 4),
                [],
                is_solution,
            )

    @pytest.mark.parametrize(
        "root",
        [
            [(0, 1), (0, 1), (0, 1), (0, 2), (0, 1)],
            # i also takes values outside the list. The second list variable can be larger than the first one on each side
            # of v: then it supports the two bounds of v, and the first one must only meet v
            [(0, 2), (0, 3), (-1, 2), (0, 3)],
        ],
    )
    def test_guards_are_sound(self, root: list[tuple[int, int]]) -> None:
        self.assert_guards_are_sound(compute_domains_element_l_eq, root, [])

    @pytest.mark.parametrize("root", [[(0, 2), (0, 2), (-1, 2), (0, 3)], [(0, 1), (1, 3), (0, 1), (0, 3), (0, 2)]])
    def test_explanations_against_brute_force(self, root: list[tuple[int, int]]) -> None:
        # i also takes values outside the list, which the propagator cuts first
        self.assert_explanations_against_brute_force(
            compute_domains_element_l_eq,
            root,
            [],
            lambda point: 0 <= point[-2] < len(point) - 2 and point[point[-2]] == point[-1],
        )

    @pytest.mark.parametrize(
        "domains,parameters,literal,expected_rows",
        [
            # i >= 1: l0 has no common value with v
            (
                [(5, 6), (0, 3), (0, 3), (0, 2), (0, 3)],
                [],
                (3, DOMAIN_MIN, 1),
                [(0, DOMAIN_MIN, 4), (4, DOMAIN_MAX, 3)],
            ),
            # i <= 1: l2 has no common value with v
            (
                [(0, 9), (0, 9), (0, 1), (0, 2), (3, 9)],
                [],
                (3, DOMAIN_MAX, 1),
                [(2, DOMAIN_MAX, 2), (4, DOMAIN_MIN, 3)],
            ),
            # v >= 2: the elements of the range of i are at least 2
            (
                [(0, 9), (2, 5), (3, 7), (1, 2), (0, 9)],
                [],
                (4, DOMAIN_MIN, 2),
                [(1, DOMAIN_MIN, 2), (2, DOMAIN_MIN, 2), (3, DOMAIN_MIN, 1)],
            ),
            # l1 >= 2: i is 1, and v >= 2
            (
                [(0, 9), (0, 9), (0, 9), (1, 1), (2, 4)],
                [],
                (1, DOMAIN_MIN, 2),
                [(3, DOMAIN_MIN, 1), (3, DOMAIN_MAX, 1), (4, DOMAIN_MIN, 2)],
            ),
            # a failure: no element of the range of i meets v
            (
                [(5, 6), (7, 8), (0, 9), (0, 1), (0, 3)],
                [],
                (-1, DOMAIN_MIN, 0),
                [(0, DOMAIN_MIN, 4), (1, DOMAIN_MIN, 4), (4, DOMAIN_MAX, 3), (3, DOMAIN_MAX, 1)],
            ),
            # l0 >= 2: i is 0, and the constraint implies i >= 0
            (
                [(0, 9), (0, 9), (0, 9), (0, 0), (2, 4)],
                [],
                (0, DOMAIN_MIN, 2),
                [(3, DOMAIN_MAX, 0), (4, DOMAIN_MIN, 2)],
            ),
            # a failure: i is below the list, with the weakest literal
            ([(0, 9), (0, 9), (0, 9), (-5, -3), (0, 9)], [], (-1, DOMAIN_MIN, 0), [(3, DOMAIN_MAX, -1)]),
            # a failure: i is above the list, with the weakest literal
            ([(0, 9), (0, 9), (0, 9), (4, 5), (0, 9)], [], (-1, DOMAIN_MIN, 0), [(3, DOMAIN_MIN, 3)]),
            # a failure: i is above the list
            ([(0, 9), (0, 9), (0, 9), (3, 5), (0, 9)], [], (-1, DOMAIN_MIN, 0), [(3, DOMAIN_MIN, 3)]),
            # the call fixes i to 1, then writes l1: the bounds that it read do not fix i, so the naive explanation
            (
                [(5, 6), (0, 9), (0, 9), (0, 1), (2, 4)],
                [],
                (1, DOMAIN_MIN, 2),
                [
                    (0, DOMAIN_MIN, 5),
                    (0, DOMAIN_MAX, 6),
                    (1, DOMAIN_MIN, 0),
                    (1, DOMAIN_MAX, 9),
                    (2, DOMAIN_MIN, 0),
                    (2, DOMAIN_MAX, 9),
                    (3, DOMAIN_MIN, 0),
                    (3, DOMAIN_MAX, 1),
                    (4, DOMAIN_MIN, 2),
                    (4, DOMAIN_MAX, 4),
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
        self.assert_explain(compute_domains_element_l_eq, domains, parameters, literal, expected_rows)
