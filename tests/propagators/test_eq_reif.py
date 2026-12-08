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

import numpy as np
import pytest

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN, PROP_CONSISTENCY, PROP_ENTAILMENT, PROP_INCONSISTENCY
from nucs.propagators.eq_reif_propagator import compute_domains_eq_reif
from tests.propagators.propagator_test import PropagatorTest

INT32_MAX = np.iinfo(np.int32).max
INT32_MIN = np.iinfo(np.int32).min


class TestEqReif(PropagatorTest):
    @pytest.mark.parametrize(
        "domains,parameters,consistency_result,expected_domains",
        [
            # b is 1, so x = y: intersection
            ([(1, 1), (3, 5), (4, 6)], [], PROP_CONSISTENCY, [[1, 1], [4, 5], [4, 5]]),
            # b is 1, x = y already
            ([(1, 1), (4, 4), (4, 4)], [], PROP_ENTAILMENT, [[1, 1], [4, 4], [4, 4]]),
            # b is 1, no overlap
            ([(1, 1), (3, 4), (5, 6)], [], PROP_INCONSISTENCY, None),
            # b is 0, so x != y: already different
            ([(0, 0), (3, 4), (5, 6)], [], PROP_ENTAILMENT, [[0, 0], [3, 4], [5, 6]]),
            # b unknown, x and y have no overlap -> b = 0
            ([(0, 1), (3, 4), (5, 6)], [], PROP_ENTAILMENT, [[0, 0], [3, 4], [5, 6]]),
            # b unknown, x and y fixed same -> b = 1
            ([(0, 1), (4, 4), (4, 4)], [], PROP_ENTAILMENT, [[1, 1], [4, 4], [4, 4]]),
            # b unknown, x and y fixed different -> b = 0
            ([(0, 1), (4, 4), (5, 5)], [], PROP_ENTAILMENT, [[0, 0], [4, 4], [5, 5]]),
            # b unknown, no info
            ([(0, 1), (3, 5), (4, 6)], [], PROP_CONSISTENCY, [[0, 1], [3, 5], [4, 6]]),
            # b is 0, x and y both fixed same (inconsistent)
            ([(0, 0), (4, 4), (4, 4)], [], PROP_INCONSISTENCY, None),
            # b is 0, x and y both fixed to the same int32 limit (inconsistent)
            ([(0, 0), (INT32_MAX, INT32_MAX), (INT32_MAX, INT32_MAX)], [], PROP_INCONSISTENCY, None),
            ([(0, 0), (INT32_MIN, INT32_MIN), (INT32_MIN, INT32_MIN)], [], PROP_INCONSISTENCY, None),
            # b is 1, x and y both fixed different (inconsistent)
            ([(1, 1), (4, 4), (5, 5)], [], PROP_INCONSISTENCY, None),
            # b is 0, x fixed at y[DOMAIN_MAX] -> y[DOMAIN_MAX] tightened
            ([(0, 0), (5, 5), (3, 5)], [], PROP_CONSISTENCY, [[0, 0], [5, 5], [3, 4]]),
            # b is 0, x fixed at y[DOMAIN_MIN] -> y[DOMAIN_MIN] tightened
            ([(0, 0), (3, 3), (3, 5)], [], PROP_CONSISTENCY, [[0, 0], [3, 3], [4, 5]]),
            # b is 0, y fixed at x[DOMAIN_MIN] -> x[DOMAIN_MIN] tightened
            ([(0, 0), (4, 6), (4, 4)], [], PROP_CONSISTENCY, [[0, 0], [5, 6], [4, 4]]),
            # b is 0, y fixed at x[DOMAIN_MAX] -> x[DOMAIN_MAX] tightened
            ([(0, 0), (2, 4), (4, 4)], [], PROP_CONSISTENCY, [[0, 0], [2, 3], [4, 4]]),
        ],
    )
    def test_compute_domains(
        self,
        domains: list[int | tuple[int, int]],
        parameters: list[int],
        consistency_result: int,
        expected_domains: list[list[int]] | None,
    ) -> None:
        self.assert_compute_domains(compute_domains_eq_reif, domains, parameters, consistency_result, expected_domains)

    @pytest.mark.parametrize("y_bounds", [(0, 3), (1, 2), (2, 4)])
    def test_explanations_against_brute_force(self, y_bounds: tuple[int, int]) -> None:
        self.assert_explanations_against_brute_force(
            compute_domains_eq_reif, [(0, 1), (0, 3), y_bounds], [], lambda point: point[0] == (point[1] == point[2])
        )

    @pytest.mark.parametrize(
        "domains,parameters,literal,expected_rows",
        [
            # b is 1: the minimum of x rises to the minimum of y
            ([(1, 1), (0, 5), (2, 4)], [], (1, DOMAIN_MIN, 2), [(0, DOMAIN_MIN, 1), (2, DOMAIN_MIN, 2)]),
            # b is 1: the maximum of y falls to the maximum of x
            ([(1, 1), (0, 3), (2, 5)], [], (2, DOMAIN_MAX, 3), [(0, DOMAIN_MIN, 1), (1, DOMAIN_MAX, 3)]),
            # b is 0: x is 3, so the minimum of y moves off 3
            (
                [(0, 0), (3, 3), (3, 5)],
                [],
                (2, DOMAIN_MIN, 4),
                [(0, DOMAIN_MAX, 0), (1, DOMAIN_MIN, 3), (1, DOMAIN_MAX, 3), (2, DOMAIN_MIN, 3)],
            ),
            # b is 0: y is 4, so the maximum of x moves off 4
            (
                [(0, 0), (2, 4), (4, 4)],
                [],
                (1, DOMAIN_MAX, 3),
                [(0, DOMAIN_MAX, 0), (2, DOMAIN_MIN, 4), (2, DOMAIN_MAX, 4), (1, DOMAIN_MAX, 4)],
            ),
            # x is below y: b is 0
            ([(0, 1), (0, 2), (4, 5)], [], (0, DOMAIN_MAX, 0), [(1, DOMAIN_MAX, 2), (2, DOMAIN_MIN, 3)]),
            # y is below x: b is 0
            ([(0, 1), (4, 5), (0, 2)], [], (0, DOMAIN_MAX, 0), [(2, DOMAIN_MAX, 2), (1, DOMAIN_MIN, 3)]),
            # x and y are 4: b is 1
            (
                [(0, 1), (4, 4), (4, 4)],
                [],
                (0, DOMAIN_MIN, 1),
                [(1, DOMAIN_MIN, 4), (1, DOMAIN_MAX, 4), (2, DOMAIN_MIN, 4), (2, DOMAIN_MAX, 4)],
            ),
            # b is 1 and x is below y: failure
            (
                [(1, 1), (0, 2), (4, 5)],
                [],
                (-1, DOMAIN_MIN, 0),
                [(0, DOMAIN_MIN, 1), (1, DOMAIN_MAX, 2), (2, DOMAIN_MIN, 3)],
            ),
            # b is 0 and x and y are 4: failure
            (
                [(0, 0), (4, 4), (4, 4)],
                [],
                (-1, DOMAIN_MIN, 0),
                [(0, DOMAIN_MAX, 0), (1, DOMAIN_MIN, 4), (1, DOMAIN_MAX, 4), (2, DOMAIN_MIN, 4), (2, DOMAIN_MAX, 4)],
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
        self.assert_explain(compute_domains_eq_reif, domains, parameters, literal, expected_rows)
