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
# Copyright 2024-2027 - Yan Georget
###############################################################################
import random
from itertools import combinations

import pytest

from nucs.constants import PROP_CONSISTENCY, PROP_ENTAILMENT, PROP_INCONSISTENCY
from nucs.propagators.diffn_propagator import compute_domains_diffn
from tests.propagators.propagator_test import PropagatorTest


class TestDiffn(PropagatorTest):
    @pytest.mark.parametrize(
        "domains,parameters,consistency_result,expected_domains",
        [
            # two 2x2 squares with plenty of room: no pruning (x0,x1,y0,y1)
            ([(0, 9), (0, 9), (0, 9), (0, 9)], [2, 2, 2, 2], PROP_CONSISTENCY, [[0, 9], [0, 9], [0, 9], [0, 9]]),
            # rectangle 0 is fixed at the origin (2x2); rectangle 1 (2x2) overlaps it in y, so x1 >= 2
            ([(0, 0), (0, 5), (0, 0), (0, 1)], [2, 2, 2, 2], PROP_CONSISTENCY, [[0, 0], [2, 5], [0, 0], [0, 1]]),
            # both squares pinned to the same cell -> overlap -> inconsistency
            ([(0, 0), (0, 0), (0, 0), (0, 0)], [2, 2, 2, 2], PROP_INCONSISTENCY, None),
            # fixed, non-overlapping placement -> entailed
            ([(0, 0), (2, 2), (0, 0), (0, 0)], [2, 2, 2, 2], PROP_ENTAILMENT, [[0, 0], [2, 2], [0, 0], [0, 0]]),
            # one pass fixes x1 at 0 and x3 at 1, where the rectangles 1 and 3 overlap: not entailed, and the next one fails
            (
                [(0, 0), (0, 1), (0, 0), (0, 1), (3, 4), (4, 4), (2, 3), (4, 4)],
                [1, 1, 1, 2, 1, 1, 2, 2],
                PROP_INCONSISTENCY,
                None,
            ),
        ],
    )
    def test_compute_domains(
        self,
        domains: list[int | tuple[int, int]],
        parameters: list[int],
        consistency_result: int,
        expected_domains: list[list[int]] | None,
    ) -> None:
        self.assert_compute_domains(compute_domains_diffn, domains, parameters, consistency_result, expected_domains)

    def test_soundness_against_brute_force(self) -> None:
        # four rectangles in a small square: a pass often fixes the last ones, and must not say that they do not overlap
        rng = random.Random(20260618)
        for _ in range(2000):
            n = rng.randint(2, 4)
            sizes = [rng.randint(1, 2) for _ in range(2 * n)]
            bounds = [(lo, lo + rng.randint(0, 1)) for lo in rng.choices(range(2), k=2 * n)]

            def is_solution(point: tuple[int, ...], sizes: list[int] = sizes) -> bool:
                return no_overlap(point, sizes)

            self.assert_sound_against_brute_force(compute_domains_diffn, bounds, sizes, is_solution)


def no_overlap(point: tuple[int, ...], sizes: list[int]) -> bool:
    """
    Tells whether each two rectangles are apart along x or along y.
    """
    n = len(point) // 2
    ends = [origin + size for origin, size in zip(point, sizes, strict=True)]
    return all(
        ends[i] <= point[j] or ends[j] <= point[i] or ends[n + i] <= point[n + j] or ends[n + j] <= point[n + i]
        for i, j in combinations(range(n), 2)
    )
