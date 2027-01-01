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

from nucs.constants import PROP_CONSISTENCY, PROP_INCONSISTENCY
from nucs.propagators.cumulative_propagator import compute_domains_cumulative_var
from tests.propagators.propagator_test import PropagatorTest
from tests.propagators.test_cumulative import fits


class TestCumulativeVar(PropagatorTest):
    # domains = [start_0, ..., start_{n-1}, dur_0, ..., dur_{n-1}]; parameters = [h_0, ..., h_{n-1}, capacity]
    @pytest.mark.parametrize(
        "domains,parameters,consistency_result,expected_domains",
        [
            # task 0 fixed at 0 with duration 2 fills [0, 2) at capacity, so task 1 (duration >= 1) starts at 2
            (
                [(0, 0), (0, 5), (2, 2), (1, 1)],
                [1, 1, 1],
                PROP_CONSISTENCY,
                [[0, 0], [2, 5], [2, 2], [1, 1]],
            ),
            # both durations may be 0 (tasks possibly absent): the minimum duration is 0, so nothing is forced
            (
                [(0, 0), (0, 0), (0, 1), (0, 1)],
                [1, 1, 1],
                PROP_CONSISTENCY,
                [[0, 0], [0, 0], [0, 1], [0, 1]],
            ),
            # both tasks fixed at 0 with duration 1 and height 1 overload a capacity of 1
            ([(0, 0), (0, 0), (1, 1), (1, 1)], [1, 1, 1], PROP_INCONSISTENCY, None),
            # one call fixes the starts at 3, 5, 5 and 2, where the tasks 0, 1 and 2 overlap: not entailed
            (
                [(2, 5), (5, 5), (5, 5), (2, 5), (1, 1), (1, 1), (3, 3), (3, 3)],
                [3, 1, 3, 2, 4],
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
        self.assert_compute_domains(
            compute_domains_cumulative_var, domains, parameters, consistency_result, expected_domains
        )

    def test_soundness_against_brute_force(self) -> None:
        rng = random.Random(20260814)
        for _ in range(3000):
            n = rng.randint(1, 4)
            parameters = [*(rng.randint(0, 3) for _ in range(n)), rng.randint(1, 4)]
            bounds = [(lo, lo + rng.randint(0, 3)) for lo in rng.choices(range(3), k=n)]
            # a free duration is rare: a call that fixes all the starts must not say that the tasks fit
            bounds += [(lo, lo + rng.choice([0, 0, 0, 1])) for lo in rng.choices(range(3), k=n)]

            def is_solution(point: tuple[int, ...], n: int = n, parameters: list[int] = parameters) -> bool:
                return fits(point[:n], point[n:], parameters[:n], parameters[n])

            self.assert_sound_against_brute_force(compute_domains_cumulative_var, bounds, parameters, is_solution)
