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

import itertools
import random

import numpy as np
import pytest

from nucs.constants import (
    DOMAIN_MAX,
    DOMAIN_MIN,
    LIVE_SET_MIN_ARITY,
    PROP_CONSISTENCY,
    PROP_ENTAILMENT,
    PROP_INCONSISTENCY,
)
from nucs.propagators.count_eq_propagator import compute_domains_count_eq, explain_count_eq, get_state_count_eq
from tests.propagators.propagator_test import PropagatorTest, random_bounds


class TestCountEq(PropagatorTest):
    @pytest.mark.parametrize(
        "domains,parameters,consistency_result,expected_domains",
        [
            (
                [(1, 4), (3, 5), (3, 6), (6, 8), 3, 5, 0],
                [5],
                PROP_INCONSISTENCY,
                [],
            ),
            (
                [(1, 4), (3, 5), (3, 6), (6, 8), 3, 5, 1],
                [5],
                PROP_CONSISTENCY,
                [[1, 4], [3, 4], [3, 6], [6, 8], [3, 3], [5, 5], [1, 1]],
            ),
            (
                [(1, 4), (3, 5), (3, 6), (6, 8), 3, 5, 2],
                [5],
                PROP_CONSISTENCY,
                [[1, 4], [3, 5], [3, 6], [6, 8], [3, 3], [5, 5], [2, 2]],
            ),
            (
                [(1, 4), 5, (3, 6), (6, 8), 3, 5, (1, 2)],
                [5],
                PROP_CONSISTENCY,
                [[1, 4], [5, 5], [3, 6], [6, 8], [3, 3], [5, 5], [2, 2]],
            ),
            (
                [(1, 4), (3, 5), (3, 6), (6, 8), 3, 5, (-1, 10)],
                [5],
                PROP_CONSISTENCY,
                [[1, 4], [3, 5], [3, 6], [6, 8], [3, 3], [5, 5], [1, 3]],
            ),
            (
                [2, (0, 1), (3, 4), 2, 2, (2, 4)],
                [2],
                PROP_ENTAILMENT,
                [[2, 2], [0, 1], [3, 4], [2, 2], [2, 2], [3, 3]],
            ),
            (
                [(3, 5), 5, 5, 5, 3],
                [5],
                PROP_ENTAILMENT,
                [[3, 4], [5, 5], [5, 5], [5, 5], [3, 3]],
            ),
            (
                [(3, 5), (3, 5), 5, (1, 4), 3],
                [5],
                PROP_ENTAILMENT,
                [[5, 5], [5, 5], [5, 5], [1, 4], [3, 3]],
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
        self.assert_compute_domains(compute_domains_count_eq, domains, parameters, consistency_result, expected_domains)

    @pytest.mark.parametrize(
        "root,parameters",
        [
            # a inside the domains: the counter rules, x_k off a and x_k on a
            ([(0, 2), (0, 2), (0, 2), (0, 3)], [1]),
            # a at the bounds of the domains, and a counter wider than the count
            ([(0, 1), (0, 1), (1, 2), (-1, 3)], [1]),
        ],
    )
    def test_explanations_against_brute_force(self, root: list[tuple[int, int]], parameters: list[int]) -> None:
        def is_solution(point: tuple[int, ...]) -> bool:
            return sum(1 for x in point[:-1] if x == parameters[0]) == point[-1]

        self.assert_explanations_against_brute_force(compute_domains_count_eq, root, parameters, is_solution)

    @pytest.mark.parametrize(
        "root,parameters",
        [
            ([(0, 2), (0, 2), (0, 2), (0, 3)], [1]),
            ([(0, 1), (0, 1), (1, 2), (-1, 3)], [1]),
            # a weakest literal below a: an x_k fixed to 2 from 0 gives [x_k >= 1] to explain
            ([(0, 3), (0, 3), (0, 3), (0, 2)], [2]),
        ],
    )
    def test_explain_never_falls_back(self, root: list[tuple[int, int]], parameters: list[int]) -> None:
        # each rule reads the bounds of the start of the call, thus each literal and failure has its rule, also the
        # weakest literal of each bound that moved, which the analysis can ask for. The naive explanation of [x >= v] has
        # the opposite bound [x <= max], which no rule needs; a failure has at most 2n - 1 rows (the counter, and
        # m + 1 <= n - 1 fixed x_k with two rows each), fewer than the 2n of the naive one
        n = len(root)
        parameters_arr = np.array(parameters, dtype=np.int32)
        out = np.zeros((2 * n, 3), dtype=np.int32)
        intervals = [
            [(lo, hi) for lo in range(root_lo, root_hi + 1) for hi in range(lo, root_hi + 1)]
            for root_lo, root_hi in root
        ]
        for sub_box in itertools.product(*intervals):
            before = np.array(sub_box, dtype=np.int32)
            domains = before.copy()
            state = np.zeros(sum(get_state_count_eq(n, parameters)), dtype=np.int32)
            if compute_domains_count_eq(domains, parameters_arr, state) == PROP_INCONSISTENCY:
                row_nb = explain_count_eq(before, parameters_arr, -1, DOMAIN_MIN, 0, out)
                assert row_nb < 2 * n, f"failure in {sub_box}: the naive explanation"
                continue
            for var_idx in range(n):
                for side in (DOMAIN_MIN, DOMAIN_MAX):
                    if domains[var_idx, side] == before[var_idx, side]:
                        continue
                    weakest = int(before[var_idx, side]) + (1 if side == DOMAIN_MIN else -1)
                    for value in (int(domains[var_idx, side]), weakest):
                        row_nb = explain_count_eq(before, parameters_arr, var_idx, side, value, out)
                        opposite = [var_idx, 1 - side, int(before[var_idx, 1 - side])]
                        assert opposite not in out[:row_nb].tolist(), f"{(var_idx, side, value)} in {sub_box}: naive"

    def test_explain_on_the_live_set_path(self) -> None:
        # from LIVE_SET_MIN_ARITY variables the propagator scans a live set, which the brute-force tests are too small
        # to reach: each literal it writes gets a rule (no opposite bound), each row is true in the box, and one call on
        # a wide root narrowed by the explanation gives the literal again, or fails
        rng = random.Random(20261207)
        n = LIVE_SET_MIN_ARITY + 1
        parameters = [1]
        parameters_arr = np.array(parameters, dtype=np.int32)
        out = np.zeros((2 * n, 3), dtype=np.int32)
        root = [(0, 3)] * (n - 1) + [(0, n - 1)]
        literal_nb = 0
        for _ in range(300):
            before = np.array(random_bounds(rng, n - 1, 0, 3) + random_bounds(rng, 1, 0, n - 1), dtype=np.int32)
            domains = before.copy()
            state = np.zeros(sum(get_state_count_eq(n, parameters)), dtype=np.int32)
            if compute_domains_count_eq(domains, parameters_arr, state) == PROP_INCONSISTENCY:
                continue
            for var_idx in range(n):
                for side in (DOMAIN_MIN, DOMAIN_MAX):
                    if domains[var_idx, side] == before[var_idx, side]:
                        continue
                    value = int(domains[var_idx, side])
                    row_nb = explain_count_eq(before, parameters_arr, var_idx, side, value, out)
                    rows = out[:row_nb].tolist()
                    assert [var_idx, 1 - side, int(before[var_idx, 1 - side])] not in rows, (var_idx, side, value)
                    box = np.array(root, dtype=np.int32)
                    for idx, row_side, row_value in rows:
                        if row_side == DOMAIN_MIN:
                            assert before[idx, DOMAIN_MIN] >= row_value
                            box[idx, DOMAIN_MIN] = max(box[idx, DOMAIN_MIN], row_value)
                        else:
                            assert before[idx, DOMAIN_MAX] <= row_value
                            box[idx, DOMAIN_MAX] = min(box[idx, DOMAIN_MAX], row_value)
                    box_state = np.zeros(sum(get_state_count_eq(n, parameters)), dtype=np.int32)
                    if compute_domains_count_eq(box, parameters_arr, box_state) != PROP_INCONSISTENCY:
                        if side == DOMAIN_MIN:
                            assert box[var_idx, DOMAIN_MIN] >= value, (var_idx, side, value, rows)
                        else:
                            assert box[var_idx, DOMAIN_MAX] <= value, (var_idx, side, value, rows)
                    literal_nb += 1
        assert literal_nb > 100  # the sample reaches the rules

    @pytest.mark.parametrize(
        "domains,parameters,literal,expected_rows",
        [
            # [c >= 2]: two x_k fixed to 1, and nothing of the third
            (
                [(1, 1), (1, 1), (0, 2), (0, 3)],
                [1],
                (3, DOMAIN_MIN, 2),
                [(0, DOMAIN_MIN, 1), (0, DOMAIN_MAX, 1), (1, DOMAIN_MIN, 1), (1, DOMAIN_MAX, 1)],
            ),
            # [c <= 1]: two x_k exclude 1, each by one bound
            ([(2, 3), (0, 0), (0, 2), (0, 3)], [1], (3, DOMAIN_MAX, 1), [(0, DOMAIN_MIN, 2), (1, DOMAIN_MAX, 0)]),
            # x_2 off 1: c <= 1 and x_0 is 1 already, and the bound of x_2 at 1
            (
                [(1, 1), (0, 2), (1, 2), (0, 1)],
                [1],
                (2, DOMAIN_MIN, 2),
                [(3, DOMAIN_MAX, 1), (0, DOMAIN_MIN, 1), (0, DOMAIN_MAX, 1), (2, DOMAIN_MIN, 1)],
            ),
            # x_2 on 1: c >= 1 and the two other x_k exclude 1
            (
                [(2, 2), (0, 0), (0, 2), (1, 3)],
                [1],
                (2, DOMAIN_MIN, 1),
                [(3, DOMAIN_MIN, 1), (0, DOMAIN_MIN, 2), (1, DOMAIN_MAX, 0)],
            ),
            # [c >= 3] and [x_2 >= 3] do not follow from these bounds: the naive explanation
            (
                [(1, 1), (1, 1), (0, 2), (0, 3)],
                [1],
                (3, DOMAIN_MIN, 3),
                [
                    (0, DOMAIN_MIN, 1),
                    (0, DOMAIN_MAX, 1),
                    (1, DOMAIN_MIN, 1),
                    (1, DOMAIN_MAX, 1),
                    (2, DOMAIN_MIN, 0),
                    (2, DOMAIN_MAX, 2),
                    (3, DOMAIN_MIN, 0),
                    (3, DOMAIN_MAX, 3),
                ],
            ),
            (
                [(1, 1), (0, 2), (1, 2), (0, 1)],
                [1],
                (2, DOMAIN_MIN, 3),
                [
                    (0, DOMAIN_MIN, 1),
                    (0, DOMAIN_MAX, 1),
                    (1, DOMAIN_MIN, 0),
                    (1, DOMAIN_MAX, 2),
                    (2, DOMAIN_MIN, 1),
                    (2, DOMAIN_MAX, 2),
                    (3, DOMAIN_MIN, 0),
                    (3, DOMAIN_MAX, 1),
                ],
            ),
            # a failure: c <= 1 and two x_k fixed to 1
            (
                [(1, 1), (1, 1), (0, 2), (0, 1)],
                [1],
                (-1, DOMAIN_MIN, 0),
                [(3, DOMAIN_MAX, 1), (0, DOMAIN_MIN, 1), (0, DOMAIN_MAX, 1), (1, DOMAIN_MIN, 1), (1, DOMAIN_MAX, 1)],
            ),
            # a failure: c >= 2 and two of three x_k exclude 1
            (
                [(2, 2), (0, 0), (0, 2), (2, 3)],
                [1],
                (-1, DOMAIN_MIN, 0),
                [(3, DOMAIN_MIN, 2), (0, DOMAIN_MIN, 2), (1, DOMAIN_MAX, 0)],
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
        self.assert_explain(compute_domains_count_eq, domains, parameters, literal, expected_rows)

    @pytest.mark.parametrize("backtrack", [False, True])
    def test_live_set_is_sound(self, backtrack: bool) -> None:
        # 100 seeds: n straddles LIVE_SET_MIN_ARITY, so both the plain scan and the live set are well sampled
        for seed in range(100):
            rng = np.random.default_rng(seed)
            n = int(rng.integers(3, 40))
            a = int(rng.integers(0, 5))
            domains = np.empty((n + 1, 2), dtype=np.int32)
            for i in range(n):
                lo = int(rng.integers(0, 5))
                domains[i] = (lo, lo + int(rng.integers(0, 5)))
            domains[n] = (0, n)  # the counter
            self.assert_live_set_is_sound(compute_domains_count_eq, domains, [a], rng, backtrack, f"seed {seed}")

    def test_soundness_against_brute_force(self) -> None:
        # the counter ranges one past each end of what can be counted: a count that cannot reach it used to empty it
        # without failing, and the search went on to return a wrong solution
        rng = random.Random(20260918)
        for _ in range(1000):
            n = rng.randint(1, 4)
            a = rng.randint(0, 2)

            def is_solution(p: tuple[int, ...], a: int = a) -> bool:
                return p[:-1].count(a) == p[-1]

            self.assert_sound_against_brute_force(
                compute_domains_count_eq,
                random_bounds(rng, n, 0, 3) + random_bounds(rng, 1, -1, n + 1),
                [a],
                is_solution,
            )
