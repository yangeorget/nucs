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

import itertools

import numpy as np
import pytest

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN, PROP_CONSISTENCY, PROP_INCONSISTENCY
from nucs.problems.problem import Problem
from nucs.propagators.alldifferent_propagator import (
    SORT_MAX_N,
    argsort_into,
    argsort_into_warm,
    compute_domains_alldifferent,
    explain_alldifferent,
    get_state_alldifferent,
    path_max,
    path_min,
    path_set,
)
from nucs.propagators.propagators import ALG_ALLDIFFERENT
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver
from tests.propagators.propagator_test import PropagatorTest


class TestAlldifferent(PropagatorTest):
    def test_path_min(self) -> None:
        a = np.array([2, 3, 4, 0, 1])
        assert path_min(a, 0) == 0
        assert path_min(a, 1) == 1
        assert path_min(a, 2) == 2
        assert path_min(a, 3) == 0
        assert path_min(a, 4) == 1

    def test_path_max(self) -> None:
        a = np.array([2, 3, 4, 0, 1])
        assert path_max(a, 0) == 4
        assert path_max(a, 1) == 3
        assert path_max(a, 2) == 4
        assert path_max(a, 3) == 3
        assert path_max(a, 4) == 4

    def test_path_set(self) -> None:
        a = np.array([2, 3, 4, 0, 1])
        path_set(a, 0, 4, -1)
        assert np.all(a == np.array([-1, 3, -1, 0, 1]))

    # both sides of SORT_MAX_N; a stale seed (a permutation of the keys of a previous call) is the case of the warm path
    @pytest.mark.parametrize("n", [1, 2, 5, SORT_MAX_N, SORT_MAX_N + 1, 3 * SORT_MAX_N])
    @pytest.mark.parametrize("bound", [DOMAIN_MIN, DOMAIN_MAX])
    def test_argsort_into_warm(self, n: int, bound: int) -> None:
        rng = np.random.default_rng(n * 2 + bound)
        # a seed that is a permutation of range(n) but decorrelated from the keys, as after a backtrack
        seed = rng.permutation(n).astype(np.int32)
        for _ in range(4):
            mins = rng.integers(0, 3 * n + 1, size=n, dtype=np.int32)
            domains = np.stack([mins, mins + rng.integers(0, n + 1, size=n, dtype=np.int32)], axis=1)
            domains = np.ascontiguousarray(domains, dtype=np.int32)
            cold = np.empty(n, dtype=np.int32)
            argsort_into(cold, domains, bound)
            argsort_into_warm(seed, domains, bound)
            # the two orders agree on the keys (not on the permutation: the ties differ), and the warm result is a
            # permutation
            assert np.array_equal(domains[seed, bound], domains[cold, bound])
            assert np.array_equal(np.sort(seed), np.arange(n))

    # above SORT_MAX_N the warm sort has a shift budget: a few moved bounds stay in it, a jump goes to np.argsort. Both
    # must give the same order; test_argsort_into_warm reaches only the second.
    @pytest.mark.parametrize("moved", [0, 1, 8, -1])  # -1 decorrelates the seed, which blows the budget
    @pytest.mark.parametrize("bound", [DOMAIN_MIN, DOMAIN_MAX])
    def test_argsort_into_warm_above_sort_max_n(self, moved: int, bound: int) -> None:
        n = 4 * SORT_MAX_N
        rng = np.random.default_rng(100 + moved * 2 + bound)
        keys = rng.integers(0, 4 * n, size=n, dtype=np.int32)
        seed = np.argsort(keys).astype(np.int32)  # sorted for the keys as they stood at the previous call
        if moved < 0:
            rng.shuffle(seed)
        else:
            for _ in range(moved):  # a few bounds move, as one decision does
                keys[rng.integers(0, n)] += rng.integers(1, 3 * n)
        other = keys + rng.integers(0, n + 1, size=n, dtype=np.int32)
        columns = (keys, other) if bound == DOMAIN_MIN else (other - 2 * n, keys)
        domains = np.ascontiguousarray(np.stack(columns, axis=1), dtype=np.int32)
        cold = np.empty(n, dtype=np.int32)
        argsort_into(cold, domains, bound)
        argsort_into_warm(seed, domains, bound)
        assert np.array_equal(domains[seed, bound], domains[cold, bound])
        assert np.array_equal(np.sort(seed), np.arange(n))

    @pytest.mark.parametrize(
        "domains,parameters,consistency_result,expected_domains",
        [
            (
                [(3, 6), (3, 4), (2, 5), (2, 4), (3, 4), (1, 6)],
                [],
                PROP_CONSISTENCY,
                [[6, 6], [3, 4], [5, 5], [2, 2], [3, 4], [1, 1]],
            ),
            ([(0, 0), (2, 2), (1, 2)], [], PROP_CONSISTENCY, [[0, 0], [2, 2], [1, 1]]),
            ([(0, 0), (0, 4), (0, 4), (0, 4), (0, 4)], [], PROP_CONSISTENCY, [[0, 0], [1, 4], [1, 4], [1, 4], [1, 4]]),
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
            compute_domains_alldifferent, domains, parameters, consistency_result, expected_domains
        )

    @pytest.mark.parametrize("variables,propagator_nb,solution_nb", [([], 0, 4), ([0], 0, 4), ([0, 1], 1, 2)])
    def test_an_alldifferent_under_two_variables_is_not_posted(
        self, variables: list[int], propagator_nb: int, solution_nb: int
    ) -> None:
        # the propagator reads its first variable, so with no variable a call crashes the process
        problem = Problem([(0, 1), (0, 1)])
        problem.add_propagator(ALG_ALLDIFFERENT, variables)
        assert problem.propagator_nb == propagator_nb
        assert sum(1 for _ in BacktrackSolver(problem).solve()) == solution_nb

    @pytest.mark.parametrize(
        "root,parameters",
        [
            # four variables, three values: failures and Hall intervals
            ([(0, 2), (0, 2), (0, 2), (0, 2)], []),
            # the same with offsets, also a negative one
            ([(0, 2), (0, 2), (0, 2), (0, 2)], [0, 1, 2, -1]),
            # three variables, four values: Hall intervals that do not cover all the values
            ([(0, 3), (0, 3), (0, 3)], []),
        ],
    )
    def test_explanations_against_brute_force(self, root: list[tuple[int, int]], parameters: list[int]) -> None:
        offsets = parameters or [0] * len(root)

        def is_solution(point: tuple[int, ...]) -> bool:
            shifted = [value + offset for value, offset in zip(point, offsets)]
            return len(set(shifted)) == len(shifted)

        self.assert_explanations_against_brute_force(compute_domains_alldifferent, root, parameters, is_solution)

    @pytest.mark.parametrize(
        "root,parameters",
        [
            ([(0, 2), (0, 2), (0, 2), (0, 2)], []),
            ([(0, 2), (0, 2), (0, 2), (0, 2)], [0, 1, 2, -1]),
            ([(0, 3), (0, 3), (0, 3)], []),
        ],
    )
    def test_explain_never_falls_back(self, root: list[tuple[int, int]], parameters: list[int]) -> None:
        # the naive explanation is sound, so the brute-force test cannot see a missed Hall interval; a Hall explanation
        # has at most 2n - 1 rows, the naive one 2n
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
            state = np.zeros(sum(get_state_alldifferent(n, parameters)), dtype=np.int32)
            if compute_domains_alldifferent(domains, parameters_arr, state) == PROP_INCONSISTENCY:
                continue
            for var_idx in range(n):
                literals = []
                if domains[var_idx, DOMAIN_MIN] > before[var_idx, DOMAIN_MIN]:
                    literals += [
                        (DOMAIN_MIN, int(domains[var_idx, DOMAIN_MIN])),
                        (DOMAIN_MIN, int(before[var_idx, DOMAIN_MIN]) + 1),
                    ]
                if domains[var_idx, DOMAIN_MAX] < before[var_idx, DOMAIN_MAX]:
                    literals += [
                        (DOMAIN_MAX, int(domains[var_idx, DOMAIN_MAX])),
                        (DOMAIN_MAX, int(before[var_idx, DOMAIN_MAX]) - 1),
                    ]
                for side, value in literals:
                    row_nb = explain_alldifferent(before, parameters_arr, var_idx, side, value, out)
                    assert row_nb < 2 * n, f"{(var_idx, side, value)} in {sub_box}: the naive explanation"

    @pytest.mark.parametrize(
        "domains,parameters,literal,expected_rows",
        [
            # x0 and x1 fill the Hall interval [0, 1], so x2 >= 2
            (
                [(0, 1), (0, 1), (0, 3)],
                [],
                (2, DOMAIN_MIN, 2),
                [(2, DOMAIN_MIN, 0), (0, DOMAIN_MIN, 0), (0, DOMAIN_MAX, 1), (1, DOMAIN_MIN, 0), (1, DOMAIN_MAX, 1)],
            ),
            # the mirror: x0 and x1 fill [2, 3], so x2 <= 1
            (
                [(2, 3), (2, 3), (0, 3)],
                [],
                (2, DOMAIN_MAX, 1),
                [(2, DOMAIN_MAX, 3), (0, DOMAIN_MIN, 2), (0, DOMAIN_MAX, 3), (1, DOMAIN_MIN, 2), (1, DOMAIN_MAX, 3)],
            ),
            # a weaker literal than the call wrote: [x3 >= 3] needs the Hall interval [1, 3], not [1, 2]
            (
                [(1, 3), (1, 3), (1, 3), (2, 5)],
                [],
                (3, DOMAIN_MIN, 3),
                [
                    (3, DOMAIN_MIN, 1),
                    (0, DOMAIN_MIN, 1),
                    (0, DOMAIN_MAX, 3),
                    (1, DOMAIN_MIN, 1),
                    (1, DOMAIN_MAX, 3),
                    (2, DOMAIN_MIN, 1),
                    (2, DOMAIN_MAX, 3),
                ],
            ),
            # the offsets: x0 + 0 and x1 + 1 fill [0, 1], so x2 >= 2
            (
                [(0, 1), (0, 0), (0, 3)],
                [0, 1, 0],
                (2, DOMAIN_MIN, 2),
                [(2, DOMAIN_MIN, 0), (0, DOMAIN_MIN, 0), (0, DOMAIN_MAX, 1), (1, DOMAIN_MIN, -1), (1, DOMAIN_MAX, 0)],
            ),
            # a failure: three variables inside [0, 1], and nothing on x3
            (
                [(0, 1), (0, 1), (0, 1), (0, 5)],
                [],
                (-1, DOMAIN_MIN, 0),
                [
                    (0, DOMAIN_MIN, 0),
                    (0, DOMAIN_MAX, 1),
                    (1, DOMAIN_MIN, 0),
                    (1, DOMAIN_MAX, 1),
                    (2, DOMAIN_MIN, 0),
                    (2, DOMAIN_MAX, 1),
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
        self.assert_explain(compute_domains_alldifferent, domains, parameters, literal, expected_rows)
