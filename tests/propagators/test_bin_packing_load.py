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
from numpy.typing import NDArray

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN, PROP_CONSISTENCY, PROP_INCONSISTENCY
from nucs.propagators.bin_packing_load_propagator import (
    compute_domains_bin_packing_load,
    explain_bin_packing_load,
    get_state_bin_packing_load,
)
from nucs.propagators.explanations import explain_naive
from tests.propagators.propagator_test import PropagatorTest


class TestBinPackingLoad(PropagatorTest):
    # domains = [load_bin1, load_bin2, ...loads..., bin_item0, bin_item1, ...]; parameters = [bin_offset=1, w...]
    @pytest.mark.parametrize(
        "domains,parameters,consistency_result,expected_domains",
        [
            # all items placed -> each load is fully determined
            (
                [(0, 100), (0, 100), (1, 1), (2, 2), (1, 1)],
                [1, 3, 2, 5],
                PROP_CONSISTENCY,
                [[8, 8], [2, 2], [1, 1], [2, 2], [1, 1]],
            ),
            # one free item -> loads get required (fixed items) lower and possible (candidates) upper bounds
            (
                [(0, 100), (0, 100), (1, 2), (1, 1), (2, 2)],
                [1, 3, 2, 5],
                PROP_CONSISTENCY,
                [[2, 5], [5, 8], [1, 2], [1, 1], [2, 2]],
            ),
            # bin 1 capacity 4 cannot hold either weight-5 item -> both pushed to bin 2 (overflow pruning)
            (
                [(0, 4), (0, 100), (1, 2), (1, 2)],
                [1, 5, 5],
                PROP_CONSISTENCY,
                [[0, 0], [10, 10], [2, 2], [2, 2]],
            ),
            # bin 1 needs load >= 4 and only item 0 (w=5) can supply it -> item 0 forced into bin 1
            (
                [(4, 100), (0, 100), (1, 2), (1, 2)],
                [1, 5, 3],
                PROP_CONSISTENCY,
                [[5, 8], [0, 3], [1, 1], [1, 2]],
            ),
            # no-sum load tightening: both weight-5 items may go to bin 1, so its load can only be 0, 5 or 10;
            # a domain of [1, 9] therefore collapses to exactly 5
            (
                [(1, 9), (0, 100), (1, 2), (1, 2)],
                [1, 5, 5],
                PROP_CONSISTENCY,
                [[5, 5], [5, 5], [1, 2], [1, 2]],
            ),
            # no-sum infeasibility: bin 1 load fixed to 4 but subsets of {5, 5} only reach 0, 5, 10
            ([(4, 4), (0, 100), (1, 2), (1, 2)], [1, 5, 5], PROP_INCONSISTENCY, None),
            # item fixed to bin 1 forces load 5 but that load is capped at 3 -> inconsistency
            ([(0, 3), (0, 100), (1, 1)], [1, 5], PROP_INCONSISTENCY, None),
            # an item on values that are not bins gets the bins (it was in no load)
            (
                [(0, 100), (0, 100), (0, 3)],
                [1, 2],
                PROP_CONSISTENCY,
                [[0, 2], [0, 2], [1, 2]],
            ),
            # bins 0..1 (offset 0): the item gets bin 0, so the load of bin 0 is its weight
            (
                [(0, 100), (0, 100), (-1, 0)],
                [0, 2],
                PROP_CONSISTENCY,
                [[2, 2], [0, 0], [0, 0]],
            ),
            # an item with no bin in its domain -> inconsistency
            ([(0, 100), (3, 4)], [1, 2], PROP_INCONSISTENCY, None),
            # already tight and consistent -> no change
            (
                [(8, 8), (2, 2), (1, 1), (2, 2), (1, 1)],
                [1, 3, 2, 5],
                PROP_CONSISTENCY,
                [[8, 8], [2, 2], [1, 1], [2, 2], [1, 1]],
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
            compute_domains_bin_packing_load, domains, parameters, consistency_result, expected_domains
        )

    @pytest.mark.parametrize(
        "root,parameters",
        [
            # two bins, three items: exclusion, forcing, the load bounds and the total weight
            ([(0, 3), (0, 3), (1, 2), (1, 2), (1, 2)], [1, 1, 2, 2]),
            # two bins, two items whose values go out of the bins: the first call puts them in the bins
            ([(0, 2), (0, 2), (0, 3), (0, 3)], [1, 2, 1]),
            # three bins: a bin reads the items that an earlier bin fixed
            ([(0, 2), (0, 2), (0, 2), (1, 3), (1, 3)], [1, 1, 2]),
        ],
    )
    def test_explanations_against_brute_force(self, root: list[tuple[int, int]], parameters: list[int]) -> None:
        bin_nb = len(root) - (len(parameters) - 1)

        def is_solution(point: tuple[int, ...]) -> bool:
            loads = [0] * bin_nb
            for i, b in enumerate(point[bin_nb:]):
                if not parameters[0] <= b < parameters[0] + bin_nb:
                    return False  # each item is in a bin
                loads[b - parameters[0]] += parameters[1 + i]
            return list(point[:bin_nb]) == loads

        self.assert_explanations_against_brute_force(compute_domains_bin_packing_load, root, parameters, is_solution)

    @pytest.mark.parametrize(
        "root,parameters",
        [
            # one bin: no chain between bins, thus no literal needs the naive explanation
            ([(0, 6), (0, 2), (0, 2), (0, 2)], [1, 1, 2, 3]),
            ([(0, 5), (1, 1), (0, 1), (1, 2)], [1, 2, 2, 3]),
        ],
    )
    def test_explain_never_falls_back_with_one_bin(self, root: list[tuple[int, int]], parameters: list[int]) -> None:
        # the naive fallback is sound, so the brute-force test cannot see a rule that the explanation misses. The
        # naive explanation of [x >= v] has the opposite bound [x <= max], which this explanation never needs; with one
        # bin, a failure needs one bound of the load at most, thus it never has the 2n rows of the naive one
        n = len(root)
        parameters_arr = np.array(parameters, dtype=np.int32)
        out = np.zeros((2 * n, 3), dtype=np.int32)
        naive_out = np.zeros((2 * n, 3), dtype=np.int32)

        def is_naive(box: NDArray, var_idx: int, side: int, value: int) -> bool:
            row_nb = explain_bin_packing_load(box, parameters_arr, var_idx, side, value, out)
            if var_idx >= 0:
                rows = out[:row_nb].tolist()
                return [var_idx, DOMAIN_MAX if side == DOMAIN_MIN else DOMAIN_MIN, int(box[var_idx, 1 - side])] in rows
            naive_nb = explain_naive(box, parameters_arr, var_idx, side, value, naive_out)
            return row_nb == naive_nb and np.array_equal(out[:row_nb], naive_out[:naive_nb])

        intervals = [
            [(lo, hi) for lo in range(root_lo, root_hi + 1) for hi in range(lo, root_hi + 1)]
            for root_lo, root_hi in root
        ]
        for sub_box in itertools.product(*intervals):
            before = np.array(sub_box, dtype=np.int32)
            domains = before.copy()
            state = np.zeros(sum(get_state_bin_packing_load(n, parameters)), dtype=np.int32)
            if compute_domains_bin_packing_load(domains, parameters_arr, state) == PROP_INCONSISTENCY:
                assert not is_naive(before, -1, DOMAIN_MIN, 0), f"failure in {sub_box}: the naive explanation"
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
                    assert not is_naive(before, var_idx, side, value), (
                        f"{(var_idx, side, value)} in {sub_box}: the naive explanation"
                    )

    @pytest.mark.parametrize(
        "domains,parameters",
        [
            # 2 * (30 + 3) * 30 * 301 cells of subset sums, above EXPLAIN_WORK_CAP; below it, [load_1 >= 2] needs only
            # the bounds of the item fixed to bin 1
            ([(0, 300), (0, 300), (1, 1)] + [(1, 2)] * 29, [1] + [10] * 30),
            # a negative weight, which the subset sums do not allow
            ([(0, 3), (0, 3), (1, 1), (1, 2)], [1, 2, -1]),
        ],
    )
    def test_explain_falls_back_to_naive(self, domains: list[tuple[int, int]], parameters: list[int]) -> None:
        box = np.array(domains, dtype=np.int32)
        parameters_arr = np.array(parameters, dtype=np.int32)
        out = np.zeros((2 * len(box), 3), dtype=np.int32)
        naive_out = np.zeros((2 * len(box), 3), dtype=np.int32)
        row_nb = explain_bin_packing_load(box, parameters_arr, 0, DOMAIN_MIN, 2, out)
        naive_nb = explain_naive(box, parameters_arr, 0, DOMAIN_MIN, 2, naive_out)
        assert row_nb == naive_nb and np.array_equal(out[:row_nb], naive_out[:naive_nb])

    @pytest.mark.parametrize(
        "domains,parameters,literal,expected_rows",
        [
            # bin 1 holds at most 4, thus the item of weight 5 is not in it; [bin_0 >= 1] is not a row, since each item
            # is in a bin
            ([(0, 4), (0, 100), (1, 2), (1, 2)], [1, 5, 5], (2, DOMAIN_MIN, 2), [(0, DOMAIN_MAX, 4)]),
            # bin 1 needs at least 4 and the other item weighs 3: the item of weight 5 is in bin 1
            ([(4, 100), (0, 100), (1, 2), (1, 2)], [1, 5, 3], (2, DOMAIN_MAX, 1), [(0, DOMAIN_MIN, 4)]),
            # the subsets of {3, 3} reach 0, 3, 6, thus a load of at least 1 is at least 3
            ([(1, 5), (0, 6), (1, 2), (1, 2)], [1, 3, 3], (0, DOMAIN_MIN, 3), [(0, DOMAIN_MIN, 1)]),
            # a failure: no subset of {3, 3} gives 4, and the bin does not need the item in it
            (
                [(4, 4), (0, 6), (1, 1), (1, 2)],
                [1, 3, 3],
                (-1, DOMAIN_MIN, 0),
                [(0, DOMAIN_MIN, 4), (0, DOMAIN_MAX, 4)],
            ),
            # bin 1 fails: it needs the item of weight 5 and cannot hold it; [bin_0 >= 2] takes the exclusion from
            # bin 1, because forcing into bin 1 would give bin_0 = 1
            ([(4, 4), (0, 8), (1, 2), (1, 1)], [1, 5, 3], (2, DOMAIN_MIN, 2), [(0, DOMAIN_MAX, 4)]),
            # the total weight 7: load 2 is at least 5, thus load 1 is at most 2; each item is in a bin, so their
            # bounds are not rows
            ([(0, 10), (5, 10), (1, 2), (1, 2)], [1, 3, 4], (0, DOMAIN_MAX, 2), [(1, DOMAIN_MIN, 5)]),
        ],
    )
    def test_explain(
        self,
        domains: list[tuple[int, int]],
        parameters: list[int],
        literal: tuple[int, int, int],
        expected_rows: list[tuple[int, int, int]],
    ) -> None:
        self.assert_explain(compute_domains_bin_packing_load, domains, parameters, literal, expected_rows)

    def test_soundness_against_brute_force(self) -> None:
        """Fuzz: the propagator must never drop a value that appears in some solution, nor report
        inconsistency when a solution exists (checked against exhaustive enumeration)."""
        rng = random.Random(20260814)
        for _ in range(4000):
            bin_nb = rng.randint(1, 3)
            item_nb = rng.randint(1, 5)
            weights = [rng.randint(1, 4) for _ in range(item_nb)]
            total = sum(weights)
            load_doms = [_pair(rng.randint(0, total), rng.randint(0, total)) for _ in range(bin_nb)]
            # the values 0 and bin_nb + 1 are not bins: an item on them was in no load
            bin_doms = [_pair(rng.randint(0, bin_nb + 1), rng.randint(0, bin_nb + 1)) for _ in range(item_nb)]
            solutions = _brute_solutions(weights, load_doms, bin_doms)
            arr = np.array(list(load_doms) + list(bin_doms), dtype=np.int32)
            parameters = [1, *weights]
            trailed_nb, hint_nb = get_state_bin_packing_load(len(arr), parameters)
            status = compute_domains_bin_packing_load(
                arr,
                np.array(parameters, dtype=np.int32),
                np.zeros(trailed_nb + hint_nb, dtype=np.int32),
            )
            # only soundness is asserted: with no solution the propagator may or may not detect it (the exact
            # subset-sum reasoning is complete within its budget but the budget can be exceeded)
            if solutions:
                assert status != PROP_INCONSISTENCY, (weights, load_doms, bin_doms)
                for var in range(bin_nb + item_nb):
                    lo = min(sol[var] for sol in solutions)
                    hi = max(sol[var] for sol in solutions)
                    assert arr[var][DOMAIN_MIN] <= lo and arr[var][DOMAIN_MAX] >= hi, (
                        weights,
                        load_doms,
                        bin_doms,
                        var,
                    )


def _pair(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a <= b else (b, a)


def _brute_solutions(
    weights: list[int], load_doms: list[tuple[int, int]], bin_doms: list[tuple[int, int]]
) -> list[list[int]]:
    """Enumerates every assignment of the items to the bins (offset 1) whose resulting loads fit the load domains."""
    bin_nb = len(load_doms)
    solutions = []
    for assignment in itertools.product(*[range(max(lo, 1), min(hi, bin_nb) + 1) for lo, hi in bin_doms]):
        loads = [0] * bin_nb
        for i, b in enumerate(assignment):
            loads[b - 1] += weights[i]
        if all(load_doms[j][0] <= loads[j] <= load_doms[j][1] for j in range(bin_nb)):
            solutions.append(loads + list(assignment))
    return solutions
