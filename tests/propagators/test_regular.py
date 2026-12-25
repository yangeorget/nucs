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

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN, PROP_CONSISTENCY, PROP_ENTAILMENT, PROP_INCONSISTENCY
from nucs.problems.problem import Problem
from nucs.propagators.explanations import explain_naive
from nucs.propagators.propagators import ALG_REGULAR
from nucs.propagators.regular_propagator import (
    STATE_STAMP,
    compute_domains_regular,
    explain_regular,
    get_state_regular,
    is_vacuous_regular,
)
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver
from tests.propagators.propagator_test import PropagatorTest

# DFA over {1, 2} accepting words with at least one 2: params [Q, S, q0, d(row-major), accept]
AT_LEAST_ONE_2 = [2, 2, 1, 1, 2, 2, 2, 0, 1]

# Q=1, S=2, q0=1, both symbols self-loop on the single accepting state: accepts every word over {1, 2}
ALL_ACCEPTING = [1, 2, 1, 1, 1, 1]

# a nonogram row with the clue 3, 1 is white and 2 is black: before the block, 1, 2 or 3 blacks, after the block
CLUE_3 = [5, 2, 1, 1, 2, 0, 3, 0, 4, 5, 0, 5, 0, 0, 0, 0, 1, 1]

# a nonogram row with the clue 2 1
CLUE_2_1 = [6, 2, 1, 1, 2, 0, 3, 4, 0, 4, 5, 6, 0, 6, 0, 0, 0, 0, 0, 1, 1]

# over {1, 2, 3}: no symbol twice in a row, and the last symbol is 3; the state is the last symbol + 1
NO_REPEAT_LAST_3 = [4, 3, 1, 2, 3, 4, 0, 3, 4, 2, 0, 4, 2, 3, 0, 0, 0, 0, 1]

# over {1, 2, 3}, two symbols: the first is 1, or the second is 3
FIRST_1_OR_SECOND_3 = [4, 3, 1, 2, 3, 3, 4, 4, 4, 0, 0, 4, 0, 0, 0, 0, 0, 0, 1]

# over {1, 2, 3}, one symbol: 1 or 3; the initial state is 2, not 1
ONE_OR_THREE = [2, 3, 2, 0, 0, 0, 1, 0, 1, 1, 0]


class TestRegular(PropagatorTest):
    @pytest.mark.parametrize(
        "domains,parameters,consistency_result,expected_domains",
        [
            # x0 fixed to 1 so the single remaining position must carry the required 2
            ([(1, 1), (1, 2)], AT_LEAST_ONE_2, PROP_ENTAILMENT, [[1, 1], [2, 2]]),
            # every symbol is 1 -> the automaton never reaches its accepting state
            ([(1, 1), (1, 1)], AT_LEAST_ONE_2, PROP_INCONSISTENCY, None),
            # three free positions: each may still be 1 (another position supplies the 2) -> no pruning
            ([(1, 2), (1, 2), (1, 2)], AT_LEAST_ONE_2, PROP_CONSISTENCY, [[1, 2], [1, 2], [1, 2]]),
            # the automaton accepting every word leaves the domains untouched (Q=1, always in the accept state)
            ([(1, 2), (1, 2)], [1, 2, 1, 1, 1, 1], PROP_CONSISTENCY, [[1, 2], [1, 2]]),
            # the initial state is not a state of the automaton: no word is accepted
            ([(1, 2)] * 3, [2, 2, 0, 1, 2, 1, 2, 1, 1], PROP_INCONSISTENCY, None),
            ([(1, 2)] * 3, [2, 2, 3, 1, 2, 1, 2, 1, 1], PROP_INCONSISTENCY, None),
        ],
    )
    def test_compute_domains(
        self,
        domains: list[int | tuple[int, int]],
        parameters: list[int],
        consistency_result: int,
        expected_domains: list[list[int]] | None,
    ) -> None:
        self.assert_compute_domains(compute_domains_regular, domains, parameters, consistency_result, expected_domains)

    def test_binary_is_domain_consistent(self) -> None:
        """
        Random DFAs on a binary alphabet, where intervals lose nothing: the propagator is domain consistent, so each
        variable keeps exactly the values of the accepted words, and an unsatisfiable instance fails.
        """
        rng = random.Random(20260814)
        for _ in range(4000):
            q_nb = rng.randint(1, 4)
            s_nb = 2
            d = [rng.randint(0, q_nb) for _ in range(q_nb * s_nb)]
            q0 = 1
            accept = [rng.randint(0, 1) for _ in range(q_nb)]
            length = rng.randint(1, 4)
            doms = [_pair(rng.randint(1, 2), rng.randint(1, 2)) for _ in range(length)]
            params = [q_nb, s_nb, q0, *d, *accept]
            solutions = _brute_solutions(doms, q_nb, s_nb, d, q0, accept)
            arr = np.array(list(doms), dtype=np.int32)
            # sized as bc_algorithm does: regular keeps its passes and its cache in the block, so an empty block is not
            # valid
            trailed_nb, hint_nb = get_state_regular(length, params)
            prop_state = np.zeros(trailed_nb + hint_nb, dtype=np.int32)
            status = compute_domains_regular(arr, np.array(params, dtype=np.int32), prop_state)
            if not solutions:
                assert status == PROP_INCONSISTENCY, (d, accept, doms)
                continue
            assert status != PROP_INCONSISTENCY, (d, accept, doms)
            for var in range(length):
                values = {sol[var] for sol in solutions}
                assert arr[var][DOMAIN_MIN] == min(values) and arr[var][DOMAIN_MAX] == max(values), (
                    d,
                    accept,
                    doms,
                    var,
                )

    @pytest.mark.parametrize(
        "stamp,mark",
        [
            (0, 0),
            # the stamp starts again after some calls, and the block has the marks of the first call of the solve
            (np.iinfo(np.int32).max - 4, 1),
        ],
    )
    def test_a_used_state_gives_the_result_of_a_new_one(self, stamp: int, mark: int) -> None:
        # the marks of a call stay in the state, and the next calls must not read them
        rng = random.Random(20261225)
        for _ in range(200):
            q_nb, s_nb, length = rng.randint(2, 6), rng.randint(2, 3), rng.randint(2, 5)
            d = [rng.randint(0, q_nb) for _ in range(q_nb * s_nb)]
            accept = [rng.randint(0, 1) for _ in range(q_nb)]
            parameters = [q_nb, s_nb, rng.randint(1, q_nb), *d, *accept]
            parameters_arr = np.array(parameters, dtype=np.int32)
            trailed_nb, hint_nb = get_state_regular(length, parameters)
            used_state = np.full(trailed_nb + hint_nb, mark, dtype=np.int32)
            used_state[STATE_STAMP] = stamp
            for _ in range(8):
                bounds = [_pair(rng.randint(1, s_nb), rng.randint(1, s_nb)) for _ in range(length)]
                domains = np.array(bounds, dtype=np.int32)
                expected_domains = domains.copy()
                status = compute_domains_regular(domains, parameters_arr, used_state)
                expected_status = compute_domains_regular(expected_domains, parameters_arr, np.zeros_like(used_state))
                assert status == expected_status, (parameters, bounds)
                assert np.array_equal(domains, expected_domains), (parameters, bounds)

    @pytest.mark.parametrize(
        "root,parameters",
        [
            # cuts on both sides of the layer, and failures
            ([(1, 2)] * 6, CLUE_2_1),
            # interior symbols, which a bound cuts only with the symbols beyond them
            ([(1, 3)] * 4, NO_REPEAT_LAST_3),
            # values out of the alphabet
            ([(0, 3)] * 3, AT_LEAST_ONE_2),
        ],
    )
    def test_explanations_against_brute_force(self, root: list[tuple[int, int]], parameters: list[int]) -> None:
        q_nb, s_nb, q0 = parameters[:3]
        d = parameters[3 : 3 + q_nb * s_nb]
        accept = parameters[3 + q_nb * s_nb :]

        def is_solution(point: tuple[int, ...]) -> bool:
            return all(1 <= v <= s_nb for v in point) and _accepts(point, q_nb, s_nb, d, q0, accept)

        self.assert_explanations_against_brute_force(compute_domains_regular, root, parameters, is_solution)

    @pytest.mark.parametrize(
        "root,parameters",
        [
            ([(1, 2)] * 6, CLUE_2_1),
            ([(1, 3)] * 4, NO_REPEAT_LAST_3),
            ([(0, 3)] * 3, AT_LEAST_ONE_2),
        ],
    )
    def test_explain_never_falls_back(self, root: list[tuple[int, int]], parameters: list[int]) -> None:
        # the naive explanation is sound, so the brute-force test cannot see a missed cut; a correct failure explanation
        # can have 2n rows, so compare the rows, not the count
        n = len(root)
        parameters_arr = np.array(parameters, dtype=np.int32)
        out = np.zeros((2 * n, 3), dtype=np.int32)
        naive_out = np.zeros((2 * n, 3), dtype=np.int32)

        def is_naive(box: NDArray, var_idx: int, side: int, value: int) -> bool:
            row_nb = explain_regular(box, parameters_arr, var_idx, side, value, out)
            naive_nb = explain_naive(box, parameters_arr, var_idx, side, value, naive_out)
            return row_nb == naive_nb and np.array_equal(out[:row_nb], naive_out[:naive_nb])

        intervals = [
            [(lo, hi) for lo in range(root_lo, root_hi + 1) for hi in range(lo, root_hi + 1)]
            for root_lo, root_hi in root
        ]
        for sub_box in itertools.product(*intervals):
            before = np.array(sub_box, dtype=np.int32)
            domains = before.copy()
            state = np.zeros(sum(get_state_regular(n, parameters)), dtype=np.int32)
            if compute_domains_regular(domains, parameters_arr, state) == PROP_INCONSISTENCY:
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
        "domains,parameters,literal,expected_rows",
        [
            # the block starts at x0, thus x4 is white: the dead states go back to x0, and the free cells cut nothing
            ([(2, 2)] + [(1, 2)] * 5, CLUE_3, (4, DOMAIN_MAX, 1), [(0, DOMAIN_MIN, 2)]),
            # a failure: the block of 3 does not fit between two white cells
            ([(1, 1), (1, 2), (1, 2), (1, 1)], CLUE_3, (-1, DOMAIN_MIN, 0), [(0, DOMAIN_MAX, 1), (3, DOMAIN_MAX, 1)]),
            # a failure where the shortest accepted word has n symbols: the bounds cut it, not the length
            ([(1, 1), (1, 2), (1, 2)], CLUE_3, (-1, DOMAIN_MIN, 0), [(0, DOMAIN_MAX, 1)]),
            # a weaker literal than the bound: x0 >= 2 is enough to force x1 = 3
            ([(3, 3), (1, 3)], FIRST_1_OR_SECOND_3, (1, DOMAIN_MIN, 3), [(0, DOMAIN_MIN, 2)]),
            # the own bound, made weaker: only the symbol 1 is accepted below 3
            ([(2, 3)], ONE_OR_THREE, (0, DOMAIN_MIN, 3), [(0, DOMAIN_MIN, 2)]),
            # out of the alphabet: the constraint alone gives x0 >= 1
            ([(0, 2), (1, 2)], AT_LEAST_ONE_2, (0, DOMAIN_MIN, 1), []),
        ],
    )
    def test_explain(
        self,
        domains: list[tuple[int, int]],
        parameters: list[int],
        literal: tuple[int, int, int],
        expected_rows: list[tuple[int, int, int]],
    ) -> None:
        self.assert_explain(compute_domains_regular, domains, parameters, literal, expected_rows)

    @pytest.mark.parametrize(
        "parameters,domains,vacuous",
        [
            (ALL_ACCEPTING, [(1, 2)] * 3, True),  # rejects nothing and every domain is inside the alphabet
            ([2, 2, 1, 1, 2, 2, 1, 1, 1], [(1, 2)] * 3, True),  # two states, total, both accepting
            (ALL_ACCEPTING, [(0, 3)] * 3, False),  # the propagator still trims to the alphabet
            (ALL_ACCEPTING, [(0, 2)] * 3, False),  # a single value below the alphabet is enough
            ([1, 2, 1, 1, 0, 1], [(1, 2)] * 3, False),  # a missing transition rejects that symbol
            ([1, 2, 1, 1, 1, 0], [(1, 2)] * 3, False),  # the only state does not accept
        ],
    )
    def test_regular_vacuity(self, parameters: list[int], domains: list[tuple[int, int]], vacuous: bool) -> None:
        """
        An automaton that rejects nothing is vacuous only when the domains are in its alphabet.

        The propagator keeps each variable in 1..S, so it still filters a wider domain.
        """
        assert is_vacuous_regular(len(domains), parameters, domains) is vacuous
        problem = Problem(list(domains))
        problem.add_propagator(ALG_REGULAR, range(len(domains)), parameters)
        assert problem.propagator_nb == (0 if vacuous else 1)

    @pytest.mark.parametrize(
        "parameters,domains",
        [
            (ALL_ACCEPTING, [(1, 2)] * 3),
            ([2, 2, 1, 1, 2, 2, 1, 1, 1], [(1, 2)] * 3),
        ],
    )
    def test_dropping_a_vacuous_regular_preserves_the_solutions(
        self, parameters: list[int], domains: list[tuple[int, int]]
    ) -> None:
        dropped = Problem(list(domains))
        dropped.add_propagator(ALG_REGULAR, range(len(domains)), parameters)
        assert dropped.propagator_nb == 0
        posted = Problem(list(domains))  # bypass the check so the propagator really runs
        posted.propagators.append((list(range(len(domains))), ALG_REGULAR, list(parameters)))
        posted.propagator_nb += 1
        assert sorted(tuple(s) for s in BacktrackSolver(dropped, log_level="ERROR").find_all()) == sorted(
            tuple(s) for s in BacktrackSolver(posted, log_level="ERROR").find_all()
        )


def _pair(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a <= b else (b, a)


def _accepts(seq: tuple[int, ...], q_nb: int, s_nb: int, d: list[int], q0: int, accept: list[int]) -> bool:
    q = q0
    for v in seq:
        q = d[(q - 1) * s_nb + (v - 1)]
        if q == 0:
            return False
    return accept[q - 1] == 1


def _brute_solutions(
    doms: list[tuple[int, int]], q_nb: int, s_nb: int, d: list[int], q0: int, accept: list[int]
) -> list[list[int]]:
    solutions = []
    for seq in itertools.product(*[range(lo, hi + 1) for lo, hi in doms]):
        if _accepts(seq, q_nb, s_nb, d, q0, accept):
            solutions.append(list(seq))
    return solutions
