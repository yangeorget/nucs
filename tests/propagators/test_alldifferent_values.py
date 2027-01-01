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
from itertools import permutations, product

import numpy as np
import pytest
from numpy.typing import NDArray

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN, PROP_CONSISTENCY, PROP_INCONSISTENCY
from nucs.problems.problem import Problem
from nucs.propagators.alldifferent_values_propagator import (
    compute_domains_alldifferent_values,
    explain_alldifferent_values,
    get_state_alldifferent_values,
)
from nucs.propagators.propagators import ALG_ALLDIFFERENT_VALUES
from nucs.solvers.lcg.lcg_solver import LcgSolver
from nucs.statistics import STATS_LCG_IDX_CONFLICT_NB
from tests.propagators.propagator_test import PropagatorTest, random_bounds

FREE = (0, 1)


class TestAlldifferentValues(PropagatorTest):
    @pytest.mark.parametrize(
        "domains,parameters,consistency_result,expected_domains",
        [
            # x_0 and x_1 need 1 and 3, so x_2 loses 3, which is inside its domain
            (
                [(1, 3), (1, 3), (1, 5), *[0, FREE, 0, FREE, 0, 0], *[0, FREE, 0, FREE, 0, 0], *[0, *[FREE] * 5]],
                [0, 1, 2, 3, 4, 5],
                PROP_CONSISTENCY,
                [
                    *[[1, 3], [1, 3], [2, 5]],
                    *[[0, 0], [0, 1], [0, 0], [0, 1], [0, 0], [0, 0]],
                    *[[0, 0], [0, 1], [0, 0], [0, 1], [0, 0], [0, 0]],
                    *[[0, 0], [0, 0], [0, 1], [0, 0], [0, 1], [0, 1]],
                ],
            ),
            # nothing to remove
            ([(0, 2), (0, 2), *[FREE] * 6], [0, 1, 2], PROP_CONSISTENCY, [[0, 2], [0, 2], *[[0, 1]] * 6]),
            # an entry at 1 fixes its variable, and the other one takes the value that is left
            (
                [(0, 1), (0, 1), 1, *[FREE] * 3],
                [0, 1],
                PROP_CONSISTENCY,
                [[0, 0], [1, 1], *[[1, 1], [0, 0]], *[[0, 0], [1, 1]]],
            ),
            # the bounds of x_0 remove values, and the entries at 0 move the bounds of x_1
            (
                [(2, 3), (0, 9), *[FREE] * 4, 0, *[FREE] * 2, 0],
                [1, 2, 3, 4],
                PROP_CONSISTENCY,
                [[2, 3], [2, 3], *[[0, 0], [0, 1], [0, 1], [0, 0]], *[[0, 0], [0, 1], [0, 1], [0, 0]]],
            ),
            # three variables with two values together
            ([(1, 3)] * 3 + [FREE, 0, FREE] * 3, [1, 2, 3], PROP_INCONSISTENCY, None),
            # two entries at 1 for the same variable
            ([(1, 2), 1, 1], [1, 2], PROP_INCONSISTENCY, None),
            # an entry at 1 on a value outside the bounds
            ([(2, 2), 1, FREE], [1, 2], PROP_INCONSISTENCY, None),
            # no value left
            ([(1, 2), 0, 0], [1, 2], PROP_INCONSISTENCY, None),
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
            compute_domains_alldifferent_values, domains, parameters, consistency_result, expected_domains
        )

    def test_soundness_and_consistency_against_brute_force(self) -> None:
        rng = random.Random(20270101)
        for _ in range(60):
            values = sorted(rng.sample(range(-1, 4), 3))
            bounds = random_bounds(rng, 2, -1, 3) + [rng.choice([FREE, FREE, FREE, (0, 0), (1, 1)]) for _ in range(6)]

            def is_solution(point: tuple[int, ...], values: list[int] = values) -> bool:
                return (
                    point[0] != point[1]
                    and set(point[:2]) <= set(values)
                    and list(point) == solution_of(point[:2], values)
                )

            arguments = compute_domains_alldifferent_values, bounds, values, is_solution
            self.assert_sound_against_brute_force(*arguments)
            self.assert_bounds_consistent_against_brute_force(*arguments)

    def test_domain_consistency_and_explanations(self) -> None:
        # larger cases than the brute force of the boxes permits: the solutions are the tuples of different values
        rng = random.Random(20270102)
        for _ in range(400):
            values = sorted(rng.sample(range(-3, 6), rng.randint(2, 5)))
            variable_nb = rng.randint(1, len(values))
            domains = random_domains(rng, variable_nb, values)
            solutions = np.array(
                [solution_of(xs, values) for xs in product(values, repeat=variable_nb) if len(set(xs)) == len(xs)]
            )
            inside = solutions[is_inside(solutions, domains)]
            narrowed = domains.copy()
            status = compute_domains_alldifferent_values(
                narrowed, np.array(values, dtype=np.int32), new_state(domains, values)
            )
            assert status == (PROP_CONSISTENCY if len(inside) else PROP_INCONSISTENCY), f"{domains.tolist()} {values}"
            if status == PROP_INCONSISTENCY:
                assert not is_inside(solutions, explanation_box(domains, values, (-1, DOMAIN_MIN, 0))).any()
                continue
            hull = np.stack([inside.min(axis=0), inside.max(axis=0)], axis=1)
            assert narrowed.tolist() == hull.tolist(), f"{domains.tolist()} {values}"
            for variable, side in np.argwhere(narrowed != domains).tolist():
                value = int(narrowed[variable, side])
                let_in = solutions[is_inside(solutions, explanation_box(domains, values, (variable, side, value)))]
                holds = let_in[:, variable] >= value if side == DOMAIN_MIN else let_in[:, variable] <= value
                assert holds.all(), f"{domains.tolist()} {values} {variable} {side}"

    @pytest.mark.parametrize("variable_nb", [31, 32, 33, 64])
    def test_many_variables(self, variable_nb: int) -> None:
        # the last variable reaches the others through a chain that crosses the words of 32 bits: x_i is i or i + 1
        values = list(range(variable_nb + 1))
        domains = np.array(
            [(i, i + 1) for i in range(variable_nb)] + [FREE] * (variable_nb * len(values)), dtype=np.int32
        )
        parameters, state = np.array(values, dtype=np.int32), new_state(domains, values)
        assert compute_domains_alldifferent_values(domains, parameters, state) == PROP_CONSISTENCY
        assert domains[:variable_nb].tolist() == [[i, i + 1] for i in range(variable_nb)]
        # the last value is taken, so each variable has only its first value
        domains[variable_nb - 1, DOMAIN_MAX] = variable_nb - 1
        assert compute_domains_alldifferent_values(domains, parameters, state) == PROP_CONSISTENCY
        assert domains[:variable_nb].tolist() == [[i, i] for i in range(variable_nb)]

    @pytest.mark.parametrize(
        "domains,literal,expected_rows",
        [
            # x_0 and x_1 need 1 and 3, so x_2 is not 3: the entries at 0 of x_0 and x_1, not their bounds
            (
                [(1, 3), (1, 3), (1, 4), *[FREE, 0, FREE, 0], *[FREE, 0, FREE, 0], *[FREE] * 4],
                (13, DOMAIN_MAX, 0),
                [(4, DOMAIN_MAX, 0), (6, DOMAIN_MAX, 0), (8, DOMAIN_MAX, 0), (10, DOMAIN_MAX, 0)],
            ),
            # the same with entries that are not at 0 yet: a bound for the value 4
            (
                [(1, 3), (1, 3), (1, 4), *[FREE, 0, FREE, FREE], *[FREE, 0, FREE, FREE], *[FREE] * 4],
                (13, DOMAIN_MAX, 0),
                [(4, DOMAIN_MAX, 0), (0, DOMAIN_MAX, 3), (8, DOMAIN_MAX, 0), (1, DOMAIN_MAX, 3)],
            ),
            # x_2 is not 1 because x_0 is 1: only the entry at 1
            (
                [(1, 4), (1, 4), (1, 4), *[(1, 1), FREE, FREE, FREE], *[FREE] * 8],
                (11, DOMAIN_MAX, 0),
                [(3, DOMAIN_MIN, 1)],
            ),
            # the three variables have two values together
            (
                [(1, 3), (1, 3), (1, 3), *[FREE, 0, FREE, 0] * 3],
                (-1, DOMAIN_MIN, 0),
                [(first + v, DOMAIN_MAX, 0) for first in (3, 7, 11) for v in (1, 3)],
            ),
            # two entries at 1 for x_0
            ([(1, 4), *[(1, 1), FREE, (1, 1), FREE]], (-1, DOMAIN_MIN, 0), [(1, DOMAIN_MIN, 1), (3, DOMAIN_MIN, 1)]),
            # an entry at 1 on a value outside the bounds
            ([(2, 4), *[(1, 1), FREE, FREE, FREE]], (-1, DOMAIN_MIN, 0), [(1, DOMAIN_MIN, 1), (0, DOMAIN_MIN, 2)]),
        ],
    )
    def test_explain(
        self,
        domains: list[int | tuple[int, int]],
        literal: tuple[int, int, int],
        expected_rows: list[tuple[int, int, int]],
    ) -> None:
        bounds = [(domain, domain) if isinstance(domain, int) else domain for domain in domains]
        self.assert_explain(compute_domains_alldifferent_values, bounds, [1, 2, 3, 4], literal, expected_rows)

    def test_self_inverse_with_learned_clauses(self) -> None:
        # x_i = j and x_j = i have the same 0/1 variable, so the copies of a variable can disagree when the filter itself
        # does not fail. The explanation of this failure was empty, and LcgSolver then stopped with solutions left
        rng = random.Random(20270103)
        conflict_nb = 0
        for _ in range(40):
            size = rng.randint(4, 5)
            pairs = [(i, j) for i in range(size) for j in range(i, size)]
            entries = {pair: size + k for k, pair in enumerate(pairs)}
            allowed = {pair for pair in pairs if rng.random() < 0.6}
            problem = Problem([(0, size - 1)] * size + [FREE if pair in allowed else (0, 0) for pair in pairs])
            columns = [entries[min(i, j), max(i, j)] for i in range(size) for j in range(size)]
            problem.add_propagator(ALG_ALLDIFFERENT_VALUES, [*range(size), *columns], range(size))
            solver = LcgSolver(problem, debug=True)
            found = sorted(solution.tolist()[:size] for solution in solver.find_all())
            expected = [
                list(xs)
                for xs in permutations(range(size))
                if all(xs[x] == i and (min(i, x), max(i, x)) in allowed for i, x in enumerate(xs))
            ]
            assert found == expected, f"{size} {sorted(allowed)}"
            conflict_nb += int(solver.lcg_statistics[STATS_LCG_IDX_CONFLICT_NB])
        assert conflict_nb > 20

    def test_get_state_wrong_number_of_variables(self) -> None:
        with pytest.raises(ValueError, match="7 variables and 2 values do not agree"):
            get_state_alldifferent_values(7, [1, 2])


def solution_of(xs: tuple[int, ...], values: list[int]) -> list[int]:
    return [*xs, *(int(x == value) for x in xs for value in values)]


def random_domains(rng: random.Random, variable_nb: int, values: list[int]) -> NDArray:
    density = rng.choice([0.4, 0.7, 0.9, 1])
    entries = [
        rng.choice([FREE] * 20 + [(1, 1)]) if rng.random() < density else (0, 0)
        for _ in range(variable_nb * len(values))
    ]
    wide = [(values[0] - 1, values[-1] + 1)] * variable_nb
    return np.array((wide if rng.random() < 0.5 else random_bounds(rng, variable_nb, -3, 5)) + entries, dtype=np.int32)


def new_state(domains: NDArray, values: list[int]) -> NDArray:
    return np.zeros(sum(get_state_alldifferent_values(len(domains), values)), dtype=np.int32)


def is_inside(solutions: NDArray, box: NDArray) -> NDArray:
    return ((solutions >= box[:, DOMAIN_MIN]) & (solutions <= box[:, DOMAIN_MAX])).all(axis=1)


def explanation_box(domains: NDArray, values: list[int], literal: tuple[int, int, int]) -> NDArray:
    """
    Returns the box of the literals of an explanation, and checks that they are true in the domains.
    """
    out = np.zeros((2 * len(domains), 3), dtype=np.int32)
    row_nb = explain_alldifferent_values(domains, np.array(values, dtype=np.int32), *literal, out)
    box = np.array([(-100, 100)] * len(domains))
    for variable, side, value in out[:row_nb].tolist():
        assert domains[variable, side] >= value if side == DOMAIN_MIN else domains[variable, side] <= value
        box[variable, side] = value
    return box
