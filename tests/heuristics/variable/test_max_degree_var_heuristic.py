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
from collections.abc import Sequence

import pytest

from nucs.heuristics.variable.max_degree_var_heuristic import max_degree_var_heuristic
from nucs.propagators.propagators import ALG_DUMMY, ALG_LINEAR_LEQ_C
from tests.heuristics.variable.var_heuristic_test import call_var_heuristic


class TestMaxDegreeVarHeuristic:
    @pytest.mark.parametrize(
        "domains,propagators,entailed,decision_variables,expected",
        [
            # degrees 1, 2 and 1
            ([(0, 3), (0, 3), (0, 3)], [[0, 1], [1, 2]], None, None, 1),
            # the domain size is not read: x1 has the largest domain and the smallest degree
            ([(0, 1), (0, 9), (0, 1)], [[0, 2], [0, 2], [1, 2]], None, None, 2),
            # a tie goes to the first variable in decision order
            ([(0, 3), (0, 3), (0, 3)], [[0, 1], [1, 2], [0, 2]], None, None, 0),
            ([(0, 3), (0, 3), (0, 3)], [[0, 1], [1, 2], [0, 2]], None, [2, 0, 1], 2),
            # an entailed propagator does not count: x1 has degree 1, x0 and x2 have degree 1, x0 is first
            ([(0, 3), (0, 3), (0, 3)], [[0, 1], [1, 2]], [0, 1], None, 0),
            # a bound variable is never chosen, even with the largest degree
            ([(0, 3), (5, 5), (0, 3)], [[0, 1], [1, 2]], None, None, 0),
            # a propagator that lists a variable twice counts once: x0 has degree 1, x1 has degree 2 (a count of 2 for
            # x0 would tie, and x0 would win as the first)
            ([(0, 3), (0, 3)], [[0, 0], [1], [1]], None, None, 1),
            # a variable with no propagator is chosen when it is the only unbound one
            ([(0, 3), (4, 4)], [[1]], None, None, 0),
            # all the variables are bound
            ([(3, 3), (7, 7)], [[0, 1]], None, None, -1),
        ],
    )
    def test_selects_the_largest_degree(
        self,
        domains: list[tuple[int, int]],
        propagators: list[list[int]],
        entailed: list[int] | None,
        decision_variables: list[int] | None,
        expected: int,
    ) -> None:
        chosen = call_var_heuristic(
            max_degree_var_heuristic, domains, decision_variables, propagators=propagators, entailed=entailed
        )
        assert chosen == expected

    def test_ignores_a_propagator_that_does_not_watch_the_variable(self) -> None:
        # 0 * x0 + x1 <= 5 does not wake on x0: x0 has degree 1, x1 has degree 2
        domains: Sequence[tuple[int, int]] = [(0, 5), (0, 5), (0, 5)]
        algorithms = [(ALG_LINEAR_LEQ_C, [0, 1, 5]), (ALG_DUMMY, []), (ALG_DUMMY, [])]
        propagators = [[0, 1], [0, 2], [1, 2]]
        assert call_var_heuristic(max_degree_var_heuristic, domains, propagators=propagators) == 0
        assert (
            call_var_heuristic(max_degree_var_heuristic, domains, propagators=propagators, algorithms=algorithms) == 1
        )
