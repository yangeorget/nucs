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
from collections.abc import Sequence

import pytest

from nucs.constants import LOG_LEVEL_ERROR
from nucs.heuristics.heuristics import (
    DOM_HEURISTIC_MAX_VALUE,
    DOM_HEURISTIC_MIN_COST,
    DOM_HEURISTIC_MIN_VALUE,
    VAR_HEURISTIC_CRITICAL_RESOURCE,
    VAR_HEURISTIC_FIRST_NOT_INSTANTIATED,
    VAR_HEURISTIC_MAX_REGRET,
    VAR_HEURISTIC_SMALLEST_DOMAIN,
)
from nucs.problems.problem import Problem
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver
from nucs.solvers.lcg.lcg_solver import LcgSolver
from nucs.solvers.searches import Search, flatten_searches, format_variables


class TestSearches:
    @pytest.mark.parametrize("solver_class", [BacktrackSolver, LcgSolver])
    @pytest.mark.parametrize("searches", [[], ()])
    def test_a_solver_refuses_empty_searches(
        self, solver_class: type[BacktrackSolver] | type[LcgSolver], searches: Sequence[Search]
    ) -> None:
        with pytest.raises(ValueError, match="searches.*at least one search"):
            solver_class(Problem([(0, 1)]), searches=searches)

    def test_flatten_searches(self) -> None:
        """Each search is one part of every flat array, and a variable belongs to the first search that lists it."""
        searches = [
            Search([2, 0], VAR_HEURISTIC_SMALLEST_DOMAIN, [[1, 2]], DOM_HEURISTIC_MIN_VALUE, [[]]),
            Search([0, 1], VAR_HEURISTIC_FIRST_NOT_INSTANTIATED, [[]], DOM_HEURISTIC_MAX_VALUE, [[3], [4]]),
        ]
        flat = flatten_searches(searches, 4)
        assert flat.decision_variables.tolist() == [2, 0, 0, 1]
        assert flat.decision_variables_offsets.tolist() == [0, 2, 4]
        assert flat.decision_variables_per_search() == [[2, 0], [0, 1]]
        assert flat.searches_as_printable() == [
            (
                "search 1 on variables 2, 0, variable heuristic SMALLEST_DOMAIN with 1x2 parameters "
                "and domain heuristic MIN_VALUE"
            ),
            (
                "search 2 on variables 0..1, variable heuristic FIRST_NOT_INSTANTIATED "
                "and domain heuristic MAX_VALUE with 2x1 parameters"
            ),
        ]
        assert str(flat) == "; ".join(flat.searches_as_printable())
        assert flat.var_heuristics == [VAR_HEURISTIC_SMALLEST_DOMAIN, VAR_HEURISTIC_FIRST_NOT_INSTANTIATED]
        assert flat.var_heuristic_params.tolist() == [1, 2]
        assert flat.var_heuristic_params_offsets.tolist() == [0, 2, 2]
        assert flat.var_heuristic_params_shapes.tolist() == [[1, 2], [1, 0]]
        assert flat.dom_heuristics == [DOM_HEURISTIC_MIN_VALUE, DOM_HEURISTIC_MAX_VALUE]
        assert flat.dom_heuristic_params.tolist() == [3, 4]
        assert flat.dom_heuristic_params_offsets.tolist() == [0, 0, 2]
        assert flat.dom_heuristic_params_shapes.tolist() == [[1, 0], [2, 1]]
        # 0 is listed by both searches and belongs to the first; 3 is listed by none
        assert flat.variable_searches.tolist() == [0, 1, 0, -1]

    def test_flatten_searches_without_decision_variables_branches_on_all(self) -> None:
        flat = flatten_searches([Search()], 3)
        assert flat.decision_variables.tolist() == [0, 1, 2]
        assert flat.decision_variables_offsets.tolist() == [0, 3]
        assert flat.variable_searches.tolist() == [0, 0, 0]

    @pytest.mark.parametrize(
        "search,message",
        [
            # the domains are 0..2, 1..3 and 7 (bound): the costs need the rows 0..1 and the columns 0..3
            (Search(var_heuristic=VAR_HEURISTIC_MAX_REGRET), "MAX_REGRET of search 2 needs at least 2x4 .* 1x0"),
            (Search(var_heuristic=VAR_HEURISTIC_MAX_REGRET, var_heuristic_params=[[1] * 4]), "2x4 .* 1x4"),
            (Search(var_heuristic=VAR_HEURISTIC_MAX_REGRET, var_heuristic_params=[[1] * 3] * 2), "2x4 .* 2x3"),
            (Search(var_heuristic=VAR_HEURISTIC_MAX_REGRET, var_heuristic_params=[[1] * 4] * 2), None),
            (Search([0], VAR_HEURISTIC_MAX_REGRET, [[1] * 3]), None),  # the decision variables only
            (Search([2], VAR_HEURISTIC_MAX_REGRET), None),  # nothing to choose
            (Search([3], VAR_HEURISTIC_MAX_REGRET, [[1] * 4] * 4), "MAX_REGRET .* negative values"),
            (Search(dom_heuristic=DOM_HEURISTIC_MIN_COST), "domain heuristic MIN_COST of search 2 needs at least 2x4"),
            (Search(dom_heuristic=DOM_HEURISTIC_MIN_COST, dom_heuristic_params=[[1] * 4] * 2), None),
            # a resource and a duration, also for the bound variables: they are a part of the load
            (Search(var_heuristic=VAR_HEURISTIC_CRITICAL_RESOURCE, var_heuristic_params=[[0, 1]] * 2), "3x2 .* 2x2"),
            (Search(var_heuristic=VAR_HEURISTIC_CRITICAL_RESOURCE, var_heuristic_params=[[0]] * 3), "3x2 .* 3x1"),
            (Search(var_heuristic=VAR_HEURISTIC_CRITICAL_RESOURCE, var_heuristic_params=[[0, 1]] * 3), None),
        ],
    )
    def test_a_solver_refuses_parameters_that_are_too_small(self, search: Search, message: str | None) -> None:
        domains = [(0, 2), (1, 3), (7, 7)] + ([(-1, 1)] if search.decision_variables == [3] else [])
        searches = [Search([0]), search, Search()]  # the last one takes the variables that the case leaves out
        if message is None:
            solver = BacktrackSolver(Problem(domains), searches=searches, log_level=LOG_LEVEL_ERROR)
            assert next(solver.solve(), None) is not None
        else:
            with pytest.raises(ValueError, match=message):
                BacktrackSolver(Problem(domains), searches=searches, log_level=LOG_LEVEL_ERROR)

    @pytest.mark.parametrize(
        "variables,expected",
        [
            ([0, 1, 2, 3], "0..3"),
            # a run stops where the next variable is not the next integer, including on a step down
            ([0, 1, 5, 7, 8, 6], "0..1, 5, 7..8, 6"),
            ([4], "4"),
            ([], "none"),
        ],
    )
    def test_format_variables(self, variables: list[int], expected: str) -> None:
        assert format_variables(variables) == expected

    def test_searches_as_printable_falls_back_to_the_index_of_an_unnamed_heuristic(self) -> None:
        # a name registered twice keeps only its last index: the first one has no name left
        flat = flatten_searches([Search([0], 999, [[]], 998, [[]])], 1)
        assert flat.searches_as_printable() == [
            "search 1 on variables 0, variable heuristic 999 and domain heuristic 998"
        ]
