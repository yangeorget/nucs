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

from nucs.heuristics.heuristics import (
    VAR_HEURISTIC_CRITICAL_RESOURCE,
    VAR_HEURISTIC_FCTS,
    VAR_HEURISTIC_IGNORES_BOUND,
    VAR_HEURISTICS,
    register_var_heuristic,
)
from nucs.heuristics.variable.critical_resource_var_heuristic import critical_resource_var_heuristic
from nucs.heuristics.variable.first_not_instantiated_var_heuristic import first_not_instantiated_var_heuristic
from tests.heuristics.variable.var_heuristic_test import call_var_heuristic


class TestIgnoresBound:
    @pytest.mark.parametrize("name", [name for name, idx in VAR_HEURISTICS.items() if VAR_HEURISTIC_IGNORES_BOUND[idx]])
    def test_a_heuristic_that_ignores_the_bound_variables_makes_the_same_choice_without_them(self, name: str) -> None:
        var_heuristic = VAR_HEURISTIC_FCTS[VAR_HEURISTICS[name]]
        rng = random.Random(20261226)
        for _ in range(60):
            domains = [(lo, lo + rng.choice([0, 0, 1, 2, 3])) for lo in (rng.randint(0, 3) for _ in range(6))]
            decision_variables = rng.sample(range(6), 5)
            propagators = [rng.sample(range(6), 2) for _ in range(4)]
            entailed = [rng.randint(0, 1) for _ in range(4)]
            weights = [rng.randint(1, 3) for _ in range(4)]
            activities = [rng.randint(1, 3) for _ in range(6)]
            params = [[rng.randint(1, 9) for _ in range(7)] for _ in range(6)]  # a cost for each value of max_regret

            def choose(
                variables: list[int],
                domains: list[tuple[int, int]] = domains,
                propagators: list[list[int]] = propagators,
                entailed: list[int] = entailed,
                weights: list[int] = weights,
                activities: list[int] = activities,
                params: list[list[int]] = params,
            ) -> int:
                return call_var_heuristic(
                    var_heuristic, domains, variables, propagators, entailed, weights, activities, params=params
                )

            unbound = [variable for variable in decision_variables if domains[variable][0] < domains[variable][1]]
            expected = choose(decision_variables)
            assert choose(unbound) == expected, (domains, decision_variables)
            assert (expected == -1) == (not unbound), (domains, decision_variables)

    def test_critical_resource_reads_the_bound_variables(self) -> None:
        # the tasks 0 and 1 are on resource 0, the tasks 2 and 3 on resource 1; task 0 is bound and fills resource 0
        domains, params = [(0, 0), (0, 5), (0, 4), (0, 4)], [[0, 9], [0, 1], [1, 1], [1, 1]]
        assert call_var_heuristic(critical_resource_var_heuristic, domains, params=params) == 1
        assert call_var_heuristic(critical_resource_var_heuristic, domains, [1, 2, 3], params=params) == 2
        assert not VAR_HEURISTIC_IGNORES_BOUND[VAR_HEURISTIC_CRITICAL_RESOURCE]

    def test_a_custom_heuristic_gets_all_the_variables_by_default(self) -> None:
        assert not VAR_HEURISTIC_IGNORES_BOUND[register_var_heuristic(first_not_instantiated_var_heuristic, "CUSTOM")]
