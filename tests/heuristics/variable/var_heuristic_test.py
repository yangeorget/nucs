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
from collections.abc import Callable, Sequence

import numpy as np

from nucs.problems.problem import Problem
from nucs.propagators.propagators import ALG_DUMMY


def call_var_heuristic(
    var_heuristic: Callable,
    domains: Sequence[tuple[int, int]],
    decision_variables: Sequence[int] | None = None,
    propagators: Sequence[Sequence[int]] = (),
    entailed: Sequence[int] | None = None,
    weights: Sequence[float] | None = None,
    activities: Sequence[float] | None = None,
    algorithms: Sequence[tuple[int, Sequence[int]]] | None = None,
    params: Sequence[Sequence[int]] = ((),),
) -> int:
    """
    Calls a variable heuristic on a network built from its description, as the solver would.

    :param var_heuristic: the variable heuristic
    :type var_heuristic: Callable
    :param domains: the domain of each variable
    :type domains: Sequence[Tuple[int, int]]
    :param decision_variables: the decision variables, defaults to all the variables
    :type decision_variables: Optional[Sequence[int]]
    :param propagators: the variables of each propagator, whose filtering is irrelevant here
    :type propagators: Sequence[Sequence[int]]
    :param entailed: whether each propagator is entailed, defaults to none
    :type entailed: Optional[Sequence[int]]
    :param weights: the failure weight of each propagator, defaults to 1
    :type weights: Optional[Sequence[float]]
    :param activities: the activity of each variable, defaults to 1
    :type activities: Optional[Sequence[float]]
    :param algorithms: the algorithm and the parameters of each propagator, defaults to a dummy propagator, which
                       watches all its variables
    :type algorithms: Optional[Sequence[Tuple[int, Sequence[int]]]]
    :param params: the parameters of the heuristic, defaults to none
    :type params: Sequence[Sequence[int]]

    :return: the variable the heuristic chooses
    :rtype: int
    """
    problem = Problem(domains)
    for idx, variables in enumerate(propagators):
        algorithm, parameters = algorithms[idx] if algorithms is not None else (ALG_DUMMY, [])
        problem.add_propagator(algorithm, variables, parameters)
    problem.init()
    propagator_nb = problem.propagator_nb
    if decision_variables is None:
        decision_variables = range(problem.domain_nb)
    propagator_weights = np.ones(propagator_nb + 2, dtype=np.float64)  # the weights, the increment and its growth
    if weights is not None:
        propagator_weights[:propagator_nb] = weights
    variable_activity = np.ones(problem.domain_nb + 2, dtype=np.float64)  # the activities, the increment and its growth
    if activities is not None:
        variable_activity[: problem.domain_nb] = activities
    return int(
        var_heuristic(
            np.array(decision_variables, dtype=np.uint32),
            problem.initial_domains,
            np.array(entailed if entailed is not None else [0] * propagator_nb, dtype=np.int32),
            problem.offsets,
            problem.propagator_variables,
            problem.triggers,
            problem.triggers_offsets,
            propagator_weights,
            variable_activity,
            np.array(params, dtype=np.int64),
        )
    )
