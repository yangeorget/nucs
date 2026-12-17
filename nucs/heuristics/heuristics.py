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
from collections.abc import Callable

from numba import float64, int32, int64, types, uint32

from nucs.heuristics.domain.max_value_dom_heuristic import max_value_dom_heuristic
from nucs.heuristics.domain.mid_value_dom_heuristic import mid_value_dom_heuristic
from nucs.heuristics.domain.min_cost_dom_heuristic import min_cost_dom_heuristic
from nucs.heuristics.domain.min_value_dom_heuristic import min_value_dom_heuristic
from nucs.heuristics.domain.random_value_dom_heuristic import random_value_dom_heuristic
from nucs.heuristics.domain.saved_value_dom_heuristic import saved_value_dom_heuristic
from nucs.heuristics.domain.split_high_dom_heuristic import split_high_dom_heuristic
from nucs.heuristics.domain.split_low_dom_heuristic import split_low_dom_heuristic
from nucs.heuristics.variable.activity_var_heuristic import activity_var_heuristic
from nucs.heuristics.variable.critical_resource_var_heuristic import critical_resource_var_heuristic
from nucs.heuristics.variable.dom_wdeg_var_heuristic import dom_wdeg_var_heuristic
from nucs.heuristics.variable.first_not_instantiated_var_heuristic import first_not_instantiated_var_heuristic
from nucs.heuristics.variable.greatest_domain_var_heuristic import greatest_domain_var_heuristic
from nucs.heuristics.variable.largest_maximal_value_var_heuristic import largest_maximal_value_var_heuristic
from nucs.heuristics.variable.max_degree_var_heuristic import max_degree_var_heuristic
from nucs.heuristics.variable.max_regret_var_heuristic import max_regret_var_heuristic
from nucs.heuristics.variable.min_earliest_start_var_heuristic import min_earliest_start_var_heuristic
from nucs.heuristics.variable.smallest_domain_max_degree_var_heuristic import smallest_domain_max_degree_var_heuristic
from nucs.heuristics.variable.smallest_domain_var_heuristic import smallest_domain_var_heuristic
from nucs.heuristics.variable.smallest_minimal_value_var_heuristic import smallest_minimal_value_var_heuristic

VAR_HEURISTIC_FCTS: list[Callable] = []
DOM_HEURISTIC_FCTS: list[Callable] = []
VAR_HEURISTICS: dict[str, int] = {}  # heuristic name to index, for name-based selection (eg from the CLI)
DOM_HEURISTICS: dict[str, int] = {}  # heuristic name to index, for name-based selection (eg from the CLI)

# A domain heuristic is a pure decision function: it reads the current domains and returns where to split
# them, as (kind, value). It mutates nothing -- the solver applies the decision. It also gets the saved value of
# each variable (SAVED_VALUE_NONE when there is none), which only the saved-value heuristic reads.
#
# The pair is int32, and that matters. A heuristic is declared @njit(cache=True) with no signature and
# compiled for this one later, by _get_wrapper_address, so how the pair crosses back is an ABI question.
# Declared as a UniTuple(int64, 2) it is silently wrong: Numba infers `return DECISION_LE,
# domains[variable, DOMAIN_MIN]` as the heterogeneous Tuple(int64, int32), and the wrapper *zero-extends* the
# int32, so a split value of -5 arrives as 4294967291. Nothing widens at an int32 pair -- the kind
# narrows from a 0/1/2 constant, losslessly, and the value is already int32 -- so the natural expression
# is correct without the author casting anything. Verified down to INT32_MIN.
SIGN_DOM_HEURISTIC = types.UniTuple(int32, 2)(
    int32[:, ::1],  # domains
    int64,  # variable
    int64[::1],  # saved_values
    int64[:, :],  # dom_heuristic_params
)

# A variable heuristic sees the constraint network as well as the domains -- which propagators are entailed, the
# variables of each propagator, the propagators that watch each variable (the trigger table, see watchers) --, the
# failure weight of each propagator, and the activity of each variable, which only the conflicts of LcgSolver raise.
# Most heuristics read only the domains; the degree heuristics read the network, the dom/wdeg heuristic reads the
# network and the weights, and the activity heuristic reads the activities.
SIGN_VAR_HEURISTIC = int64(
    uint32[::1],  # decision_variables
    int32[:, ::1],  # domains
    int32[::1],  # entailed
    uint32[:, ::1],  # offsets
    uint32[::1],  # propagator_variables
    int32[::1],  # triggers
    int32[::1],  # triggers_offsets
    float64[::1],  # propagator_weights
    float64[::1],  # variable_activity
    int64[:, :],  # var_heuristic_params
)


def register_var_heuristic(var_heuristic_fct: Callable, name: str | None = None) -> int:
    """
    Registers a variable heuristic by adding it function to the corresponding list of functions.

    :param var_heuristic_fct: a function that implements the variable heuristic
    :type var_heuristic_fct: Callable
    :param name: the name of the heuristic, defaults to the function name without its _var_heuristic suffix, uppercased
    :type name: Optional[str]

    :return: the index of the variable heuristic
    :rtype: int
    """
    VAR_HEURISTIC_FCTS.append(var_heuristic_fct)
    if name is None:
        name = var_heuristic_fct.__name__.removesuffix("_var_heuristic").upper()
    VAR_HEURISTICS[name] = len(VAR_HEURISTIC_FCTS) - 1
    return len(VAR_HEURISTIC_FCTS) - 1


def register_dom_heuristic(dom_heuristic_fct: Callable, name: str | None = None) -> int:
    """
    Registers a domain heuristic by adding it function to the corresponding list of functions.

    :param dom_heuristic_fct: a function that implements the domain heuristic
    :type dom_heuristic_fct: Callable
    :param name: the name of the heuristic, defaults to the function name without its _dom_heuristic suffix, uppercased
    :type name: Optional[str]

    :return: the index of the domain heuristic
    :rtype: int
    """
    DOM_HEURISTIC_FCTS.append(dom_heuristic_fct)
    if name is None:
        name = dom_heuristic_fct.__name__.removesuffix("_dom_heuristic").upper()
    DOM_HEURISTICS[name] = len(DOM_HEURISTIC_FCTS) - 1
    return len(DOM_HEURISTIC_FCTS) - 1


def get_var_heuristic_name(var_heuristic: int) -> str:
    """
    Returns the name of a variable heuristic, as the CLI selects it.

    :param var_heuristic: the index of the variable heuristic
    :type var_heuristic: int

    :return: the name of the heuristic, or its index when no name refers to it
    :rtype: str
    """
    return next((name for name, idx in VAR_HEURISTICS.items() if idx == var_heuristic), str(var_heuristic))


def get_dom_heuristic_name(dom_heuristic: int) -> str:
    """
    Returns the name of a domain heuristic, as the CLI selects it.

    :param dom_heuristic: the index of the domain heuristic
    :type dom_heuristic: int

    :return: the name of the heuristic, or its index when no name refers to it
    :rtype: str
    """
    return next((name for name, idx in DOM_HEURISTICS.items() if idx == dom_heuristic), str(dom_heuristic))


VAR_HEURISTIC_ACTIVITY = register_var_heuristic(activity_var_heuristic)
VAR_HEURISTIC_CRITICAL_RESOURCE = register_var_heuristic(critical_resource_var_heuristic)
VAR_HEURISTIC_DOM_WDEG = register_var_heuristic(dom_wdeg_var_heuristic)
VAR_HEURISTIC_FIRST_NOT_INSTANTIATED = register_var_heuristic(first_not_instantiated_var_heuristic)
VAR_HEURISTIC_GREATEST_DOMAIN = register_var_heuristic(greatest_domain_var_heuristic)
VAR_HEURISTIC_LARGEST_MAXIMAL_VALUE = register_var_heuristic(largest_maximal_value_var_heuristic)
VAR_HEURISTIC_MAX_DEGREE = register_var_heuristic(max_degree_var_heuristic)
VAR_HEURISTIC_MAX_REGRET = register_var_heuristic(max_regret_var_heuristic)
VAR_HEURISTIC_MIN_EARLIEST_START = register_var_heuristic(min_earliest_start_var_heuristic)
VAR_HEURISTIC_SMALLEST_DOMAIN = register_var_heuristic(smallest_domain_var_heuristic)
VAR_HEURISTIC_SMALLEST_DOMAIN_MAX_DEGREE = register_var_heuristic(smallest_domain_max_degree_var_heuristic)
VAR_HEURISTIC_SMALLEST_MINIMAL_VALUE = register_var_heuristic(smallest_minimal_value_var_heuristic)

DOM_HEURISTIC_MAX_VALUE = register_dom_heuristic(max_value_dom_heuristic)
DOM_HEURISTIC_MID_VALUE = register_dom_heuristic(mid_value_dom_heuristic)
DOM_HEURISTIC_MIN_COST = register_dom_heuristic(min_cost_dom_heuristic)
DOM_HEURISTIC_MIN_VALUE = register_dom_heuristic(min_value_dom_heuristic)
DOM_HEURISTIC_RANDOM_VALUE = register_dom_heuristic(random_value_dom_heuristic)
DOM_HEURISTIC_SAVED_VALUE = register_dom_heuristic(saved_value_dom_heuristic)
DOM_HEURISTIC_SPLIT_HIGH = register_dom_heuristic(split_high_dom_heuristic)
DOM_HEURISTIC_SPLIT_LOW = register_dom_heuristic(split_low_dom_heuristic)
