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

from numba import int32, int64, njit, types, uint64  # type: ignore
from numpy.typing import NDArray

from nucs.constants import (
    EVENT_MASK_MIN,
    EVENT_MASK_MIN_MAX,
    EVENT_MASK_MIN_MAX_GROUND,
    EVENT_NB,
    PROP_FLAG_GUARDED,
    PROP_FLAG_IDEMPOTENT,
    PROP_FLAG_LOCAL_GUARDS,
    PROP_FLAG_REPORTS_CHANGES,
)
from nucs.numba_helper import NUMBA_DISABLE_JIT, function_ptr_from_address
from nucs.propagators.abs_eq_propagator import compute_domains_abs_eq, get_triggers_abs_eq
from nucs.propagators.add_c_eq_propagator import compute_domains_add_c_eq, explain_add_c_eq
from nucs.propagators.alldifferent_propagator import (
    compute_domains_alldifferent,
    explain_alldifferent,
    get_complexity_alldifferent,
    get_state_alldifferent,
)
from nucs.propagators.and_eq_propagator import compute_domains_and_eq
from nucs.propagators.arg_max_propagator import compute_domains_arg_max, explain_arg_max
from nucs.propagators.arg_min_propagator import compute_domains_arg_min, explain_arg_min
from nucs.propagators.bin_packing_load_propagator import (
    compute_domains_bin_packing_load,
    explain_bin_packing_load,
    get_complexity_bin_packing_load,
    get_state_bin_packing_load,
)
from nucs.propagators.circuit_chains_propagator import (
    compute_domains_circuit_chains,
    explain_circuit_chains,
    get_state_circuit_chains,
)
from nucs.propagators.count_eq_c_propagator import compute_domains_count_eq_c
from nucs.propagators.count_eq_propagator import compute_domains_count_eq, explain_count_eq
from nucs.propagators.count_geq_c_propagator import compute_domains_count_geq_c
from nucs.propagators.count_leq_c_propagator import compute_domains_count_leq_c
from nucs.propagators.counts import get_state_count
from nucs.propagators.cumulative_propagator import (
    compute_domains_cumulative,
    compute_domains_cumulative_var,
    get_complexity_cumulative,
    get_complexity_cumulative_var,
    is_vacuous_cumulative,
    is_vacuous_cumulative_var,
)
from nucs.propagators.diffn_propagator import compute_domains_diffn
from nucs.propagators.disjunctive_propagator import (
    compute_domains_disjunctive,
    explain_disjunctive,
    get_complexity_disjunctive,
    get_state_disjunctive,
)
from nucs.propagators.div_c_eq_propagator import compute_domains_div_c_eq
from nucs.propagators.dummy_propagator import compute_domains_dummy, get_complexity_dummy
from nucs.propagators.element_eq_propagator import compute_domains_element_eq, explain_element_eq
from nucs.propagators.element_l_eq_alldifferent_propagator import compute_domains_element_l_eq_alldifferent
from nucs.propagators.element_l_eq_c_alldifferent_propagator import compute_domains_element_l_eq_c_alldifferent
from nucs.propagators.element_l_eq_c_propagator import compute_domains_element_l_eq_c, explain_element_l_eq_c
from nucs.propagators.element_l_eq_propagator import (
    compute_domains_element_l_eq,
    explain_element_l_eq,
    get_state_element_l_eq,
)
from nucs.propagators.eq_c_imp_propagator import compute_domains_eq_c_imp
from nucs.propagators.eq_c_reif_propagator import compute_domains_eq_c_reif, explain_eq_c_reif
from nucs.propagators.eq_imp_propagator import compute_domains_eq_imp
from nucs.propagators.eq_propagator import compute_domains_eq
from nucs.propagators.eq_reif_propagator import compute_domains_eq_reif, explain_eq_reif
from nucs.propagators.explanations import explain_naive
from nucs.propagators.gcc_propagator import (
    compute_domains_gcc,
    explain_gcc,
    get_complexity_gcc,
    get_state_gcc,
    is_vacuous_gcc,
)
from nucs.propagators.if_then_else_propagator import compute_domains_if_then_else
from nucs.propagators.increasing_propagator import compute_domains_increasing
from nucs.propagators.inverse_propagator import compute_domains_inverse
from nucs.propagators.leq_c_imp_propagator import compute_domains_leq_c_imp, get_triggers_leq_c_imp
from nucs.propagators.leq_c_propagator import compute_domains_leq_c, explain_leq_c, get_triggers_leq_c
from nucs.propagators.leq_c_reif_propagator import compute_domains_leq_c_reif, explain_leq_c_reif
from nucs.propagators.lexleq_propagator import compute_domains_lexleq, get_state_lexleq
from nucs.propagators.linear_eq_c_propagator import (
    compute_domains_linear_eq_c,
    explain_linear_eq_c,
    get_triggers_linear_eq_c,
)
from nucs.propagators.linear_geq_c_propagator import (
    compute_domains_linear_geq_c,
    explain_linear_geq_c,
    get_triggers_linear_geq_c,
)
from nucs.propagators.linear_leq_c_propagator import (
    compute_domains_linear_leq_c,
    explain_linear_leq_c,
    get_triggers_linear_leq_c,
)
from nucs.propagators.linear_neq_c_propagator import compute_domains_linear_neq_c
from nucs.propagators.max_eq_propagator import compute_domains_max_eq, explain_max_eq
from nucs.propagators.member_imp_propagator import compute_domains_member_imp
from nucs.propagators.member_propagator import compute_domains_member
from nucs.propagators.member_reif_propagator import compute_domains_member_reif
from nucs.propagators.min_eq_propagator import compute_domains_min_eq, explain_min_eq
from nucs.propagators.mod_c_eq_propagator import compute_domains_mod_c_eq
from nucs.propagators.mod_eq_propagator import compute_domains_mod_eq
from nucs.propagators.mul_c_eq_propagator import compute_domains_mul_c_eq
from nucs.propagators.mul_eq_propagator import compute_domains_mul_eq, explain_mul_eq
from nucs.propagators.neq_c_imp_propagator import compute_domains_neq_c_imp
from nucs.propagators.neq_c_reif_propagator import compute_domains_neq_c_reif, explain_neq_c_reif
from nucs.propagators.neq_imp_propagator import compute_domains_neq_imp
from nucs.propagators.neq_propagator import compute_domains_neq
from nucs.propagators.neq_reif_propagator import compute_domains_neq_reif, explain_neq_reif
from nucs.propagators.nvalue_propagator import compute_domains_nvalue, get_state_nvalue
from nucs.propagators.regular_propagator import (
    compute_domains_regular,
    explain_regular,
    get_complexity_regular,
    get_state_regular,
    is_vacuous_regular,
)
from nucs.propagators.relation_propagator import compute_domains_relation, get_state_relation
from nucs.propagators.strictly_increasing_propagator import compute_domains_strictly_increasing
from nucs.propagators.subcircuit_propagator import compute_domains_subcircuit, get_state_subcircuit
from nucs.propagators.sum_eq_c_propagator import compute_domains_sum_eq_c, explain_sum_eq_c
from nucs.propagators.sum_eq_propagator import compute_domains_sum_eq, explain_sum_eq
from nucs.propagators.sum_geq_c_propagator import compute_domains_sum_geq_c, explain_sum_geq_c, get_triggers_sum_geq_c
from nucs.propagators.sum_leq_c_propagator import compute_domains_sum_leq_c, explain_sum_leq_c, get_triggers_sum_leq_c
from nucs.propagators.value_precede_chain_propagator import compute_domains_value_precede_chain
from nucs.propagators.value_precede_propagator import compute_domains_value_precede

# The arrays are C-contiguous (::1), so that the hot loops use an offset and not a stride. prop_state is the slice of
# the propagator in the solver memory: a trailed prefix, then an untrailed hint suffix. alldifferent and gcc use the
# hint suffix as scratch space.
SIGN_COMPUTE_DOMAINS = int64(int32[:, ::1], int32[::1], int32[::1])
TYPE_COMPUTE_DOMAINS = types.FunctionType(SIGN_COMPUTE_DOMAINS)

SIGN_GET_TRIGGERS = int64(uint64, uint64, int32[::1])
TYPE_GET_TRIGGERS = types.FunctionType(SIGN_GET_TRIGGERS)

# How LcgSolver asks a propagator why it set a literal or why it failed (see nucs.propagators.explanations). Only the
# conflict analysis and the debug mode call it.
SIGN_EXPLAIN = int64(
    int32[:, ::1],  # domains: the bounds that the call read
    int32[::1],
    int64,  # var_idx: the index of the copy that the call narrowed; -1 for a failure
    int64,  # side: DOMAIN_MIN for [x >= value], DOMAIN_MAX for [x <= value]
    int64,
    int32[:, ::1],  # out: one row [var_idx, side, value] for each literal
)  # the number of rows
TYPE_EXPLAIN = types.FunctionType(SIGN_EXPLAIN)

GET_TRIGGERS_FCTS: list[Callable] = []
GET_COMPLEXITY_FCTS: list[Callable] = []
COMPUTE_DOMAINS_FCTS: list[Callable] = []
IS_VACUOUS_FCTS: list[Callable] = []
GET_STATE_FCTS: list[Callable] = []
EXPLAIN_FCTS: list[Callable] = []
# The PROP_FLAG_* of each algorithm, in one word: a second array would be a new parameter of SIGN_CONSISTENCY_ALG and
# break the custom algorithms. A list, not an array: np.append makes a new array, and a module that imported the old one
# would miss the new algorithms. Problem.init makes the array.
ALGORITHM_FLAGS: list[int] = []

# A consistency algorithm calls a propagator by the compiled address of its compute_domains: a typed list needs the
# refcount runtime, which bc_algorithm does not have. Without the JIT, an address has no meaning, so the Python variant
# calls the function. Inlined, so it adds no cache load.
if NUMBA_DISABLE_JIT:

    def call_compute_domains(
        compute_domains_addrs: NDArray, algorithm: int, domains: NDArray, parameters: NDArray, prop_state: NDArray
    ) -> int:
        """
        Calls the compute_domains function of an algorithm, looked up in the registry.

        :param compute_domains_addrs: the compiled compute_domains address of each algorithm, unused without the JIT
        :type compute_domains_addrs: NDArray
        :param algorithm: the algorithm
        :type algorithm: int
        :param domains: the domains of the propagator's variables
        :type domains: NDArray
        :param parameters: the parameters of the propagator
        :type parameters: NDArray
        :param prop_state: the state block of the propagator
        :type prop_state: NDArray

        :return: the status returned by the propagator
        :rtype: int
        """
        return COMPUTE_DOMAINS_FCTS[algorithm](domains, parameters, prop_state)

    def call_explain(
        explain_addrs: NDArray,
        algorithm: int,
        domains: NDArray,
        parameters: NDArray,
        var_idx: int,
        side: int,
        value: int,
        out: NDArray,
    ) -> int:
        """
        Calls the explain function of an algorithm, looked up in the registry.

        :param explain_addrs: the compiled explain address of each algorithm, unused without the JIT
        :type explain_addrs: NDArray
        :param algorithm: the algorithm
        :type algorithm: int
        :param domains: the bounds of the variables of the propagator when the call read them
        :type domains: NDArray
        :param parameters: the parameters of the propagator
        :type parameters: NDArray
        :param var_idx: the variable of the literal, as an index into the variables of the propagator, -1 for a failure
        :type var_idx: int
        :param side: DOMAIN_MIN for [x >= value], DOMAIN_MAX for [x <= value]
        :type side: int
        :param value: the value of the literal
        :type value: int
        :param out: the explanation, one row for each literal
        :type out: NDArray

        :return: the number of rows written in out
        :rtype: int
        """
        return EXPLAIN_FCTS[algorithm](domains, parameters, var_idx, side, value, out)

else:

    @njit(cache=True, inline="always")
    def call_compute_domains(
        compute_domains_addrs: NDArray, algorithm: int, domains: NDArray, parameters: NDArray, prop_state: NDArray
    ) -> int:
        """
        Calls the compute_domains function of an algorithm through its compiled address.

        :param compute_domains_addrs: the compiled compute_domains address of each algorithm
        :type compute_domains_addrs: NDArray
        :param algorithm: the algorithm
        :type algorithm: int
        :param domains: the domains of the propagator's variables
        :type domains: NDArray
        :param parameters: the parameters of the propagator
        :type parameters: NDArray
        :param prop_state: the state block of the propagator
        :type prop_state: NDArray

        :return: the status returned by the propagator
        :rtype: int
        """
        return function_ptr_from_address(TYPE_COMPUTE_DOMAINS, compute_domains_addrs[algorithm])(  # type: ignore[call-arg, arg-type]
            domains, parameters, prop_state
        )

    @njit(cache=True, inline="always")
    def call_explain(
        explain_addrs: NDArray,
        algorithm: int,
        domains: NDArray,
        parameters: NDArray,
        var_idx: int,
        side: int,
        value: int,
        out: NDArray,
    ) -> int:
        """
        Calls the explain function of an algorithm through its compiled address.

        :param explain_addrs: the compiled explain address of each algorithm
        :type explain_addrs: NDArray
        :param algorithm: the algorithm
        :type algorithm: int
        :param domains: the bounds of the variables of the propagator when the call read them
        :type domains: NDArray
        :param parameters: the parameters of the propagator
        :type parameters: NDArray
        :param var_idx: the variable of the literal, as an index into the variables of the propagator, -1 for a failure
        :type var_idx: int
        :param side: DOMAIN_MIN for [x >= value], DOMAIN_MAX for [x <= value]
        :type side: int
        :param value: the value of the literal
        :type value: int
        :param out: the explanation, one row for each literal
        :type out: NDArray

        :return: the number of rows written in out
        :rtype: int
        """
        return function_ptr_from_address(TYPE_EXPLAIN, explain_addrs[algorithm])(  # type: ignore[call-arg, arg-type]
            domains, parameters, var_idx, side, value, out
        )


def is_never_vacuous(n: int, parameters: Sequence[int], domains: Sequence[tuple[int, int]]) -> bool:
    """
    Returns whether the constraint is vacuous: the default answer, for the propagators this can never settle.

    :param n: the number of variables, unused here
    :type n: int
    :param parameters: the parameters, unused here
    :type parameters: Sequence[int]
    :param domains: the initial domains, unused here
    :type domains: Sequence[tuple[int, int]]

    :return: False
    :rtype: bool
    """
    return False


def get_state_default(n: int, parameters: Sequence[int]) -> tuple[int, int]:
    """
    Returns the size of this propagator's state block: the default for every propagator that does not report
    its changes.

    :param n: the number of variables, unused here
    :type n: int
    :param parameters: the parameters, unused here
    :type parameters: Sequence[int]

    :return: (trailed_nb, hint_nb) = (0, 0)
    :rtype: tuple[int, int]
    """
    return 0, 0


def get_state_change_report(n: int, parameters: Sequence[int]) -> tuple[int, int]:
    """
    Returns the size of the state block of a propagator whose only state is the change report cell (STATE_REPORT): the
    default for every propagator that reports its changes.

    The cell is untrailed: it is about the last call, not the node. The engine sets it to 1 before the call and reads it
    after (see PROP_FLAG_REPORTS_CHANGES).

    :param n: the number of variables, unused here
    :type n: int
    :param parameters: the parameters, unused here
    :type parameters: Sequence[int]

    :return: (trailed_nb, hint_nb) = (0, 1)
    :rtype: tuple[int, int]
    """
    return 0, 1


def get_complexity_constant(n: int, parameters: NDArray) -> int:
    """
    Returns the time complexity of a propagator whose work does not depend on its size.

    :param n: the number of variables, unused here
    :type n: int
    :param parameters: the parameters, unused here
    :type parameters: NDArray

    :return: 1
    :rtype: int
    """
    return 1


def get_complexity_linear(n: int, parameters: NDArray) -> int:
    """
    Returns the time complexity of a propagator whose work is linear in its number of variables.

    :param n: the number of variables
    :type n: int
    :param parameters: the parameters, unused here
    :type parameters: NDArray

    :return: n
    :rtype: int
    """
    return n


def get_complexity_quadratic(n: int, parameters: NDArray) -> int:
    """
    Returns the time complexity of a propagator whose work is quadratic in its number of variables.

    :param n: the number of variables
    :type n: int
    :param parameters: the parameters, unused here
    :type parameters: NDArray

    :return: n * n
    :rtype: int
    """
    return n * n


def get_complexity_parameter_nb(n: int, parameters: NDArray) -> int:
    """
    Returns the time complexity of a propagator whose work is linear in its number of parameters.

    :param n: the number of variables, unused here
    :type n: int
    :param parameters: the parameters
    :type parameters: NDArray

    :return: the number of parameters
    :rtype: int
    """
    return len(parameters)


@njit(cache=True)
def get_triggers_min_max(n: int, variable: int, parameters: NDArray) -> int:
    """
    Returns the triggers of a propagator that wakes on each bound change of each of its variables.

    :param n: the number of variables, unused here
    :type n: int
    :param variable: the variable, unused here
    :type variable: int
    :param parameters: the parameters, unused here
    :type parameters: NDArray

    :return: EVENT_MASK_MIN_MAX
    :rtype: int
    """
    return EVENT_MASK_MIN_MAX


@njit(cache=True)
def get_triggers_condition_min(n: int, variable: int, parameters: NDArray) -> int:
    """
    Returns the triggers of a half reification b -> c, where b is variable 0.

    b wakes only when it becomes true, which raises its min: a false b makes the implication true. The other variables
    wake on each bound change.

    :param n: the number of variables, unused here
    :type n: int
    :param variable: the variable
    :type variable: int
    :param parameters: the parameters, unused here
    :type parameters: NDArray

    :return: EVENT_MASK_MIN for b, EVENT_MASK_MIN_MAX for the other variables
    :rtype: int
    """
    return EVENT_MASK_MIN if variable == 0 else EVENT_MASK_MIN_MAX


def get_algorithm_nb() -> int:
    return len(COMPUTE_DOMAINS_FCTS)


def get_algorithm_names() -> list[str]:
    """
    Returns the display name of each registered algorithm, indexed by algorithm.

    :return: the algorithm names
    :rtype: List[str]
    """
    return [fct.__name__.replace("compute_domains_", "").upper() for fct in COMPUTE_DOMAINS_FCTS]


def get_state_sz(algorithm: int, n: int, parameters: Sequence[int]) -> tuple[int, int]:
    """
    Returns the size of the state block of a propagator: the cells that its get_state function asks for, then two cells
    for the guard of each variable when the algorithm is guarded.

    :param algorithm: the algorithm of the propagator
    :type algorithm: int
    :param n: the number of variables
    :type n: int
    :param parameters: the parameters of the propagator
    :type parameters: Sequence[int]

    :return: (trailed_nb, hint_nb)
    :rtype: tuple[int, int]
    """
    trailed_nb, hint_nb = GET_STATE_FCTS[algorithm](n, parameters)
    if hint_nb == 0 and ALGORITHM_FLAGS[algorithm] & PROP_FLAG_REPORTS_CHANGES:
        # the engine would write the report in the state of the next propagator
        raise ValueError(
            f"The propagator {get_algorithm_names()[algorithm]} reports its changes, so its get_state function must "
            f"reserve one hint cell or more"
        )
    if ALGORITHM_FLAGS[algorithm] & PROP_FLAG_GUARDED:
        hint_nb += 2 * n
    if ALGORITHM_FLAGS[algorithm] & PROP_FLAG_LOCAL_GUARDS:
        trailed_nb += 1
    return trailed_nb, hint_nb


def register_propagator(
    get_triggers_fct: Callable,
    get_complexity_fct: Callable,
    compute_domains_fct: Callable,
    is_vacuous_fct: Callable = is_never_vacuous,
    idempotent: bool = True,
    get_state_fct: Callable | None = None,
    reports_changes: bool = False,
    explain_fct: Callable = explain_naive,
    guarded: bool = False,
    local_guards: bool = False,
) -> int:
    """
    Registers a propagator by adding its functions to the corresponding lists of functions.

    :param get_triggers_fct: a function that returns the triggers
    :type get_triggers_fct: Callable
    :param get_complexity_fct: a function that computes the complexity
    :type get_complexity_fct: Callable
    :param compute_domains_fct: a function that computes the domains
    :type compute_domains_fct: Callable
    :param is_vacuous_fct: a function that tells from the parameters and the initial domains whether the
        constraint is vacuous, in which case the propagator is not posted at all
    :type is_vacuous_fct: Callable
    :param idempotent: whether one call reaches the propagator's own fixpoint; when False the engine
        reschedules it after any call that changed a domain
    :type idempotent: bool
    :param get_state_fct: a function that returns the (trailed_nb, hint_nb) size of this propagator's
        state block; the default gives the change report cell when reports_changes is true, else no block
    :type get_state_fct: Optional[Callable]
    :param reports_changes: whether the propagator writes, into the first cell of its state block's hint
        suffix, whether it changed any domain -- which lets the engine skip the write-back scan on the
        calls that changed none. A get_state_fct that is given must then reserve that cell
    :type reports_changes: bool
    :param explain_fct: a function that explains, for LcgSolver, why a call of the propagator set a literal or
        failed (see nucs.propagators.explanations); the default explains with the bounds of all the variables
    :type explain_fct: Callable
    :param guarded: whether the propagator writes guards, so that the engine does not call it for a change that needs no
        call (see nucs.propagators.guards); the engine adds their cells at the end of the state block, so get_state_fct
        does not count them
    :type guarded: bool
    :param local_guards: whether the guards that the propagator writes are valid only below the node of the call; the
        engine then adds one trailed cell, the last one, that the propagator sets to 1 when it has written its guards.
        This implies guarded
    :type local_guards: bool

    :return: the index of the propagator
    :rtype: int
    """
    GET_TRIGGERS_FCTS.append(get_triggers_fct)
    GET_COMPLEXITY_FCTS.append(get_complexity_fct)
    COMPUTE_DOMAINS_FCTS.append(compute_domains_fct)
    IS_VACUOUS_FCTS.append(is_vacuous_fct)
    GET_STATE_FCTS.append(get_state_fct or (get_state_change_report if reports_changes else get_state_default))
    EXPLAIN_FCTS.append(explain_fct)
    ALGORITHM_FLAGS.append(
        (PROP_FLAG_IDEMPOTENT if idempotent else 0)
        | (PROP_FLAG_REPORTS_CHANGES if reports_changes else 0)
        | (PROP_FLAG_GUARDED if guarded or local_guards else 0)
        | (PROP_FLAG_LOCAL_GUARDS if local_guards else 0)
    )
    return get_algorithm_nb() - 1


ALG_ABS_EQ = register_propagator(get_triggers_abs_eq, get_complexity_constant, compute_domains_abs_eq)
ALG_ADD_C_EQ = register_propagator(
    get_triggers_min_max, get_complexity_constant, compute_domains_add_c_eq, explain_fct=explain_add_c_eq
)
ALG_AND_EQ = register_propagator(get_triggers_min_max, get_complexity_linear, compute_domains_and_eq)
ALG_ARG_MAX = register_propagator(
    get_triggers_min_max, get_complexity_linear, compute_domains_arg_max, explain_fct=explain_arg_max
)
ALG_ARG_MIN = register_propagator(
    get_triggers_min_max, get_complexity_linear, compute_domains_arg_min, explain_fct=explain_arg_min
)
ALG_BIN_PACKING_LOAD = register_propagator(
    get_triggers_min_max,
    get_complexity_bin_packing_load,
    compute_domains_bin_packing_load,
    idempotent=False,
    get_state_fct=get_state_bin_packing_load,
    explain_fct=explain_bin_packing_load,
)
ALG_LINEAR_EQ_C = register_propagator(
    get_triggers_linear_eq_c,
    get_complexity_linear,
    compute_domains_linear_eq_c,
    reports_changes=True,
    explain_fct=explain_linear_eq_c,
)
ALG_LINEAR_GEQ_C = register_propagator(
    get_triggers_linear_geq_c,
    get_complexity_linear,
    compute_domains_linear_geq_c,
    reports_changes=True,
    explain_fct=explain_linear_geq_c,
)
ALG_LINEAR_LEQ_C = register_propagator(
    get_triggers_linear_leq_c,
    get_complexity_linear,
    compute_domains_linear_leq_c,
    reports_changes=True,
    explain_fct=explain_linear_leq_c,
)
# It filters only when at most one variable is unbound, but the forbidden value of this variable can become a bound
# later. So it watches the bounds, and its guards stop the calls that cannot filter; neq does the same.
ALG_LINEAR_NEQ_C = register_propagator(
    get_triggers_linear_eq_c,
    get_complexity_linear,
    compute_domains_linear_neq_c,
    reports_changes=True,
    guarded=True,
)
ALG_ALLDIFFERENT = register_propagator(
    get_triggers_min_max,
    get_complexity_alldifferent,
    compute_domains_alldifferent,
    get_state_fct=get_state_alldifferent,
    reports_changes=True,
    explain_fct=explain_alldifferent,
)
ALG_CIRCUIT_CHAINS = register_propagator(
    get_triggers_min_max,
    get_complexity_linear,
    compute_domains_circuit_chains,
    get_state_fct=get_state_circuit_chains,
    explain_fct=explain_circuit_chains,
)
ALG_COUNT_EQ = register_propagator(
    get_triggers_min_max,
    get_complexity_linear,
    compute_domains_count_eq,
    get_state_fct=get_state_count,
    reports_changes=True,
    explain_fct=explain_count_eq,
)
ALG_COUNT_EQ_C = register_propagator(
    get_triggers_min_max,
    get_complexity_linear,
    compute_domains_count_eq_c,
    get_state_fct=get_state_count,
    reports_changes=True,
)
ALG_COUNT_GEQ_C = register_propagator(
    get_triggers_min_max,
    get_complexity_linear,
    compute_domains_count_geq_c,
    get_state_fct=get_state_count,
    reports_changes=True,
)
ALG_COUNT_LEQ_C = register_propagator(
    get_triggers_min_max,
    get_complexity_linear,
    compute_domains_count_leq_c,
    get_state_fct=get_state_count,
    reports_changes=True,
)
ALG_CUMULATIVE = register_propagator(
    get_triggers_min_max,
    get_complexity_cumulative,
    compute_domains_cumulative,
    is_vacuous_cumulative,
    idempotent=False,
)
ALG_CUMULATIVE_VAR = register_propagator(
    get_triggers_min_max,
    get_complexity_cumulative_var,
    compute_domains_cumulative_var,
    is_vacuous_cumulative_var,
    idempotent=False,
)
ALG_DIFFN = register_propagator(get_triggers_min_max, get_complexity_quadratic, compute_domains_diffn, idempotent=False)
ALG_DISJUNCTIVE = register_propagator(
    get_triggers_min_max,
    get_complexity_disjunctive,
    compute_domains_disjunctive,
    idempotent=False,
    get_state_fct=get_state_disjunctive,
    explain_fct=explain_disjunctive,
)
ALG_DIV_C_EQ = register_propagator(get_triggers_min_max, get_complexity_constant, compute_domains_div_c_eq)
ALG_DUMMY = register_propagator(get_triggers_min_max, get_complexity_dummy, compute_domains_dummy)
ALG_ELEMENT_EQ = register_propagator(
    get_triggers_min_max, get_complexity_linear, compute_domains_element_eq, explain_fct=explain_element_eq
)
ALG_ELEMENT_L_EQ = register_propagator(
    get_triggers_min_max,
    get_complexity_linear,
    compute_domains_element_l_eq,
    reports_changes=True,
    explain_fct=explain_element_l_eq,
    get_state_fct=get_state_element_l_eq,
    local_guards=True,
)
ALG_ELEMENT_L_EQ_ALLDIFFERENT = register_propagator(
    get_triggers_min_max,
    get_complexity_linear,
    compute_domains_element_l_eq_alldifferent,
    reports_changes=True,
)
ALG_ELEMENT_L_EQ_C = register_propagator(
    get_triggers_min_max,
    get_complexity_linear,
    compute_domains_element_l_eq_c,
    reports_changes=True,
    explain_fct=explain_element_l_eq_c,
    get_state_fct=get_state_element_l_eq,
    local_guards=True,
)
ALG_ELEMENT_L_EQ_C_ALLDIFFERENT = register_propagator(
    get_triggers_min_max,
    get_complexity_linear,
    compute_domains_element_l_eq_c_alldifferent,
    reports_changes=True,
)
ALG_EQ = register_propagator(get_triggers_min_max, get_complexity_constant, compute_domains_eq)
# A half reification makes a part of the inferences of its full reification, so the explain function of the full
# reification also explains it.
ALG_EQ_C_IMP = register_propagator(
    get_triggers_condition_min,
    get_complexity_constant,
    compute_domains_eq_c_imp,
    explain_fct=explain_eq_c_reif,
    guarded=True,
)
ALG_EQ_C_REIF = register_propagator(
    get_triggers_min_max,
    get_complexity_constant,
    compute_domains_eq_c_reif,
    explain_fct=explain_eq_c_reif,
    guarded=True,
)
ALG_EQ_IMP = register_propagator(
    get_triggers_condition_min,
    get_complexity_constant,
    compute_domains_eq_imp,
    explain_fct=explain_eq_reif,
    guarded=True,
)
ALG_EQ_REIF = register_propagator(
    get_triggers_min_max,
    get_complexity_constant,
    compute_domains_eq_reif,
    explain_fct=explain_eq_reif,
    guarded=True,
)
ALG_GCC = register_propagator(
    get_triggers_min_max,
    get_complexity_gcc,
    compute_domains_gcc,
    is_vacuous_gcc,
    get_state_fct=get_state_gcc,
    reports_changes=True,
    explain_fct=explain_gcc,
)
ALG_IF_THEN_ELSE = register_propagator(
    get_triggers_min_max, get_complexity_quadratic, compute_domains_if_then_else, idempotent=False
)
ALG_INCREASING = register_propagator(get_triggers_min_max, get_complexity_linear, compute_domains_increasing)
ALG_INVERSE = register_propagator(
    get_triggers_min_max,
    get_complexity_quadratic,
    compute_domains_inverse,
    idempotent=False,
    reports_changes=True,
)
ALG_LEQ_C = register_propagator(
    get_triggers_leq_c, get_complexity_constant, compute_domains_leq_c, explain_fct=explain_leq_c
)
ALG_LEQ_C_IMP = register_propagator(
    get_triggers_leq_c_imp,
    get_complexity_constant,
    compute_domains_leq_c_imp,
    explain_fct=explain_leq_c_reif,
    guarded=True,
)
ALG_LEQ_C_REIF = register_propagator(
    get_triggers_min_max,
    get_complexity_constant,
    compute_domains_leq_c_reif,
    explain_fct=explain_leq_c_reif,
    guarded=True,
)
ALG_LEXLEQ = register_propagator(
    get_triggers_min_max,
    get_complexity_linear,
    compute_domains_lexleq,
    get_state_fct=get_state_lexleq,
    reports_changes=True,
)
ALG_MAX_EQ = register_propagator(
    get_triggers_min_max, get_complexity_linear, compute_domains_max_eq, explain_fct=explain_max_eq
)
ALG_MEMBER = register_propagator(get_triggers_min_max, get_complexity_parameter_nb, compute_domains_member)
ALG_MEMBER_IMP = register_propagator(
    get_triggers_condition_min, get_complexity_parameter_nb, compute_domains_member_imp
)
ALG_MEMBER_REIF = register_propagator(get_triggers_min_max, get_complexity_parameter_nb, compute_domains_member_reif)
ALG_MIN_EQ = register_propagator(
    get_triggers_min_max, get_complexity_linear, compute_domains_min_eq, explain_fct=explain_min_eq
)
ALG_MOD_C_EQ = register_propagator(get_triggers_min_max, get_complexity_constant, compute_domains_mod_c_eq)
ALG_MOD_EQ = register_propagator(
    get_triggers_min_max, get_complexity_constant, compute_domains_mod_eq, idempotent=False
)
ALG_MUL_C_EQ = register_propagator(get_triggers_min_max, get_complexity_constant, compute_domains_mul_c_eq)
ALG_MUL_EQ = register_propagator(
    get_triggers_min_max, get_complexity_constant, compute_domains_mul_eq, explain_fct=explain_mul_eq
)
ALG_NEQ = register_propagator(get_triggers_min_max, get_complexity_constant, compute_domains_neq, guarded=True)
ALG_NEQ_IMP = register_propagator(
    get_triggers_condition_min,
    get_complexity_constant,
    compute_domains_neq_imp,
    explain_fct=explain_neq_reif,
    guarded=True,
)
ALG_NEQ_C_IMP = register_propagator(
    get_triggers_condition_min,
    get_complexity_constant,
    compute_domains_neq_c_imp,
    explain_fct=explain_neq_c_reif,
    guarded=True,
)
ALG_NEQ_C_REIF = register_propagator(
    get_triggers_min_max,
    get_complexity_constant,
    compute_domains_neq_c_reif,
    explain_fct=explain_neq_c_reif,
    guarded=True,
)
ALG_NEQ_REIF = register_propagator(
    get_triggers_min_max,
    get_complexity_constant,
    compute_domains_neq_reif,
    explain_fct=explain_neq_reif,
    guarded=True,
)
ALG_NVALUE = register_propagator(
    get_triggers_min_max,
    get_complexity_quadratic,
    compute_domains_nvalue,
    get_state_fct=get_state_nvalue,
    reports_changes=True,
)
ALG_REGULAR = register_propagator(
    get_triggers_min_max,
    get_complexity_regular,
    compute_domains_regular,
    is_vacuous_regular,
    idempotent=False,
    get_state_fct=get_state_regular,
    reports_changes=True,
    explain_fct=explain_regular,
)
ALG_RELATION = register_propagator(
    get_triggers_min_max,
    get_complexity_parameter_nb,
    compute_domains_relation,
    get_state_fct=get_state_relation,
    reports_changes=True,
)
ALG_STRICTLY_INCREASING = register_propagator(
    get_triggers_min_max, get_complexity_linear, compute_domains_strictly_increasing
)
ALG_SUBCIRCUIT = register_propagator(
    get_triggers_min_max,
    get_complexity_quadratic,
    compute_domains_subcircuit,
    get_state_fct=get_state_subcircuit,
)
ALG_SUM_EQ = register_propagator(
    get_triggers_min_max,
    get_complexity_linear,
    compute_domains_sum_eq,
    reports_changes=True,
    explain_fct=explain_sum_eq,
)
ALG_SUM_EQ_C = register_propagator(
    get_triggers_min_max,
    get_complexity_linear,
    compute_domains_sum_eq_c,
    reports_changes=True,
    explain_fct=explain_sum_eq_c,
)
ALG_SUM_GEQ_C = register_propagator(
    get_triggers_sum_geq_c,
    get_complexity_linear,
    compute_domains_sum_geq_c,
    reports_changes=True,
    explain_fct=explain_sum_geq_c,
)
ALG_SUM_LEQ_C = register_propagator(
    get_triggers_sum_leq_c,
    get_complexity_linear,
    compute_domains_sum_leq_c,
    reports_changes=True,
    explain_fct=explain_sum_leq_c,
)
ALG_VALUE_PRECEDE = register_propagator(get_triggers_min_max, get_complexity_linear, compute_domains_value_precede)
ALG_VALUE_PRECEDE_CHAIN = register_propagator(
    get_triggers_min_max,
    get_complexity_linear,
    compute_domains_value_precede_chain,
    reports_changes=True,
)


@njit(cache=True, inline="always")
def watchers(triggers_offsets: NDArray, variable: int) -> tuple[int, int]:
    """
    Returns the slice of triggers with each propagator that watches a variable, once, in increasing order.

    The mask of all the events meets each non-empty trigger. A propagator that never wakes on the variable, such as a
    linear constraint with a zero coefficient, is not in the slice.

    :param triggers_offsets: the offsets of each (variable, event mask) slice of triggers
    :type triggers_offsets: NDArray
    :param variable: the variable
    :type variable: int

    :return: the start and the end of the slice
    :rtype: Tuple[int, int]
    """
    offset = (variable << EVENT_NB) | EVENT_MASK_MIN_MAX_GROUND
    return triggers_offsets[offset], triggers_offsets[offset + 1]
