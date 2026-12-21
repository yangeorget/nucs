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
"""
The registry of the builtins: each FlatZinc builtin name maps to a handler that posts NuCS propagators.

A new builtin is one entry here; a new propagator also needs the ``/add-propagator`` flow and, for a kept global, a
predicate file in the globals library.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING

from nucs.fzn.errors import FznUnsupportedError
from nucs.fzn.parser import Id, Term
from nucs.propagators.propagators import (
    ALG_ABS_EQ,
    ALG_ADD_C_EQ,
    ALG_ALLDIFFERENT,
    ALG_AND_EQ,
    ALG_ARG_MAX,
    ALG_ARG_MIN,
    ALG_BIN_PACKING_LOAD,
    ALG_CIRCUIT_CHAINS,
    ALG_COUNT_EQ,
    ALG_COUNT_EQ_C,
    ALG_COUNT_GEQ_C,
    ALG_COUNT_LEQ_C,
    ALG_CUMULATIVE,
    ALG_CUMULATIVE_VAR,
    ALG_DIFFN,
    ALG_DISJUNCTIVE,
    ALG_DIV_C_EQ,
    ALG_ELEMENT_EQ,
    ALG_ELEMENT_L_EQ,
    ALG_ELEMENT_L_EQ_C,
    ALG_EQ,
    ALG_EQ_C_IMP,
    ALG_EQ_C_REIF,
    ALG_EQ_IMP,
    ALG_EQ_REIF,
    ALG_GCC,
    ALG_IF_THEN_ELSE,
    ALG_INCREASING,
    ALG_INVERSE,
    ALG_LEQ_C,
    ALG_LEQ_C_IMP,
    ALG_LEQ_C_REIF,
    ALG_LEXLEQ,
    ALG_LINEAR_EQ_C,
    ALG_LINEAR_GEQ_C,
    ALG_LINEAR_LEQ_C,
    ALG_LINEAR_NEQ_C,
    ALG_MAX_EQ,
    ALG_MEMBER,
    ALG_MEMBER_IMP,
    ALG_MEMBER_REIF,
    ALG_MIN_EQ,
    ALG_MOD_C_EQ,
    ALG_MOD_EQ,
    ALG_MUL_C_EQ,
    ALG_MUL_EQ,
    ALG_NEQ,
    ALG_NEQ_C_IMP,
    ALG_NEQ_C_REIF,
    ALG_NEQ_IMP,
    ALG_NEQ_REIF,
    ALG_NVALUE,
    ALG_REGULAR,
    ALG_RELATION,
    ALG_STRICTLY_INCREASING,
    ALG_SUBCIRCUIT,
    ALG_SUM_EQ,
    ALG_SUM_EQ_C,
    ALG_SUM_GEQ_C,
    ALG_SUM_LEQ_C,
    ALG_VALUE_PRECEDE,
    ALG_VALUE_PRECEDE_CHAIN,
)
from nucs.propagators.value_precede_chain_propagator import value_precede_chain_parameters

if TYPE_CHECKING:
    from nucs.fzn.model import FznModel

Handler = Callable[["FznModel", list[Term]], None]

# The widest value range of a global_cardinality: the parameters have two capacities per value of the range.
GCC_MAX_VALUE_NB = 1 << 20


def _is_const(model: "FznModel", term: Term) -> bool:
    """
    Returns whether a term resolves to a scalar integer constant.

    :param model: the model
    :type model: FznModel
    :param term: the term
    :type term: Term

    :return: True if the term is a constant
    :rtype: bool
    """
    if isinstance(term, (bool, int)):
        return True
    return isinstance(term, Id) and term.name in model.consts and isinstance(model.consts[term.name], int)


def _post_linear(
    model: "FznModel",
    coeffs: list[int],
    variables: list[int],
    c: int,
    alg_general: int,
    sum_pos: int,
    sum_neg: int,
) -> None:
    """
    Posts sum(a_i * x_i) {=, <=, >=} c. When all the coefficients are 1 (or -1), it is a plain sum: the cheaper sum_pos
    with c (or sum_neg with -c) is used.

    :param model: the model
    :type model: FznModel
    :param coeffs: the coefficients
    :type coeffs: List[int]
    :param variables: the variable indices
    :type variables: List[int]
    :param c: the right-hand side constant
    :type c: int
    :param alg_general: the general coefficient propagator id
    :type alg_general: int
    :param sum_pos: the unit-coefficient propagator id for all coefficients equal to 1
    :type sum_pos: int
    :param sum_neg: the unit-coefficient propagator id for all coefficients equal to -1
    :type sum_neg: int
    """
    if coeffs and all(a == 1 for a in coeffs):
        model.problem.add_propagator(sum_pos, variables, [c])
    elif coeffs and all(a == -1 for a in coeffs):
        model.problem.add_propagator(sum_neg, variables, [-c])
    else:
        model.problem.add_propagator(alg_general, variables, coeffs + [c])


def _int_lin_eq(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_lin_eq(a, x, c)`` as the linear equality sum(a_i * x_i) = c.
    """
    _post_linear(
        model,
        model.int_list_of(args[0]),
        model.var_list_of(args[1]),
        model.const_of(args[2]),
        ALG_LINEAR_EQ_C,
        ALG_SUM_EQ_C,
        ALG_SUM_EQ_C,
    )


def _bool_lin_eq(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``bool_lin_eq(a, b, c)`` as sum(a_i * b_i) = c, where c is a variable.

    All-1 is the plain sum sum(b_i) = c, and all-(-1) is sum(b_i) + c = 0. Unlike ``int_lin_eq``, c is a variable, so it
    cannot be negated.
    """
    coeffs = model.int_list_of(args[0])
    variables = model.var_list_of(args[1])
    c = model.var_index_of(args[2])
    if coeffs and all(a == 1 for a in coeffs):
        # a count of true booleans: the cheaper sum propagator
        model.problem.add_propagator(ALG_SUM_EQ, variables + [c])
    elif coeffs and all(a == -1 for a in coeffs):  # -sum(b_i) = c  ==  sum(b_i) + c = 0
        model.problem.add_propagator(ALG_SUM_EQ_C, variables + [c], [0])
    else:
        model.problem.add_propagator(ALG_LINEAR_EQ_C, variables + [c], coeffs + [-1, 0])


def _int_lin_le(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_lin_le(a, x, c)`` as the linear inequality sum(a_i * x_i) <= c.
    """
    _post_linear(
        model,
        model.int_list_of(args[0]),
        model.var_list_of(args[1]),
        model.const_of(args[2]),
        ALG_LINEAR_LEQ_C,
        ALG_SUM_LEQ_C,
        ALG_SUM_GEQ_C,
    )


def _int_lin_ne(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_lin_ne(a, x, c)`` as the linear disequality sum(a_i * x_i) != c.
    """
    coeffs = model.int_list_of(args[0])
    variables = model.var_list_of(args[1])
    model.problem.add_propagator(ALG_LINEAR_NEQ_C, variables, coeffs + [model.const_of(args[2])])


def _aux_lin_sum(model: "FznModel", coeffs: list[int], variables: list[int]) -> int:
    """
    Creates a variable s = sum(a_i * x_i) and returns its index, to reduce a reified linear constraint to one variable.
    """
    lo = hi = 0
    for a, v in zip(coeffs, variables):
        v_min, v_max = model.problem.domains[v]
        if a >= 0:
            lo += a * v_min
            hi += a * v_max
        else:
            lo += a * v_max
            hi += a * v_min
    s = model.problem.add_variable((lo, hi))
    if all(a == 1 for a in coeffs):
        # a plain sum: the cheaper sum propagator
        model.problem.add_propagator(ALG_SUM_EQ, variables + [s])
    else:
        model.problem.add_propagator(ALG_LINEAR_EQ_C, variables + [s], coeffs + [-1, 0])
    return s


def _unit_rhs(coeffs: list[int], c: int) -> int | None:
    """
    Returns the right-hand side of x {=, !=} rhs when a one-term unit linear over ``c`` reduces to it, or None.

    With a = [1] the term is x, with a = [-1] it is -x, so the constraint compares x with c or -c, with a
    constant-operand propagator and no sum variable.

    :param coeffs: the coefficients
    :type coeffs: List[int]
    :param c: the right-hand side constant
    :type c: int

    :return: the right-hand side for x, or None if the shape is not a unit-coefficient singleton
    :rtype: Optional[int]
    """
    if coeffs == [1]:
        return c
    if coeffs == [-1]:
        return -c
    return None


def _int_lin_eq_reif(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_lin_eq_reif(a, x, c, r)`` as r <=> sum(a_i * x_i) = c.

    A one-term unit linear is posted as r <=> x = c; the other shapes use a sum variable.
    """
    coeffs = model.int_list_of(args[0])
    variables = model.var_list_of(args[1])
    c = model.const_of(args[2])
    r = model.var_index_of(args[3])
    rhs = _unit_rhs(coeffs, c)
    if rhs is not None:
        model.problem.add_propagator(ALG_EQ_C_REIF, [r, variables[0]], [rhs])
    else:
        model.problem.add_propagator(ALG_EQ_C_REIF, [r, _aux_lin_sum(model, coeffs, variables)], [c])


def _int_lin_le_reif(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_lin_le_reif(a, x, c, r)`` as r <=> sum(a_i * x_i) <= c.

    A one-term unit linear and the difference pattern ([1, -1] or [-1, 1]), both frequent, are posted directly with
    ALG_LEQ_C_REIF; the other shapes use a sum variable.
    """
    coeffs = model.int_list_of(args[0])
    variables = model.var_list_of(args[1])
    c = model.const_of(args[2])
    r = model.var_index_of(args[3])
    if coeffs == [1]:  # r <=> x <= c
        model.problem.add_propagator(ALG_LEQ_C_REIF, [r, variables[0], model.var_index_of(0)], [c])
    elif coeffs == [-1]:  # r <=> -x <= c  ==  r <=> 0 <= x + c
        model.problem.add_propagator(ALG_LEQ_C_REIF, [r, model.var_index_of(0), variables[0]], [c])
    elif coeffs == [1, -1]:  # r <=> x - y <= c  ==  r <=> x <= y + c
        model.problem.add_propagator(ALG_LEQ_C_REIF, [r, variables[0], variables[1]], [c])
    elif coeffs == [-1, 1]:  # r <=> y - x <= c  ==  r <=> y <= x + c
        model.problem.add_propagator(ALG_LEQ_C_REIF, [r, variables[1], variables[0]], [c])
    else:
        s = _aux_lin_sum(model, coeffs, variables)
        model.problem.add_propagator(ALG_LEQ_C_REIF, [r, s, model.var_index_of(args[2])], [0])


def _int_lin_ne_reif(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_lin_ne_reif(a, x, c, r)`` as r <=> sum(a_i * x_i) != c.

    A one-term unit linear is posted as r <=> x != c; the other shapes use a sum variable.
    """
    coeffs = model.int_list_of(args[0])
    variables = model.var_list_of(args[1])
    c = model.const_of(args[2])
    r = model.var_index_of(args[3])
    rhs = _unit_rhs(coeffs, c)
    if rhs is not None:
        model.problem.add_propagator(ALG_NEQ_C_REIF, [r, variables[0]], [rhs])
    else:
        model.problem.add_propagator(ALG_NEQ_C_REIF, [r, _aux_lin_sum(model, coeffs, variables)], [c])


def _int_lin_ge(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_lin_ge(a, x, c)`` as the linear inequality sum(a_i * x_i) >= c.
    """
    _post_linear(
        model,
        model.int_list_of(args[0]),
        model.var_list_of(args[1]),
        model.const_of(args[2]),
        ALG_LINEAR_GEQ_C,
        ALG_SUM_GEQ_C,
        ALG_SUM_LEQ_C,
    )


def _int_lin_ge_reif(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_lin_ge_reif(a, x, c, r)`` as r <=> sum(a_i * x_i) >= c.

    A one-term unit linear and the difference pattern ([1, -1] or [-1, 1]) are posted directly with ALG_LEQ_C_REIF; the
    other shapes use a sum variable.
    """
    coeffs = model.int_list_of(args[0])
    variables = model.var_list_of(args[1])
    c = model.const_of(args[2])
    r = model.var_index_of(args[3])
    if coeffs == [1]:  # r <=> x >= c  ==  r <=> 0 <= x - c
        model.problem.add_propagator(ALG_LEQ_C_REIF, [r, model.var_index_of(0), variables[0]], [-c])
    elif coeffs == [-1]:  # r <=> -x >= c  ==  r <=> x <= -c
        model.problem.add_propagator(ALG_LEQ_C_REIF, [r, variables[0], model.var_index_of(0)], [-c])
    elif coeffs == [1, -1]:  # r <=> x - y >= c  ==  r <=> y <= x - c
        model.problem.add_propagator(ALG_LEQ_C_REIF, [r, variables[1], variables[0]], [-c])
    elif coeffs == [-1, 1]:  # r <=> y - x >= c  ==  r <=> x <= y - c
        model.problem.add_propagator(ALG_LEQ_C_REIF, [r, variables[0], variables[1]], [-c])
    else:
        s = _aux_lin_sum(model, coeffs, variables)
        model.problem.add_propagator(ALG_LEQ_C_REIF, [r, model.var_index_of(args[2]), s], [0])


def _int_eq(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_eq(x, y)`` as x = y with ALG_EQ, a bound intersection of complexity 1, and not with the linear
    propagator of complexity n.
    """
    model.problem.add_propagator(ALG_EQ, [model.var_index_of(args[0]), model.var_index_of(args[1])])


def _int_eq_reif(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_eq_reif(a, b, r)`` as r <=> (a = b): b <=> x = c when an operand is a constant, else b <=> x = y.
    """
    reif = model.var_index_of(args[2])
    x = model.var_index_of(args[0])
    if _is_const(model, args[1]):
        model.problem.add_propagator(ALG_EQ_C_REIF, [reif, x], [model.const_of(args[1])])
    else:
        model.problem.add_propagator(ALG_EQ_REIF, [reif, x, model.var_index_of(args[1])])


def _bool2int(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``bool2int(b, x)`` as x = b; booleans are modelled as 0..1 integer variables.
    """
    model.problem.add_propagator(ALG_EQ, [model.var_index_of(args[1]), model.var_index_of(args[0])])


def _array_bool_and(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``array_bool_and(as, r)`` as the reification r <=> (and of the booleans in as).
    """
    variables = model.var_list_of(args[0]) + [model.var_index_of(args[1])]
    model.problem.add_propagator(ALG_AND_EQ, variables)


def _array_bool_or(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``array_bool_or(as, r)`` as r <=> (or of the booleans in as), i.e. r = max(as) over 0..1.
    """
    variables = model.var_list_of(args[0]) + [model.var_index_of(args[1])]
    model.problem.add_propagator(ALG_MAX_EQ, variables)


def _bool_or(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``bool_or(a, b, r)`` as r <=> (a or b), i.e. r = max(a, b) over 0..1.
    """
    model.problem.add_propagator(
        ALG_MAX_EQ, [model.var_index_of(args[0]), model.var_index_of(args[1]), model.var_index_of(args[2])]
    )


def _bool_clause(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``bool_clause(pos, neg)`` as the clause (or of pos) or (or of not neg).
    """
    _post_clause(model, model.var_list_of(args[0]), model.var_list_of(args[1]))


def _bool_and(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``bool_and(a, b, r)`` as the reification r <=> (a and b).
    """
    model.problem.add_propagator(
        ALG_AND_EQ, [model.var_index_of(args[0]), model.var_index_of(args[1]), model.var_index_of(args[2])]
    )


def _bool_not(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``bool_not(a, b)`` as a + b = 1.

    ALG_SUM_EQ_C skips the coefficients and reports entailment when one operand is bound; ALG_LINEAR_EQ_C waits for
    both.
    """
    model.problem.add_propagator(ALG_SUM_EQ_C, [model.var_index_of(args[0]), model.var_index_of(args[1])], [1])


def _bool_eq(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``bool_eq(a, b)`` as a = b.
    """
    model.problem.add_propagator(ALG_EQ, [model.var_index_of(args[0]), model.var_index_of(args[1])])


def _int_le(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_le(x, y)`` as x <= y.
    """
    model.problem.add_propagator(ALG_LEQ_C, [model.var_index_of(args[0]), model.var_index_of(args[1])], [0])


def _int_lt(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_lt(x, y)`` as x <= y - 1.
    """
    model.problem.add_propagator(ALG_LEQ_C, [model.var_index_of(args[0]), model.var_index_of(args[1])], [-1])


def _le_reif(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_le_reif(x, y, r)`` / ``bool_le_reif(x, y, r)`` as r <=> x <= y.
    """
    r = model.var_index_of(args[2])
    model.problem.add_propagator(ALG_LEQ_C_REIF, [r, model.var_index_of(args[0]), model.var_index_of(args[1])], [0])


def _lt_reif(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_lt_reif(x, y, r)`` / ``bool_lt_reif(x, y, r)`` as r <=> x <= y - 1.
    """
    r = model.var_index_of(args[2])
    model.problem.add_propagator(ALG_LEQ_C_REIF, [r, model.var_index_of(args[0]), model.var_index_of(args[1])], [-1])


def _ne_reif(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_ne_reif(x, y, r)`` and ``bool_xor(x, y, r)`` as r <=> x != y: r <=> x != c when an operand is a
    constant, else the var != var propagator.
    """
    r = model.var_index_of(args[2])
    if _is_const(model, args[1]):
        model.problem.add_propagator(ALG_NEQ_C_REIF, [r, model.var_index_of(args[0])], [model.const_of(args[1])])
    elif _is_const(model, args[0]):
        model.problem.add_propagator(ALG_NEQ_C_REIF, [r, model.var_index_of(args[1])], [model.const_of(args[0])])
    else:
        model.problem.add_propagator(ALG_NEQ_REIF, [r, model.var_index_of(args[0]), model.var_index_of(args[1])])


def _int_eq_imp(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_eq_imp(a, b, r)`` and ``bool_eq_imp(a, b, r)`` as r -> (a = b): r -> x = c when an operand is a
    constant, else r -> x = y.
    """
    reif = model.var_index_of(args[2])
    if _is_const(model, args[1]):
        model.problem.add_propagator(ALG_EQ_C_IMP, [reif, model.var_index_of(args[0])], [model.const_of(args[1])])
    elif _is_const(model, args[0]):
        model.problem.add_propagator(ALG_EQ_C_IMP, [reif, model.var_index_of(args[1])], [model.const_of(args[0])])
    else:
        model.problem.add_propagator(ALG_EQ_IMP, [reif, model.var_index_of(args[0]), model.var_index_of(args[1])])


def _int_lin_eq_imp(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_lin_eq_imp(a, x, c, r)`` as r -> (sum(a_i * x_i) = c), as ``int_lin_eq_reif`` with ALG_EQ_C_IMP.
    """
    coeffs = model.int_list_of(args[0])
    variables = model.var_list_of(args[1])
    c = model.const_of(args[2])
    r = model.var_index_of(args[3])
    rhs = _unit_rhs(coeffs, c)
    if rhs is not None:
        model.problem.add_propagator(ALG_EQ_C_IMP, [r, variables[0]], [rhs])
    else:
        model.problem.add_propagator(ALG_EQ_C_IMP, [r, _aux_lin_sum(model, coeffs, variables)], [c])


def _int_lin_le_imp(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_lin_le_imp(a, x, c, r)`` as r -> (sum(a_i * x_i) <= c), as ``int_lin_le_reif`` with ALG_LEQ_C_IMP.
    """
    coeffs = model.int_list_of(args[0])
    variables = model.var_list_of(args[1])
    c = model.const_of(args[2])
    r = model.var_index_of(args[3])
    if coeffs == [1]:  # r -> x <= c
        model.problem.add_propagator(ALG_LEQ_C_IMP, [r, variables[0], model.var_index_of(0)], [c])
    elif coeffs == [-1]:  # r -> -x <= c  ==  r -> 0 <= x + c
        model.problem.add_propagator(ALG_LEQ_C_IMP, [r, model.var_index_of(0), variables[0]], [c])
    elif coeffs == [1, -1]:  # r -> x - y <= c  ==  r -> x <= y + c
        model.problem.add_propagator(ALG_LEQ_C_IMP, [r, variables[0], variables[1]], [c])
    elif coeffs == [-1, 1]:  # r -> y - x <= c  ==  r -> y <= x + c
        model.problem.add_propagator(ALG_LEQ_C_IMP, [r, variables[1], variables[0]], [c])
    else:
        s = _aux_lin_sum(model, coeffs, variables)
        model.problem.add_propagator(ALG_LEQ_C_IMP, [r, s, model.var_index_of(args[2])], [0])


def _le_imp(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_le_imp(x, y, r)`` / ``bool_le_imp(x, y, r)`` as r -> (x <= y).
    """
    r = model.var_index_of(args[2])
    model.problem.add_propagator(ALG_LEQ_C_IMP, [r, model.var_index_of(args[0]), model.var_index_of(args[1])], [0])


def _ne_imp(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_ne_imp(x, y, r)`` and ``bool_xor_imp(x, y, r)`` as r -> (x != y): r -> x != c when an operand is a
    constant, else the var != var propagator.
    """
    r = model.var_index_of(args[2])
    if _is_const(model, args[1]):
        model.problem.add_propagator(ALG_NEQ_C_IMP, [r, model.var_index_of(args[0])], [model.const_of(args[1])])
    elif _is_const(model, args[0]):
        model.problem.add_propagator(ALG_NEQ_C_IMP, [r, model.var_index_of(args[1])], [model.const_of(args[0])])
    else:
        model.problem.add_propagator(ALG_NEQ_IMP, [r, model.var_index_of(args[0]), model.var_index_of(args[1])])


def _lt_imp(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_lt_imp(x, y, r)`` / ``bool_lt_imp(x, y, r)`` as r -> (x <= y - 1).
    """
    r = model.var_index_of(args[2])
    model.problem.add_propagator(ALG_LEQ_C_IMP, [r, model.var_index_of(args[0]), model.var_index_of(args[1])], [-1])


def _ge_imp(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_ge_imp(x, y, r)`` / ``bool_ge_imp(x, y, r)`` as r -> (y <= x).
    """
    r = model.var_index_of(args[2])
    model.problem.add_propagator(ALG_LEQ_C_IMP, [r, model.var_index_of(args[1]), model.var_index_of(args[0])], [0])


def _gt_imp(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_gt_imp(x, y, r)`` / ``bool_gt_imp(x, y, r)`` as r -> (y <= x - 1).
    """
    r = model.var_index_of(args[2])
    model.problem.add_propagator(ALG_LEQ_C_IMP, [r, model.var_index_of(args[1]), model.var_index_of(args[0])], [-1])


def _int_lin_ne_imp(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_lin_ne_imp(a, x, c, r)`` as r -> (sum(a_i * x_i) != c), as ``int_lin_ne_reif`` with ALG_NEQ_C_IMP.
    """
    coeffs = model.int_list_of(args[0])
    variables = model.var_list_of(args[1])
    c = model.const_of(args[2])
    r = model.var_index_of(args[3])
    rhs = _unit_rhs(coeffs, c)
    if rhs is not None:
        model.problem.add_propagator(ALG_NEQ_C_IMP, [r, variables[0]], [rhs])
    else:
        model.problem.add_propagator(ALG_NEQ_C_IMP, [r, _aux_lin_sum(model, coeffs, variables)], [c])


def _post_clause(model: "FznModel", pos: list[int], neg: list[int]) -> None:
    """
    Posts the clause (or of pos) or (or of not neg) as sum(pos) - sum(neg) >= 1 - len(neg).

    Through ``_post_linear``, so that a single-polarity clause uses the sum propagator.

    :param model: the model
    :type model: FznModel
    :param pos: the positive literals
    :type pos: list[int]
    :param neg: the negative literals
    :type neg: list[int]
    """
    coeffs = [1] * len(pos) + [-1] * len(neg)
    _post_linear(model, coeffs, pos + neg, 1 - len(neg), ALG_LINEAR_GEQ_C, ALG_SUM_GEQ_C, ALG_SUM_LEQ_C)


def _bool_clause_imp(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``bool_clause_imp(pos, neg, r)`` as the clause with not r added to neg: the half reification of a
    disjunction is a disjunction.
    """
    _post_clause(model, model.var_list_of(args[0]), model.var_list_of(args[1]) + [model.var_index_of(args[2])])


def _array_bool_or_imp(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``array_bool_or_imp(as, r)`` as r -> (or of as), i.e. the clause (or of as) or not r.
    """
    _post_clause(model, model.var_list_of(args[0]), [model.var_index_of(args[1])])


def _bool_or_imp(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``bool_or_imp(a, b, r)`` as r -> (a or b), i.e. the clause a or b or not r.
    """
    _post_clause(model, [model.var_index_of(args[0]), model.var_index_of(args[1])], [model.var_index_of(args[2])])


def _post_and_imp(model: "FznModel", variables: list[int], r: int) -> None:
    """
    Posts r -> (and of variables) as one r <= v per variable, which is as strong as a dedicated propagator.

    :param model: the model
    :type model: FznModel
    :param variables: the conjuncts
    :type variables: list[int]
    :param r: the implying boolean
    :type r: int
    """
    for variable in variables:
        model.problem.add_propagator(ALG_LEQ_C, [r, variable], [0])


def _array_bool_and_imp(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``array_bool_and_imp(as, r)`` as r -> (and of as).
    """
    _post_and_imp(model, model.var_list_of(args[0]), model.var_index_of(args[1]))


def _bool_and_imp(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``bool_and_imp(a, b, r)`` as r -> (a and b).
    """
    _post_and_imp(model, [model.var_index_of(args[0]), model.var_index_of(args[1])], model.var_index_of(args[2]))


def _int_ge(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_ge(x, y)`` as y <= x.
    """
    model.problem.add_propagator(ALG_LEQ_C, [model.var_index_of(args[1]), model.var_index_of(args[0])], [0])


def _int_gt(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_gt(x, y)`` as y <= x - 1.
    """
    model.problem.add_propagator(ALG_LEQ_C, [model.var_index_of(args[1]), model.var_index_of(args[0])], [-1])


def _ge_reif(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_ge_reif(x, y, r)`` / ``bool_ge_reif(x, y, r)`` as r <=> y <= x.
    """
    r = model.var_index_of(args[2])
    model.problem.add_propagator(ALG_LEQ_C_REIF, [r, model.var_index_of(args[1]), model.var_index_of(args[0])], [0])


def _gt_reif(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_gt_reif(x, y, r)`` / ``bool_gt_reif(x, y, r)`` as r <=> y <= x - 1.
    """
    r = model.var_index_of(args[2])
    model.problem.add_propagator(ALG_LEQ_C_REIF, [r, model.var_index_of(args[1]), model.var_index_of(args[0])], [-1])


def _bool_xor(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``bool_xor(a, b)`` as a != b and ``bool_xor(a, b, r)`` as the reification r <=> (a != b).
    """
    if len(args) == 3:
        _ne_reif(model, args)
    else:
        model.problem.add_propagator(ALG_NEQ, [model.var_index_of(args[0]), model.var_index_of(args[1])])


def _int_ne(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_ne(x, y)`` as x != y.
    """
    model.problem.add_propagator(ALG_NEQ, [model.var_index_of(args[0]), model.var_index_of(args[1])])


def _int_plus(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_plus(x, y, z)`` as x + y = z.
    """
    variables = [model.var_index_of(args[0]), model.var_index_of(args[1]), model.var_index_of(args[2])]
    model.problem.add_propagator(ALG_SUM_EQ, variables)


def _int_abs(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_abs(a, b)`` as abs(a) = b.
    """
    model.problem.add_propagator(ALG_ABS_EQ, [model.var_index_of(args[0]), model.var_index_of(args[1])])


def _int_times(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_times(x, y, z)`` as x * y = z: the constant-factor propagator when x or y is a constant, else the
    general propagator.
    """
    if _is_const(model, args[1]):
        model.problem.add_propagator(
            ALG_MUL_C_EQ, [model.var_index_of(args[0]), model.var_index_of(args[2])], [model.const_of(args[1])]
        )
    elif _is_const(model, args[0]):
        model.problem.add_propagator(
            ALG_MUL_C_EQ, [model.var_index_of(args[1]), model.var_index_of(args[2])], [model.const_of(args[0])]
        )
    else:
        model.problem.add_propagator(
            ALG_MUL_EQ, [model.var_index_of(args[0]), model.var_index_of(args[1]), model.var_index_of(args[2])]
        )


def _int_mod(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_mod(x, y, z)`` as x mod y = z (truncated division: the remainder has the sign of x), with the
    constant-modulus propagator when y is a constant.
    """
    if _is_const(model, args[1]):
        model.problem.add_propagator(
            ALG_MOD_C_EQ, [model.var_index_of(args[0]), model.var_index_of(args[2])], [model.const_of(args[1])]
        )
    else:
        model.problem.add_propagator(
            ALG_MOD_EQ, [model.var_index_of(args[0]), model.var_index_of(args[1]), model.var_index_of(args[2])]
        )


def _int_div(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_div(x, y, q)`` as x div y = q (truncated division: rounded toward zero), with the constant-divisor
    propagator when y is a constant, else a decomposition (see _int_div_variable).
    """
    if _is_const(model, args[1]):
        model.problem.add_propagator(
            ALG_DIV_C_EQ, [model.var_index_of(args[0]), model.var_index_of(args[2])], [model.const_of(args[1])]
        )
    else:
        _int_div_variable(model, model.var_index_of(args[0]), model.var_index_of(args[1]), model.var_index_of(args[2]))


def _int_div_variable(model: "FznModel", x: int, y: int, q: int) -> None:
    """
    Posts x div y = q for a variable divisor y: x = p + r with p = q * y, abs(x) = abs(p) + abs(r), and abs(r) < abs(y).
    The abs equation makes p and r have the sign of x, so the quotient rounds toward zero; abs(y) >= 1 forbids y = 0.
    Each new domain is within the bounds of x or y, so no product of bounds can pass int32.

    :param model: the model
    :type model: FznModel
    :param x: the index of the dividend
    :type x: int
    :param y: the index of the divisor
    :type y: int
    :param q: the index of the quotient
    :type q: int
    """
    x_min, x_max = (int(bound) for bound in model.problem.domains[x])
    y_min, y_max = (int(bound) for bound in model.problem.domains[y])
    x_abs = max(abs(x_min), abs(x_max))
    y_abs = max(abs(y_min), abs(y_max))
    r_abs = min(x_abs, max(y_abs - 1, 0))
    q_min, q_max = (int(bound) for bound in model.problem.domains[q])
    # r and p have the sign of x, and abs(p) <= abs(x)
    r = model.problem.add_variable((max(-r_abs, min(x_min, 0)), min(r_abs, max(x_max, 0))))
    p = model.problem.add_variable((min(x_min, 0), max(x_max, 0)))
    model.problem.add_propagator(ALG_MUL_EQ, [q, y, p])
    model.problem.add_propagator(ALG_SUM_EQ, [p, r, x])
    abs_x = model.problem.add_variable((0, x_abs))
    abs_p = model.problem.add_variable((0, x_abs))
    abs_r = model.problem.add_variable((0, r_abs))
    abs_y = model.problem.add_variable((1, max(y_abs, 1)))
    abs_q = model.problem.add_variable((0, max(abs(q_min), abs(q_max))))
    for variable, absolute in ((x, abs_x), (p, abs_p), (r, abs_r), (y, abs_y), (q, abs_q)):
        model.problem.add_propagator(ALG_ABS_EQ, [variable, absolute])
    model.problem.add_propagator(ALG_SUM_EQ, [abs_p, abs_r, abs_x])
    model.problem.add_propagator(ALG_LEQ_C, [abs_r, abs_y], [-1])
    # redundant: mul_eq bounds abs(q) also when y can be 0 or change sign
    model.problem.add_propagator(ALG_MUL_EQ, [abs_q, abs_y, abs_p])


def _int_max(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_max(x, y, z)`` as max(x, y) = z.
    """
    variables = [model.var_index_of(args[0]), model.var_index_of(args[1]), model.var_index_of(args[2])]
    model.problem.add_propagator(ALG_MAX_EQ, variables)


def _int_min(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_min(x, y, z)`` as min(x, y) = z.
    """
    variables = [model.var_index_of(args[0]), model.var_index_of(args[1]), model.var_index_of(args[2])]
    model.problem.add_propagator(ALG_MIN_EQ, variables)


def _array_int_maximum(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``array_int_maximum(m, x)`` as m = max(x).
    """
    model.problem.add_propagator(ALG_MAX_EQ, model.var_list_of(args[1]) + [model.var_index_of(args[0])])


def _array_int_minimum(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``array_int_minimum(m, x)`` as m = min(x).
    """
    model.problem.add_propagator(ALG_MIN_EQ, model.var_list_of(args[1]) + [model.var_index_of(args[0])])


def _maximum_arg(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``nucs_maximum_arg_int(xs, offset, idx)``: idx is the index of the first maximum of xs, and offset the index
    of xs[1].
    """
    variables = model.var_list_of(args[0]) + [model.var_index_of(args[2])]
    model.problem.add_propagator(ALG_ARG_MAX, variables, [model.const_of(args[1])])


def _minimum_arg(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``nucs_minimum_arg_int(xs, offset, idx)``: idx is the index of the first minimum of xs, and offset the index
    of xs[1].
    """
    variables = model.var_list_of(args[0]) + [model.var_index_of(args[2])]
    model.problem.add_propagator(ALG_ARG_MIN, variables, [model.const_of(args[1])])


def _count_eq(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``count_eq(x, y, c)`` as the number of x_i equal to y is c.
    """
    if _is_const(model, args[1]) and _is_const(model, args[2]):
        model.problem.add_propagator(
            ALG_COUNT_EQ_C, model.var_list_of(args[0]), [model.const_of(args[1]), model.const_of(args[2])]
        )
    else:
        _post_count(model, model.var_list_of(args[0]), args[1], model.var_index_of(args[2]))


def _count_geq(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``count_geq(x, y, c)``: c is at least the number of x_i equal to y, as MiniZinc defines it (``count(x, y) <=
    c``).
    """
    if _is_const(model, args[1]) and _is_const(model, args[2]):
        model.problem.add_propagator(
            ALG_COUNT_LEQ_C, model.var_list_of(args[0]), [model.const_of(args[1]), model.const_of(args[2])]
        )
    else:
        count = _new_count(model, args[0], args[1])
        model.problem.add_propagator(ALG_LEQ_C, [count, model.var_index_of(args[2])], [0])


def _count_leq(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``count_leq(x, y, c)``: c is at most the number of x_i equal to y, as MiniZinc defines it (``count(x, y) >=
    c``).
    """
    if _is_const(model, args[1]) and _is_const(model, args[2]):
        model.problem.add_propagator(
            ALG_COUNT_GEQ_C, model.var_list_of(args[0]), [model.const_of(args[1]), model.const_of(args[2])]
        )
    else:
        count = _new_count(model, args[0], args[1])
        model.problem.add_propagator(ALG_LEQ_C, [model.var_index_of(args[2]), count], [0])


def _new_count(model: "FznModel", x: Term, y: Term) -> int:
    """
    Adds a variable that is the number of x_i equal to y.

    :param model: the model
    :type model: FznModel
    :param x: the array
    :type x: Term
    :param y: the value, a constant or a variable
    :type y: Term

    :return: the index of the new variable
    :rtype: int
    """
    variables = model.var_list_of(x)
    count = model.problem.add_variable((0, len(variables)))
    _post_count(model, variables, y, count)
    return count


def _post_count(model: "FznModel", variables: list[int], y: Term, count: int) -> None:
    """
    Posts that a variable is the number of x_i equal to y: count_eq when y is a constant, else one reified equality per
    x_i and their sum.

    :param model: the model
    :type model: FznModel
    :param variables: the indices of the x_i
    :type variables: list[int]
    :param y: the value, a constant or a variable
    :type y: Term
    :param count: the index of the variable
    :type count: int
    """
    if _is_const(model, y):
        model.problem.add_propagator(ALG_COUNT_EQ, variables + [count], [model.const_of(y)])
        return
    value = model.var_index_of(y)
    equalities = []
    for variable in variables:
        equality = model.problem.add_variable((0, 1))
        model.problem.add_propagator(ALG_EQ_REIF, [equality, variable, value])
        equalities.append(equality)
    model.problem.add_propagator(ALG_SUM_EQ, equalities + [count])


def _disjunctive(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``nucs_disjunctive(s, d)``: tasks that start at ``s`` with the constant durations ``d`` do not overlap. The
    library emits it only with fixed durations.
    """
    model.problem.add_propagator(ALG_DISJUNCTIVE, model.var_list_of(args[0]), model.int_list_of(args[1]))


def _cumulative(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``nucs_cumulative(s, d, r, b)``: tasks that start at ``s`` with the constant durations ``d`` and demands
    ``r`` never exceed the capacity ``b``. The library emits it only with fixed durations, demands and capacity, which
    become the parameters in this order.
    """
    parameters = model.int_list_of(args[1]) + model.int_list_of(args[2]) + [model.const_of(args[3])]
    model.problem.add_propagator(ALG_CUMULATIVE, model.var_list_of(args[0]), parameters)


def _cumulative_var(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``nucs_cumulative_var(s, d, r, b)``: tasks that start at ``s`` with the variable durations ``d`` and
    constant demands ``r`` never exceed the capacity ``b``. The variables are the starts, then the durations; the
    parameters are the demands, then the capacity.
    """
    variables = model.var_list_of(args[0]) + model.var_list_of(args[1])
    parameters = model.int_list_of(args[2]) + [model.const_of(args[3])]
    model.problem.add_propagator(ALG_CUMULATIVE_VAR, variables, parameters)


def _diffn(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``nucs_diffn(x, y, dx, dy)``: rectangles with corners ``(x, y)`` and constant sizes ``(dx, dy)`` do not
    overlap. The library emits it only with fixed sizes.
    """
    variables = model.var_list_of(args[0]) + model.var_list_of(args[1])
    parameters = model.int_list_of(args[2]) + model.int_list_of(args[3])
    model.problem.add_propagator(ALG_DIFFN, variables, parameters)


def _nvalue(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``nvalue(n, x)`` as n being the number of distinct values taken by the array x.
    """
    variables = model.var_list_of(args[1]) + [model.var_index_of(args[0])]
    model.problem.add_propagator(ALG_NVALUE, variables)


def _regular(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``nucs_regular(x, Q, S, d, q0, F)``: the DFA with Q states, S symbols, the row-major transitions d (0 for
    none), the initial state q0 and the accepting states F accepts x. The parameters are Q, S, q0, d, then one accepting
    flag per state.
    """
    state_nb = model.const_of(args[1])
    accepting = set(model.set_values_of(args[5]))
    parameters = (
        [state_nb, model.const_of(args[2]), model.const_of(args[4])]
        + model.int_list_of(args[3])
        + [1 if q in accepting else 0 for q in range(1, state_nb + 1)]
    )
    model.problem.add_propagator(ALG_REGULAR, model.var_list_of(args[0]), parameters)


def _value_precede(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``value_precede_int(s, t, x)``: the value s must first occur before the value t in x.
    """
    model.problem.add_propagator(
        ALG_VALUE_PRECEDE, model.var_list_of(args[2]), [model.const_of(args[0]), model.const_of(args[1])]
    )


def _value_precede_chain(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``value_precede_chain_int(c, x)``: c[0], c[1], ... first occur in this order in x. One chain propagator does
    one pass; one value_precede per pair would each scan x again.
    """
    chain = model.int_list_of(args[0])
    variables = model.var_list_of(args[1])
    if len(chain) < 2:
        return
    if len(set(chain)) < len(chain) or max(chain) - min(chain) >= 4 * len(chain):
        # repeated values, or a value table too sparse to index: one value_precede per pair
        for i in range(len(chain) - 1):
            model.problem.add_propagator(ALG_VALUE_PRECEDE, variables, [chain[i], chain[i + 1]])
        return
    model.problem.add_propagator(ALG_VALUE_PRECEDE_CHAIN, variables, value_precede_chain_parameters(chain))


def _all_different(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``all_different_int(x)``.
    """
    model.problem.add_propagator(ALG_ALLDIFFERENT, model.var_list_of(args[0]))


def _bin_packing_load(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``nucs_bin_packing_load(load, bin, w, offset)``: load[j] is the sum of the weights of the items whose bin is
    the j-th label. The loads come first, then the bins; the offset (the label of the first load, from the index set of
    load, because the flattening reindexes the array but not the bin values) comes before the weights.
    """
    loads = model.var_list_of(args[0])
    bins = model.var_list_of(args[1])
    weights = model.int_list_of(args[2])
    model.problem.add_propagator(ALG_BIN_PACKING_LOAD, loads + bins, [model.const_of(args[3]), *weights])


def _increasing(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``increasing_int(x)`` as x_i <= x_{i+1} for all i.
    """
    model.problem.add_propagator(ALG_INCREASING, model.var_list_of(args[0]))


def _strictly_increasing(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``strictly_increasing_int(x)`` as x_i < x_{i+1} for all i.
    """
    model.problem.add_propagator(ALG_STRICTLY_INCREASING, model.var_list_of(args[0]))


def _decreasing(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``decreasing_int(x)`` as x_i >= x_{i+1} for all i, i.e. increasing over the reversed list.
    """
    model.problem.add_propagator(ALG_INCREASING, model.var_list_of(args[0])[::-1])


def _strictly_decreasing(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``strictly_decreasing_int(x)`` as x_i > x_{i+1} for all i, i.e. strictly increasing over the
    reversed list.
    """
    model.problem.add_propagator(ALG_STRICTLY_INCREASING, model.var_list_of(args[0])[::-1])


def _circuit(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``nucs_circuit(x, offset)``: the successors x, with the labels ``offset``, ``offset + 1``, ..., form one
    Hamiltonian circuit. An alldifferent plus CIRCUIT_CHAINS, which takes the offset as a parameter, so x needs no
    shifted copy.
    """
    succ = model.var_list_of(args[0])
    model.problem.add_propagator(ALG_ALLDIFFERENT, succ)
    model.problem.add_propagator(ALG_CIRCUIT_CHAINS, succ, [model.const_of(args[1])])


def _subcircuit(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``nucs_subcircuit(x, offset)``: the nodes with x[i] != i form one circuit and the others are self-loops. An
    alldifferent plus SUBCIRCUIT, which takes the offset as a parameter.
    """
    succ = model.var_list_of(args[0])
    model.problem.add_propagator(ALG_ALLDIFFERENT, succ)
    model.problem.add_propagator(ALG_SUBCIRCUIT, succ, [model.const_of(args[1])])


def _inverse(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``nucs_inverse(f, invf, f_value_offset, invf_value_offset)`` as f[i] = j <=> invf[j] = i. The propagator
    takes the two numberings as parameters. An alldifferent on each array adds Hall pruning.
    """
    f = model.var_list_of(args[0])
    invf = model.var_list_of(args[1])
    model.problem.add_propagator(ALG_ALLDIFFERENT, f)
    model.problem.add_propagator(ALG_ALLDIFFERENT, invf)
    model.problem.add_propagator(ALG_INVERSE, f + invf, [model.const_of(args[2]), model.const_of(args[3])])


def _lex_lesseq(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``lex_lesseq_int(x, y)`` as x <=_lex y.
    """
    _post_lex(model, args, False)


def _lex_less(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``lex_less_int(x, y)`` as x <_lex y. MiniZinc writes lex_greater(x, y) as lex_less(y, x).
    """
    _post_lex(model, args, True)


def _post_lex(model: "FznModel", args: list[Term], strict: bool) -> None:
    """
    Adds lexleq over the first m elements of x and of y, where m is the length of the shorter array. When these elements
    are equal, the lengths decide: x is before y when x is shorter, or when the lengths are equal and the order is not
    strict. When this tie is false, the two prefixes get the sentinels 1 and 0, and equal prefixes give 1 <= 0. The
    arrays can have different lengths: the lexleq propagator cuts its variables in two halves of the same length.

    :param model: the model
    :type model: FznModel
    :param args: the arrays x and y
    :type args: list[Term]
    :param strict: whether the order is strict (lex_less)
    :type strict: bool
    """
    x = model.var_list_of(args[0])
    y = model.var_list_of(args[1])
    m = min(len(x), len(y))
    if len(x) < len(y) or (len(x) == len(y) and not strict):
        if m > 0:
            model.problem.add_propagator(ALG_LEXLEQ, x[:m] + y[:m])
    else:
        model.problem.add_propagator(ALG_LEXLEQ, x[:m] + [model.var_index_of(1)] + y[:m] + [model.var_index_of(0)])


def _if_then_else(model: "FznModel", args: list[Term]) -> None:
    """
    Handles the four ``if_then_else`` builtins (c, x, y) as y = x[k], where k is the first index with c[k] true (the
    else branch has a true condition). The conditions, the values and y go to IF_THEN_ELSE in one array; a constant
    becomes a fixed variable.
    """
    conditions = model.var_list_of(args[0])
    values = model.var_list_of(args[1])
    model.problem.add_propagator(ALG_IF_THEN_ELSE, conditions + values + [model.var_index_of(args[2])])


def _table_int(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``table_int(x, t)``: each tuple of x is a row of t. FlatZinc flattens the table row-major, which is the
    layout of RELATION.
    """
    variables = model.var_list_of(args[0])
    model.problem.add_propagator(ALG_RELATION, variables, model.int_list_of(args[1]))


def _set_in(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``set_in(x, S)`` as x being a member of the set S (a ``{..}`` literal or a ``lo..hi`` range).
    """
    model.problem.add_propagator(ALG_MEMBER, [model.var_index_of(args[0])], model.set_values_of(args[1]))


def _member_int(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``member_int(A, y)``: y is one of the constants of A, as ``set_in`` does.

    The MiniZinc library has only the overload over variables; the NuCS library adds the constant one.
    """
    model.problem.add_propagator(ALG_MEMBER, [model.var_index_of(args[1])], sorted(set(model.int_list_of(args[0]))))


def _set_in_reif(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``set_in_reif(x, S, b)`` as b <=> (x in S), for a constant set S.

    S is first restricted to the domain of x, which can make a sparse set a range, or empty (b is then fixed). The rest
    becomes an equality for a singleton, lo <= x <= hi for a range, else MEMBER_REIF.

    When a range end is outside the domain of x, one comparison is sufficient (b <=> x <= hi when x >= lo holds);
    MiniZinc often emits this shape. A range uses comparisons, which are O(1), and not MEMBER_REIF, whose cost grows
    with the values.
    """
    _post_member_reif(model, model.var_index_of(args[0]), model.set_values_of(args[1]), model.var_index_of(args[2]))


def _member_int_reif(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``member_int_reif(A, y, b)`` as b <=> (y in A), for constants A, as ``set_in_reif`` does.

    The MiniZinc library has only the overload over variables: one reified equality per element and a reified
    disjunction, which also forces full reification on the other uses of these literals. The NuCS library adds the
    constant overload.
    """
    _post_member_reif(
        model,
        model.var_index_of(args[1]),
        sorted(set(model.int_list_of(args[0]))),
        model.var_index_of(args[2]),
    )


def _post_member_reif(model: "FznModel", x: int, values: list[int], b: int) -> None:
    """
    Posts b <=> (x in values) with the cheapest encoding, as described for ``set_in_reif``.

    :param model: the model
    :type model: FznModel
    :param x: the variable
    :type x: int
    :param values: the allowed values, sorted and without duplicates
    :type values: list[int]
    :param b: the reified boolean
    :type b: int
    """
    x_min, x_max = model.problem.domains[x]
    values = [value for value in values if x_min <= value <= x_max]
    if not values:  # x is never in the set, so b is false
        model.problem.add_propagator(ALG_LEQ_C, [b, model.var_index_of(0)], [0])
        return
    if len(values) == 1:  # b <=> x == v
        model.problem.add_propagator(ALG_EQ_C_REIF, [b, x], [values[0]])
        return
    lo, hi = values[0], values[-1]
    if hi - lo + 1 == len(values):  # contiguous range: b <=> (lo <= x) and (x <= hi)
        if lo <= x_min and x_max <= hi:  # x is always in the range, so b is true
            model.problem.add_propagator(ALG_EQ, [b, model.var_index_of(1)])
        elif lo <= x_min:  # lo <= x always holds: b <=> x <= hi
            model.problem.add_propagator(ALG_LEQ_C_REIF, [b, x, model.var_index_of(hi)], [0])
        elif x_max <= hi:  # x <= hi always holds: b <=> lo <= x
            model.problem.add_propagator(ALG_LEQ_C_REIF, [b, model.var_index_of(lo), x], [0])
        else:
            b_ge = model.problem.add_variable((0, 1))
            b_le = model.problem.add_variable((0, 1))
            model.problem.add_propagator(ALG_LEQ_C_REIF, [b_ge, model.var_index_of(lo), x], [0])
            model.problem.add_propagator(ALG_LEQ_C_REIF, [b_le, x, model.var_index_of(hi)], [0])
            model.problem.add_propagator(ALG_AND_EQ, [b_ge, b_le, b])
        return
    model.problem.add_propagator(ALG_MEMBER_REIF, [b, x], values)  # non-contiguous set


def _set_in_imp(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``set_in_imp(x, S, b)`` as b -> (x in S), for a constant set S, with the encodings of ``set_in_reif`` in one
    direction.
    """
    _post_member_imp(model, model.var_index_of(args[0]), model.set_values_of(args[1]), model.var_index_of(args[2]))


def _member_int_imp(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``member_int_imp(A, y, b)`` as b -> (y in A), for constants A, as ``set_in_imp`` does.
    """
    _post_member_imp(
        model,
        model.var_index_of(args[1]),
        sorted(set(model.int_list_of(args[0]))),
        model.var_index_of(args[2]),
    )


def _post_member_imp(model: "FznModel", x: int, values: list[int], b: int) -> None:
    """
    Posts b -> (x in values) with the cheapest encoding.

    When x is always in the set, nothing is posted; a range needs no new booleans: (b -> lo <= x) and (b -> x <= hi).

    :param model: the model
    :type model: FznModel
    :param x: the variable
    :type x: int
    :param values: the allowed values, sorted and without duplicates
    :type values: list[int]
    :param b: the implying boolean
    :type b: int
    """
    x_min, x_max = model.problem.domains[x]
    values = [value for value in values if x_min <= value <= x_max]
    if not values:  # x is never in the set, so b is false
        model.problem.add_propagator(ALG_LEQ_C, [b, model.var_index_of(0)], [0])
        return
    if len(values) == 1:  # b -> x == v
        model.problem.add_propagator(ALG_EQ_C_IMP, [b, x], [values[0]])
        return
    lo, hi = values[0], values[-1]
    if hi - lo + 1 == len(values):  # contiguous range: b -> lo <= x, b -> x <= hi
        if lo > x_min:
            model.problem.add_propagator(ALG_LEQ_C_IMP, [b, model.var_index_of(lo), x], [0])
        if x_max > hi:
            model.problem.add_propagator(ALG_LEQ_C_IMP, [b, x, model.var_index_of(hi)], [0])
        return
    model.problem.add_propagator(ALG_MEMBER_IMP, [b, x], values)  # non-contiguous set


def _is_one_based(model: "FznModel", index: int) -> bool:
    """
    Returns whether a 1-based FlatZinc element index can address a padded array directly.

    The element propagators clamp the index, so an unreachable entry at position 0 lets the 1-based index address the
    array, with no 0-based index and no shift. This is sound only when the index cannot be 0.

    :param model: the model
    :type model: FznModel
    :param index: the index variable
    :type index: int

    :return: True if the index is guaranteed to be at least 1
    :rtype: bool
    """
    return bool(model.problem.domains[index][0] >= 1)


def _array_int_element(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``array_int_element(i, A, c)`` as A[i] = c, for constants A and a 1-based i.

    When i cannot be 0, A gets an unreachable first entry; else a shifted 0-based index is created.
    """
    index = model.var_index_of(args[0])
    array = model.int_list_of(args[1])
    value = model.var_index_of(args[2])
    if array and _is_one_based(model, index):
        model.problem.add_propagator(ALG_ELEMENT_EQ, [index, value], [array[0], *array])
        return
    index0 = model.problem.add_variable((0, len(array) - 1))
    model.problem.add_propagator(ALG_ADD_C_EQ, [index, index0], [-1])
    model.problem.add_propagator(ALG_ELEMENT_EQ, [index0, value], array)


def _array_var_int_element(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``array_var_int_element(i, X, c)`` as X[i] = c, for variables X and a 1-based i.

    As for ``array_int_element``, with a constant variable as the padding: a repeat of X[0] would put the same variable
    twice in one propagator.
    """
    index = model.var_index_of(args[0])
    array = model.var_list_of(args[1])
    if array and _is_one_based(model, index):
        padded = [model.var_index_of(0), *array]
        if _is_const(model, args[2]):
            model.problem.add_propagator(ALG_ELEMENT_L_EQ_C, padded + [index], [model.const_of(args[2])])
        else:
            model.problem.add_propagator(ALG_ELEMENT_L_EQ, padded + [index, model.var_index_of(args[2])])
        return
    index0 = model.problem.add_variable((0, len(array) - 1))
    model.problem.add_propagator(ALG_ADD_C_EQ, [index, index0], [-1])
    if _is_const(model, args[2]):
        model.problem.add_propagator(ALG_ELEMENT_L_EQ_C, array + [index0], [model.const_of(args[2])])
    else:
        model.problem.add_propagator(ALG_ELEMENT_L_EQ, array + [index0, model.var_index_of(args[2])])


def _global_cardinality_low_up(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``global_cardinality_low_up(x, cover, lb, ub)``: ``cover[i]`` occurs in ``x`` between ``lb[i]`` and
    ``ub[i]`` times; the other values are free (``alldifferent_except_0`` leaves 0 free).

    The GCC propagator constrains each value of a contiguous range, so the range spans the cover and the domains, and
    each uncovered value gets the capacity ``[0, n]``.

    A plain ``var int`` would make this range, and the parameters, huge: a too-wide range is an error.
    """
    variables = model.var_list_of(args[0])
    cover = model.int_list_of(args[1])
    lb = model.int_list_of(args[2])
    ub = model.int_list_of(args[3])
    capacities = {value: (lb[i], ub[i]) for i, value in enumerate(cover)}
    n = len(variables)
    domains = model.problem.domains
    lo = min([min(cover)] + [domains[v][0] for v in variables])
    hi = max([max(cover)] + [domains[v][1] for v in variables])
    if hi - lo + 1 > GCC_MAX_VALUE_NB:
        raise FznUnsupportedError(
            f"global_cardinality over the value range {lo}..{hi} is not supported: NuCS's GCC propagator "
            f"constrains every value of a contiguous range, and this one spans {hi - lo + 1} values "
            f"(the limit is {GCC_MAX_VALUE_NB}). This usually comes from an unbounded 'var int' among the "
            "counted variables; give them an explicit domain, e.g. 'var 0..n: x'"
        )
    full_lb = [capacities[value][0] if value in capacities else 0 for value in range(lo, hi + 1)]
    full_ub = [capacities[value][1] if value in capacities else n for value in range(lo, hi + 1)]
    if all(bound == 0 for bound in full_lb) and all(bound >= n for bound in full_ub):
        # No value is required and no capacity is below the number of variables: each assignment satisfies the
        # constraint, so it is not posted.
        return
    model.problem.add_propagator(ALG_GCC, variables, [lo] + full_lb + full_ub)


BUILTINS: dict[str, Handler] = {
    "all_different_int": _all_different,
    "array_bool_and": _array_bool_and,
    "array_bool_and_imp": _array_bool_and_imp,
    "array_bool_element": _array_int_element,
    "array_bool_or": _array_bool_or,
    "array_bool_or_imp": _array_bool_or_imp,
    "array_int_element": _array_int_element,
    "array_int_maximum": _array_int_maximum,
    "array_int_minimum": _array_int_minimum,
    "array_var_bool_element": _array_var_int_element,
    "array_var_int_element": _array_var_int_element,
    "bool2int": _bool2int,
    "bool_and": _bool_and,
    "bool_and_imp": _bool_and_imp,
    "bool_clause": _bool_clause,
    "bool_clause_imp": _bool_clause_imp,
    "bool_eq": _bool_eq,
    "bool_eq_imp": _int_eq_imp,
    "bool_eq_reif": _int_eq_reif,
    "bool_ge_imp": _ge_imp,
    "bool_ge_reif": _ge_reif,
    "bool_gt_imp": _gt_imp,
    "bool_gt_reif": _gt_reif,
    "bool_le": _int_le,
    "bool_le_imp": _le_imp,
    "bool_le_reif": _le_reif,
    "bool_lin_eq": _bool_lin_eq,
    "bool_lin_le": _int_lin_le,
    "bool_lt": _int_lt,
    "bool_lt_imp": _lt_imp,
    "bool_lt_reif": _lt_reif,
    "bool_not": _bool_not,
    "bool_or": _bool_or,
    "bool_or_imp": _bool_or_imp,
    "bool_xor": _bool_xor,
    "bool_xor_imp": _ne_imp,
    "count_eq": _count_eq,
    "count_geq": _count_geq,
    "count_leq": _count_leq,
    "decreasing_int": _decreasing,
    "nucs_cumulative": _cumulative,
    "nucs_cumulative_var": _cumulative_var,
    "nucs_diffn": _diffn,
    "nucs_if_then_else_bool": _if_then_else,
    "nucs_if_then_else_int": _if_then_else,
    "nucs_if_then_else_var_bool": _if_then_else,
    "nucs_if_then_else_var_int": _if_then_else,
    "nucs_disjunctive": _disjunctive,
    "fzn_all_different_int": _all_different,
    "nucs_bin_packing_load": _bin_packing_load,
    "nucs_maximum_arg_int": _maximum_arg,
    "nucs_minimum_arg_int": _minimum_arg,
    "fzn_count_eq": _count_eq,
    "fzn_count_geq": _count_geq,
    "fzn_count_leq": _count_leq,
    "fzn_decreasing_int": _decreasing,
    "fzn_global_cardinality_low_up": _global_cardinality_low_up,
    "fzn_increasing_int": _increasing,
    "fzn_lex_less_int": _lex_less,
    "fzn_lex_lesseq_int": _lex_lesseq,
    "fzn_nvalue": _nvalue,
    "nucs_regular": _regular,
    "fzn_strictly_decreasing_int": _strictly_decreasing,
    "fzn_strictly_increasing_int": _strictly_increasing,
    "nucs_circuit": _circuit,
    "nucs_inverse": _inverse,
    "nucs_subcircuit": _subcircuit,
    "fzn_value_precede_chain_int": _value_precede_chain,
    "fzn_value_precede_int": _value_precede,
    "global_cardinality_low_up": _global_cardinality_low_up,
    "increasing_int": _increasing,
    "int_abs": _int_abs,
    "int_div": _int_div,
    "int_eq": _int_eq,
    "int_eq_imp": _int_eq_imp,
    "int_eq_reif": _int_eq_reif,
    "int_ge": _int_ge,
    "int_ge_imp": _ge_imp,
    "int_ge_reif": _ge_reif,
    "int_gt": _int_gt,
    "int_gt_imp": _gt_imp,
    "int_gt_reif": _gt_reif,
    "int_le": _int_le,
    "int_le_imp": _le_imp,
    "int_le_reif": _le_reif,
    "int_lin_eq": _int_lin_eq,
    "int_lin_eq_imp": _int_lin_eq_imp,
    "int_lin_eq_reif": _int_lin_eq_reif,
    "int_lin_ge": _int_lin_ge,
    "int_lin_ge_reif": _int_lin_ge_reif,
    "int_lin_le": _int_lin_le,
    "int_lin_le_imp": _int_lin_le_imp,
    "int_lin_le_reif": _int_lin_le_reif,
    "int_lin_ne": _int_lin_ne,
    "int_lin_ne_imp": _int_lin_ne_imp,
    "int_lin_ne_reif": _int_lin_ne_reif,
    "int_lt": _int_lt,
    "int_lt_imp": _lt_imp,
    "int_lt_reif": _lt_reif,
    "int_max": _int_max,
    "int_min": _int_min,
    "int_mod": _int_mod,
    "int_ne": _int_ne,
    "int_ne_imp": _ne_imp,
    "int_ne_reif": _ne_reif,
    "int_plus": _int_plus,
    "int_times": _int_times,
    "lex_less_int": _lex_less,
    "lex_lesseq_int": _lex_lesseq,
    "nucs_table_int": _table_int,
    "nvalue": _nvalue,
    "nucs_member_int": _member_int,
    "nucs_member_int_imp": _member_int_imp,
    "nucs_member_int_reif": _member_int_reif,
    "set_in": _set_in,
    "set_in_imp": _set_in_imp,
    "set_in_reif": _set_in_reif,
    "strictly_decreasing_int": _strictly_decreasing,
    "strictly_increasing_int": _strictly_increasing,
    "value_precede_chain_int": _value_precede_chain,
    "value_precede_int": _value_precede,
}
