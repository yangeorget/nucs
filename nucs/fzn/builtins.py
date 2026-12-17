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
The builtin dispatch registry: each FlatZinc builtin name maps to a handler that emits one or more NuCS
propagators onto the model's problem.

Adding coverage for a new builtin is a single entry here (and, if it relies on a brand-new propagator, the
``/add-propagator`` flow plus, for kept globals, one body-less predicate file in the globals library).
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

# The widest contiguous value range a global_cardinality is allowed to span: its propagator takes one lower
# and one upper capacity per value, so the parameter array grows with the range, not with the cover.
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
    Posts a linear constraint sum(a_i * x_i) {=, <=, >=} c. When every coefficient is 1 (resp. -1) the
    constraint is a plain sum, so the cheaper unit-coefficient propagator sum_pos with c (resp. sum_neg with
    -c, since sum(-x_i) <= c is sum(x_i) >= -c) is used instead of the general coefficient propagator.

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
    Handles ``bool_lin_eq(a, b, c)`` as the linear equality sum(a_i * b_i) = c. Unlike ``int_lin_eq``,
    the result c is a variable (the booleans b_i are 0/1 variables), so it is posted as sum = c.

    Both unit-coefficient shapes avoid the general coefficient propagator: all-1 is the plain sum
    sum(b_i) = c, and all-(-1) is -sum(b_i) = c, i.e. the b_i together with c summing to zero. The negated
    shape cannot reuse the all-1 propagator the way ``int_lin_eq`` does, because there the right-hand side is
    a constant that can simply be negated.
    """
    coeffs = model.int_list_of(args[0])
    variables = model.var_list_of(args[1])
    c = model.var_index_of(args[2])
    if coeffs and all(a == 1 for a in coeffs):
        # a plain count of true booleans: the cheaper unit-coefficient propagator (sum(b_i) = c)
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
    Creates an auxiliary variable s bound to sum(a_i * x_i) and returns its index. Used to reduce a
    reified linear constraint to a reification on a single variable.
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
        # a plain sum: the cheaper unit-coefficient propagator (sum(variables) = s)
        model.problem.add_propagator(ALG_SUM_EQ, variables + [s])
    else:
        model.problem.add_propagator(ALG_LINEAR_EQ_C, variables + [s], coeffs + [-1, 0])
    return s


def _unit_rhs(coeffs: list[int], c: int) -> int | None:
    """
    Returns the right-hand side of the single-variable constraint x {=, !=} rhs that a unit-coefficient
    arity-1 linear over ``c`` reduces to, or None when the shape does not reduce.

    A one-term linear sum(a_i * x_i) with a = [1] is x itself and with a = [-1] is -x, so the constraint
    becomes x against c, resp. -c. Reified builtins on that shape reduce to a constant-operand propagator
    with no auxiliary sum variable at all.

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

    A unit-coefficient singleton is posted directly as r <=> x = c with no auxiliary sum variable; other
    shapes go through one.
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

    The unit-coefficient singleton and the binary difference pattern (coefficients [1, -1] or [-1, 1]) -- both
    pervasive in flattened models -- are posted directly via ALG_LEQ_C_REIF with no auxiliary sum variable.
    Other shapes go through an auxiliary sum variable.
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

    A unit-coefficient singleton is posted directly as r <=> x != c with no auxiliary sum variable; other
    shapes go through one.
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
    Handles ``int_lin_ge_reif(a, x, c, r)`` as r <=> sum(a_i * x_i) >= c, i.e. r <=> c <= s.

    The unit-coefficient singleton and the binary difference pattern (coefficients [1, -1] or [-1, 1]) are
    posted directly via ALG_LEQ_C_REIF with no auxiliary sum variable; other shapes go through one.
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
    Handles ``int_eq(x, y)`` as x = y, via the dedicated equality propagator rather than the general linear
    one: ALG_EQ is a plain bound intersection (complexity 1) where ALG_LINEAR_EQ_C would run its coefficient
    fixpoint loop (complexity n) for the same constraint.
    """
    model.problem.add_propagator(ALG_EQ, [model.var_index_of(args[0]), model.var_index_of(args[1])])


def _int_eq_reif(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``int_eq_reif(a, b, r)`` as the reification r <=> (a = b), mapping onto b <=> x = c when b is a
    constant and onto b <=> x = y otherwise.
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
    Handles ``bool_not(a, b)`` as a + b = 1, i.e. b is the negation of a; booleans are 0..1 integers.

    Posted as a unit-coefficient sum rather than a general linear equality: ALG_SUM_EQ_C skips the
    coefficient arithmetic and reports entailment as soon as one operand is bound, where ALG_LINEAR_EQ_C
    waits for both.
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
    Handles ``int_ne_reif(x, y, r)`` / ``bool_xor(x, y, r)`` as r <=> x != y, using the constant-operand
    propagator r <=> x != c when one operand is constant and the general var != var propagator otherwise.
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
    Handles ``int_eq_imp(a, b, r)`` / ``bool_eq_imp(a, b, r)`` as the half-reification r -> (a = b), mapping
    onto r -> x = c when either operand is a constant and onto r -> x = y otherwise.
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
    Handles ``int_lin_eq_imp(a, x, c, r)`` as r -> (sum(a_i * x_i) = c).

    Mirrors ``int_lin_eq_reif`` but posts the one-directional ALG_EQ_C_IMP: a unit-coefficient singleton is
    posted directly as r -> x = c with no auxiliary sum variable; other shapes go through one.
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
    Handles ``int_lin_le_imp(a, x, c, r)`` as the half-reification r -> (sum(a_i * x_i) <= c).

    Mirrors ``int_lin_le_reif`` but posts the one-directional ALG_LEQ_C_IMP instead of ALG_LEQ_C_REIF: the
    unit-coefficient singleton and the binary difference pattern (coefficients [1, -1] or [-1, 1]) are posted
    directly with no auxiliary sum variable; other shapes go through one.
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
    Handles ``int_ne_imp(x, y, r)`` / ``bool_xor_imp(x, y, r)`` as r -> (x != y), using the constant-operand
    propagator r -> x != c when one operand is constant and the general var != var propagator otherwise.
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
    Handles ``int_lin_ne_imp(a, x, c, r)`` as r -> (sum(a_i * x_i) != c).

    Mirrors ``int_lin_ne_reif`` but posts the one-directional ALG_NEQ_C_IMP: a unit-coefficient singleton is
    posted directly as r -> x != c with no auxiliary sum variable; other shapes go through one.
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
    Posts the clause (or of pos) or (or of not neg) as the linear inequality sum(pos) - sum(neg) >= 1 - len(neg).

    Routed through ``_post_linear`` so that a single-polarity clause drops to the unit-coefficient sum
    propagator instead of the general linear one.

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
    Handles ``bool_clause_imp(pos, neg, r)`` as r -> clause, i.e. the plain clause with not r added to neg: the
    half-reification of a disjunction is itself a disjunction, so it needs neither an auxiliary variable nor a
    reified propagator.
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
    Posts r -> (and of variables) as one r <= v per variable: the half-reification of a conjunction splits into
    one binary implication per conjunct, which is as strong as a dedicated propagator.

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
    Handles ``int_times(x, y, z)`` as x * y = z, using the constant-factor propagator when x or y is a
    constant and the general var * var propagator otherwise.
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
    Handles ``int_mod(x, y, z)`` as x mod y = z (truncated division, the remainder takes the sign of x),
    using the bound-consistent constant-modulus propagator when the divisor y is a constant.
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
    Handles ``int_div(x, y, q)`` as x div y = q (truncated division, the quotient rounds toward zero), using
    the bound-consistent constant-divisor propagator when the divisor y is a constant, and a decomposition otherwise
    (see _int_div_variable).
    """
    if _is_const(model, args[1]):
        model.problem.add_propagator(
            ALG_DIV_C_EQ, [model.var_index_of(args[0]), model.var_index_of(args[2])], [model.const_of(args[1])]
        )
    else:
        _int_div_variable(model, model.var_index_of(args[0]), model.var_index_of(args[1]), model.var_index_of(args[2]))


def _int_div_variable(model: "FznModel", x: int, y: int, q: int) -> None:
    """
    Posts x div y = q for a variable divisor y: x = p + r with p = q * y, abs(x) = abs(p) + abs(r), and
    abs(r) < abs(y). With x = p + r, abs(x) = abs(p) + abs(r) holds when p and r have the sign of x or are 0: the
    remainder r has the sign of x, so the quotient rounds toward zero. The remainder is smaller than the divisor, so q
    is the quotient, and abs(y) >= 1 forbids y = 0. Each new domain is in the bounds of x or y: no product of bounds,
    which can go past int32.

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
    # redundant: on non-negative bounds, mul_eq bounds abs(q) also when y can be 0 or change sign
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
    Handles ``nucs_maximum_arg_int(xs, offset, idx)``: idx is the index of the first maximum of xs, where offset is
    the index of xs[1] in the model.
    """
    variables = model.var_list_of(args[0]) + [model.var_index_of(args[2])]
    model.problem.add_propagator(ALG_ARG_MAX, variables, [model.const_of(args[1])])


def _minimum_arg(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``nucs_minimum_arg_int(xs, offset, idx)``: idx is the index of the first minimum of xs, where offset is
    the index of xs[1] in the model.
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
    Handles ``count_geq(x, y, c)`` as c is at least the number of x_i equal to y, as MiniZinc defines it. MiniZinc
    posts ``count(x, y) <= c`` as ``count_geq(x, y, c)``.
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
    Handles ``count_leq(x, y, c)`` as c is at most the number of x_i equal to y, as MiniZinc defines it. MiniZinc
    posts ``count(x, y) >= c`` as ``count_leq(x, y, c)``.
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
    Posts that a variable is the number of x_i equal to y: count_eq when y is a constant, else one reified equality
    for each x_i and their sum.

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
    Handles ``nucs_disjunctive(s, d)``: tasks starting at ``s`` with constant durations ``d`` do not overlap.
    The globals library only emits this predicate when the durations are fixed, so they map directly to the
    propagator parameters.
    """
    model.problem.add_propagator(ALG_DISJUNCTIVE, model.var_list_of(args[0]), model.int_list_of(args[1]))


def _cumulative(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``nucs_cumulative(s, d, r, b)``: tasks starting at ``s`` with constant durations ``d`` and constant
    demands ``r`` never exceed the constant capacity ``b`` at any instant. The globals library only emits this
    predicate when the durations, demands and capacity are fixed, so they map directly to the propagator
    parameters: the durations, then the demands, then the capacity.
    """
    parameters = model.int_list_of(args[1]) + model.int_list_of(args[2]) + [model.const_of(args[3])]
    model.problem.add_propagator(ALG_CUMULATIVE, model.var_list_of(args[0]), parameters)


def _cumulative_var(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``nucs_cumulative_var(s, d, r, b)``: tasks starting at ``s`` with variable durations ``d`` and
    constant demands ``r`` never exceed the constant capacity ``b``. The starts come first, then the durations;
    the demands then the capacity are the parameters.
    """
    variables = model.var_list_of(args[0]) + model.var_list_of(args[1])
    parameters = model.int_list_of(args[2]) + [model.const_of(args[3])]
    model.problem.add_propagator(ALG_CUMULATIVE_VAR, variables, parameters)


def _diffn(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``nucs_diffn(x, y, dx, dy)``: rectangles with bottom-left corners ``(x, y)`` and constant sizes
    ``(dx, dy)`` do not overlap. The globals library only emits this predicate when the sizes are fixed, so
    they map directly to the propagator parameters; the x then y coordinate variables are concatenated.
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
    Handles ``nucs_regular(x, Q, S, d, q0, F)``: the sequence x is accepted by the DFA with Q states, S symbols,
    row-major transition table d (state q on symbol v goes to d[(q-1)*S + (v-1)], 0 meaning no transition),
    initial state q0 and accepting states F. The parameters pack Q, S, q0, then d, then one accepting flag per
    state.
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
    Handles ``value_precede_chain_int(c, x)``: the values c[0], c[1], ... must first occur in that order in
    x. One chain propagator filters all the pairs in a single pass, where one value_precede propagator per
    consecutive pair would each rescan x.
    """
    chain = model.int_list_of(args[0])
    variables = model.var_list_of(args[1])
    if len(chain) < 2:
        return
    if len(set(chain)) < len(chain) or max(chain) - min(chain) >= 4 * len(chain):
        # repeated values, or a value table too sparse to index: one value_precede per consecutive pair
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
    Handles ``nucs_bin_packing_load(load, bin, w, offset)``: load[j] is the sum of the weights w of the items
    whose bin variable equals the j-th bin label. The load variables come first, then the bin variables; the
    bin offset -- the label of the first load, which the globals library reads off load's index set because
    flattening reindexes the array but not the bin values -- leads the weight parameters.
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
    Handles ``nucs_circuit(x, offset)``: the successor array x, whose values are the node labels
    ``offset``, ``offset + 1``, ..., forms a single Hamiltonian circuit. A permutation (alldifferent) plus
    CIRCUIT_CHAINS enforce the circuit: the latter rules out, whenever a bound moves, the successors the fixed
    ones forbid -- a self-loop, a node whose predecessor is fixed to another, a chain's own start. The node
    numbering is passed straight to it, which is why no rebased copy of x is needed.
    """
    succ = model.var_list_of(args[0])
    model.problem.add_propagator(ALG_ALLDIFFERENT, succ)
    model.problem.add_propagator(ALG_CIRCUIT_CHAINS, succ, [model.const_of(args[1])])


def _subcircuit(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``nucs_subcircuit(x, offset)``: the successor array x, whose values are the node labels
    ``offset``, ``offset + 1``, ..., forms a sub-circuit -- the nodes with x[i] != i form a single circuit
    and the rest are self-loops (excluded). Like ``circuit``, a permutation (alldifferent) plus a
    self-loop-aware sub-circuit constraint enforce it, the latter taking the node numbering as a parameter.
    """
    succ = model.var_list_of(args[0])
    model.problem.add_propagator(ALG_ALLDIFFERENT, succ)
    model.problem.add_propagator(ALG_SUBCIRCUIT, succ, [model.const_of(args[1])])


def _inverse(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``nucs_inverse(f, invf, f_value_offset, invf_value_offset)`` as the channeling f[i] = j <=>
    invf[j] = i. Each array's values are the node labels of the other array's index set, so the channeling
    propagator takes the two numberings as parameters rather than requiring rebased copies. An alldifferent
    on each array is added for stronger (Hall) pruning than the channeling alone provides.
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
    variables = model.var_list_of(args[0]) + model.var_list_of(args[1])
    model.problem.add_propagator(ALG_LEXLEQ, variables)


def _lex_less(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``lex_less_int(x, y)`` as x <_lex y, reduced to a lexleq over sentinel-extended vectors:
    x <_lex y iff (x ++ [1]) <=_lex (y ++ [0]) (equal vectors fall to 1 <= 0, which is false).
    (MiniZinc lowers lex_greater(x, y) to lex_less(y, x), so this covers the strict greater case too.)
    """
    x = model.var_list_of(args[0])
    y = model.var_list_of(args[1])
    variables = x + [model.var_index_of(1)] + y + [model.var_index_of(0)]
    model.problem.add_propagator(ALG_LEXLEQ, variables)


def _if_then_else(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``if_then_else_int``, ``if_then_else_bool``, ``if_then_else_var_int`` and ``if_then_else_var_bool``
    (c, x, y) as y = x[k] where k is the smallest index with condition c[k] true (the else branch is a
    literal-true condition). The conditions then the values then y are passed to the IF_THEN_ELSE propagator in
    a single array; a constant value, and every value of the constant variants, becomes a fixed variable.
    """
    conditions = model.var_list_of(args[0])
    values = model.var_list_of(args[1])
    model.problem.add_propagator(ALG_IF_THEN_ELSE, conditions + values + [model.var_index_of(args[2])])


def _table_int(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``table_int(x, t)``: each tuple of x must be a row of the table t (an extensional constraint).
    The 2D table is flattened row-major in FlatZinc, so it lines up with the RELATION tuple layout.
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
    Handles ``member_int(A, y)`` as y being one of the constants in A, exactly as ``set_in`` handles the set of
    A's values.

    MiniZinc's standard library only has the overload over an array of variables, which decomposes into one
    half-reified equality per element and a clause over them; the NuCS library adds the constant overload.
    """
    model.problem.add_propagator(ALG_MEMBER, [model.var_index_of(args[1])], sorted(set(model.int_list_of(args[0]))))


def _set_in_reif(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``set_in_reif(x, S, b)`` as b <=> (x in S), where S is a constant set (a ``{..}`` literal or a
    ``lo..hi`` range).

    S is first restricted to x's declared domain: a value x can never take does not change the truth of
    x in S, and dropping it may turn a sparse set into a range (or empty it, fixing b). What remains reifies
    to a single equality when it is a singleton, to lo <= x <= hi when it is contiguous, and to the reified
    membership propagator otherwise.

    A contiguous range whose bounds fall outside x's domain reifies through one comparison instead of two:
    when x >= lo already holds, b <=> x <= hi -- and symmetrically -- which saves the two auxiliary booleans
    and the conjunction the two-sided encoding needs. MiniZinc emits exactly that shape whenever the range
    is anchored on one of the variable's bounds (``x in 0..k`` over a ``var 0..n``). A range is kept on the
    comparisons rather than handed to MEMBER_REIF because the propagator's cost grows with the number of
    allowed values it carries, where two comparisons stay O(1) however wide the range is.
    """
    _post_member_reif(model, model.var_index_of(args[0]), model.set_values_of(args[1]), model.var_index_of(args[2]))


def _member_int_reif(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``member_int_reif(A, y, b)`` as b <=> (y in A), where A is an array of constants, exactly as
    ``set_in_reif`` handles the set of A's values.

    MiniZinc's standard library only has the overload over an array of variables, decomposing it into one
    reified equality per element and a reified disjunction of them; the NuCS library adds the constant
    overload. Besides the propagators, that decomposition costs the other uses of those equality literals:
    MiniZinc shares a literal between its uses, so one use in the two-directional disjunction forces every use
    to be fully reified where a half-reification would have done.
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
    Handles ``set_in_imp(x, S, b)`` as b -> (x in S), where S is a constant set, with the encodings of
    ``set_in_reif`` made one-directional.
    """
    _post_member_imp(model, model.var_index_of(args[0]), model.set_values_of(args[1]), model.var_index_of(args[2]))


def _member_int_imp(model: "FznModel", args: list[Term]) -> None:
    """
    Handles ``member_int_imp(A, y, b)`` as b -> (y in A), where A is an array of constants, exactly as
    ``set_in_imp`` handles the set of A's values.
    """
    _post_member_imp(
        model,
        model.var_index_of(args[1]),
        sorted(set(model.int_list_of(args[0]))),
        model.var_index_of(args[2]),
    )


def _post_member_imp(model: "FznModel", x: int, values: list[int], b: int) -> None:
    """
    Posts b -> (x in values) with the cheapest encoding, the half-reified counterpart of ``_post_member_reif``.

    Two cases are cheaper than their fully-reified versions: when x is always in the set the implication holds
    for any b and nothing is posted, and a two-sided range needs no auxiliary booleans since
    b -> (lo <= x and x <= hi) is (b -> lo <= x) and (b -> x <= hi).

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
    Returns whether a FlatZinc element index can be used to address a padded array directly.

    The element propagators clamp the index to the bounds of the array they are given, so padding the array
    with an unreachable entry at position 0 lets the 1-based FlatZinc index address it as is, saving the
    auxiliary 0-based index and its shift propagator. This is only sound when the index cannot take the value
    0, which is what the declared domain is checked for.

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
    Handles ``array_int_element(i, A, c)`` as A[i] = c, where A is an array of constants and i is 1-based.

    When i cannot be 0, A is padded with an unreachable leading entry so that the 1-based index addresses it
    directly; otherwise an auxiliary 0-based index is created and shifted.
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
    Handles ``array_var_int_element(i, X, c)`` as X[i] = c, where X is an array of variables and i is 1-based.

    Like ``array_int_element``, an index that cannot be 0 addresses a padded array directly. The padding
    variable is a constant one rather than a repeat of X[0]: a propagator gathers its domains into a scratch
    buffer, so the same variable appearing twice in one propagator would have its two copies written back
    independently.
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
    Handles ``global_cardinality_low_up(x, cover, lb, ub)``: value ``cover[i]`` occurs in ``x`` between
    ``lb[i]`` and ``ub[i]`` times. Values not in the cover are unconstrained, and the variables may take
    them (e.g. ``alldifferent_except_0`` covers only the non-zero values, leaving 0 free).

    NuCS's GCC propagator works over a contiguous value range and constrains every value in it, so the
    cover alone is not enough: a value a variable can take but that is outside the cover would be wrongly
    forbidden. We therefore span the cover together with the variable domains into a contiguous range and
    give every uncovered value the unbounded capacity ``[0, n]`` (n = number of variables).

    Because that range follows the variable domains, a variable declared as a plain ``var int`` -- which the
    parser widens to a very large default interval -- would make the parameter array explode, so an
    unreasonably wide range is rejected rather than allocated.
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
        # No value is required and none is capped below the number of variables, so every assignment
        # satisfies the constraint. Posting it would add a global that can only ever be woken to conclude
        # nothing -- the shape MiniZinc produces whenever a cover's own capacities do not bite.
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
