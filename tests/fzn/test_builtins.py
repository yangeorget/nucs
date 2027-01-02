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
import itertools
import operator
import random
from collections.abc import Callable

import pytest

from nucs.fzn import builtins
from nucs.fzn.errors import FznParseError, FznUnsupportedError
from nucs.fzn.model import FznModel, build_model
from nucs.fzn.parser import parse
from nucs.propagators.propagators import (
    ALG_ABS_EQ,
    ALG_ADD_C_EQ,
    ALG_ALLDIFFERENT,
    ALG_CIRCUIT_CHAINS,
    ALG_CONNECTED,
    ALG_COUNT_EQ,
    ALG_COUNT_EQ_C,
    ALG_COUNT_GEQ_C,
    ALG_COUNT_LEQ_C,
    ALG_CUMULATIVE_ENERGY,
    ALG_CUMULATIVE_GENERAL,
    ALG_DIV_C_EQ,
    ALG_ELEMENT_EQ,
    ALG_ELEMENT_L_EQ,
    ALG_ELEMENT_L_EQ_C,
    ALG_EQ,
    ALG_EQ_C_IMP,
    ALG_EQ_C_REIF,
    ALG_EQ_REIF,
    ALG_GCC,
    ALG_INCREASING,
    ALG_INVERSE,
    ALG_LEQ_C,
    ALG_LEQ_C_IMP,
    ALG_LEQ_C_REIF,
    ALG_LEXLEQ,
    ALG_LINEAR_EQ_C,
    ALG_LINEAR_GEQ_C,
    ALG_MEMBER_IMP,
    ALG_MEMBER_REIF,
    ALG_MOD_C_EQ,
    ALG_MOD_EQ,
    ALG_MUL_C_EQ,
    ALG_MUL_EQ,
    ALG_NEQ_C_IMP,
    ALG_NEQ_C_REIF,
    ALG_NVALUE,
    ALG_RELATION,
    ALG_STRICTLY_INCREASING,
    ALG_SUBCIRCUIT,
    ALG_SUM_EQ,
    ALG_SUM_EQ_C,
    ALG_SUM_GEQ_C,
    ALG_SUM_LEQ_C,
    ALG_TREE,
    ALG_VALUE_PRECEDE,
    ALG_VALUE_PRECEDE_CHAIN,
)
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver
from nucs.statistics import STATS_IDX_SOLVER_CHOICE_NB
from tests.fzn.fzn_test import solve_fzn

# The comparisons that have a plain, a reified and a half-reified builtin.
COMPARISONS: dict[str, Callable[[int, int], bool]] = {
    "eq": operator.eq,
    "ne": operator.ne,
    "le": operator.le,
    "lt": operator.lt,
    "ge": operator.ge,
    "gt": operator.gt,
}

# The half-reified builtins over x, y in 0..3 and booleans a, b, each with the constraint C it implies.
HALF_REIFIED_BUILTINS = [
    ("int_eq_imp(2, x, r)", lambda v: v["x"] == 2),
    ("int_ne_imp(x, 2, r)", lambda v: v["x"] != 2),
    ("int_ne_imp(2, x, r)", lambda v: v["x"] != 2),
    ("int_ne_imp(x, y, r)", lambda v: v["x"] != v["y"]),
    ("int_lt_imp(x, y, r)", lambda v: v["x"] < v["y"]),
    ("int_ge_imp(x, y, r)", lambda v: v["x"] >= v["y"]),
    ("int_gt_imp(x, y, r)", lambda v: v["x"] > v["y"]),
    ("int_lin_ne_imp([2, 1], [x, y], 4, r)", lambda v: 2 * v["x"] + v["y"] != 4),
    ("int_lin_ne_imp([-1], [x], -2, r)", lambda v: v["x"] != 2),
    ("bool_eq_imp(a, b, r)", lambda v: v["a"] == v["b"]),
    ("bool_le_imp(a, b, r)", lambda v: v["a"] <= v["b"]),
    ("bool_lt_imp(a, b, r)", lambda v: v["a"] < v["b"]),
    ("bool_ge_imp(a, b, r)", lambda v: v["a"] >= v["b"]),
    ("bool_gt_imp(a, b, r)", lambda v: v["a"] > v["b"]),
    ("bool_xor_imp(a, b, r)", lambda v: v["a"] != v["b"]),
    ("bool_and_imp(a, b, r)", lambda v: v["a"] and v["b"]),
    ("bool_or_imp(a, b, r)", lambda v: v["a"] or v["b"]),
    ("array_bool_and_imp([a, b], r)", lambda v: v["a"] and v["b"]),
    ("array_bool_or_imp([a, b], r)", lambda v: v["a"] or v["b"]),
    ("bool_clause_imp([a], [b], r)", lambda v: v["a"] or not v["b"]),
    ("bool_clause_imp([], [a, b], r)", lambda v: not (v["a"] and v["b"])),
    ("set_in_imp(x, {0, 2}, r)", lambda v: v["x"] in (0, 2)),
    ("set_in_imp(x, {2}, r)", lambda v: v["x"] == 2),
    ("set_in_imp(x, {7}, r)", lambda v: False),
    ("set_in_imp(x, 1..2, r)", lambda v: 1 <= v["x"] <= 2),
    ("set_in_imp(x, 0..1, r)", lambda v: v["x"] <= 1),
    ("set_in_imp(x, 2..5, r)", lambda v: v["x"] >= 2),
    ("set_in_imp(x, -1..5, r)", lambda v: True),
    ("nucs_member_int_imp([3, 0, 3], x, r)", lambda v: v["x"] in (0, 3)),
]


class TestBuiltins:
    def test_build_model_mapping_propagators(self) -> None:
        model = build_model(
            parse(
                "var 0..9: x;\nvar 0..9: y;\n"
                "constraint int_lin_eq([2, 1], [x, y], 5);\n"  # non-unit coefficients -> general propagator
                "constraint int_le(x, y);\n"
                "constraint all_different_int([x, y]);\n"
                "solve satisfy;"
            )
        )
        algorithms = [prop[1] for prop in model.problem.propagators]
        assert algorithms == [ALG_LINEAR_EQ_C, ALG_LEQ_C, ALG_ALLDIFFERENT]
        # int_lin_eq([2,1], [x,y], 5) -> linear_eq_c with params coeffs + [c]
        assert model.problem.propagators[0][2] == [2, 1, 5]

    def test_build_model_unit_coefficient_linear_routes_to_sum(self) -> None:
        # all-1 coefficients use the cheaper plain-sum propagators (param is just [c], no coefficients)
        model = build_model(
            parse(
                "var 0..9: x;\nvar 0..9: y;\n"
                "constraint int_lin_eq([1, 1], [x, y], 5);\n"
                "constraint int_lin_le([1, 1], [x, y], 7);\n"
                "constraint int_lin_ge([1, 1], [x, y], 3);\n"
                "solve satisfy;"
            )
        )
        assert [prop[1] for prop in model.problem.propagators] == [ALG_SUM_EQ_C, ALG_SUM_LEQ_C, ALG_SUM_GEQ_C]
        assert [prop[2] for prop in model.problem.propagators] == [[5], [7], [3]]

    def test_build_model_negative_unit_coefficient_linear_routes_to_sum(self) -> None:
        # all-(-1) coefficients negate the constant and flip le<->ge: sum(-x) <= c  <=>  sum(x) >= -c
        model = build_model(
            parse(
                "var 0..9: x;\nvar 0..9: y;\n"
                "constraint int_lin_eq([-1, -1], [x, y], -5);\n"
                "constraint int_lin_le([-1, -1], [x, y], -3);\n"
                "solve satisfy;"
            )
        )
        assert [prop[1] for prop in model.problem.propagators] == [ALG_SUM_EQ_C, ALG_SUM_GEQ_C]
        assert [prop[2] for prop in model.problem.propagators] == [[5], [3]]

    @pytest.mark.parametrize(
        "coeffs,partial_sums,total",
        [
            # not wide: one propagator
            ([1] * 100, [], (ALG_SUM_EQ_C, [7])),
            ([2] * 99 + [3], [], (ALG_LINEAR_EQ_C, [2] * 99 + [3, 7])),
            # plain sums of 11 terms at most, and a plain sum of them
            ([1] * 101, [(ALG_SUM_EQ, 11)] * 9 + [(ALG_SUM_EQ, 2)], (ALG_SUM_EQ_C, [7])),
            # -1 is a common divisor: the partial sums are plain sums, and so is their sum
            ([-1] * 101, [(ALG_SUM_EQ, 11)] * 9 + [(ALG_SUM_EQ, 2)], (ALG_SUM_EQ_C, [-7])),
            # the terms are sorted, and each partial sum is divided by its greatest common divisor
            (
                [1000, -30] * 55,
                [(ALG_SUM_EQ, 11)] * 10,
                (ALG_LINEAR_EQ_C, [-30] * 5 + [1000] * 5 + [7]),
            ),
            # a partial sum with two coefficients: 4 = 2 * 2 and 6 = 2 * 3
            (
                [4] * 5 + [6] * 105,
                [(ALG_LINEAR_EQ_C, 11)] + [(ALG_SUM_EQ, 11)] * 9,
                (ALG_LINEAR_EQ_C, [2] + [6] * 9 + [7]),
            ),
            # the coefficients of a partial sum can all be 0
            ([0] * 11 + [1] * 99, [(ALG_LINEAR_EQ_C, 11)] + [(ALG_SUM_EQ, 11)] * 9, (ALG_SUM_EQ_C, [7])),
        ],
    )
    def test_build_model_wide_linear_is_split(
        self, coeffs: list[int], partial_sums: list[tuple[int, int]], total: tuple[int, list[int]]
    ) -> None:
        *others, (variables, algorithm, parameters) = _wide_linear("int_lin_eq", coeffs, (0, 9)).problem.propagators
        # the last variable of the propagator of a partial sum is the partial sum
        assert [(other[1], len(other[0]) - 1) for other in others] == partial_sums
        assert (algorithm, list(parameters)) == total
        if partial_sums:
            assert list(variables) == [other[0][-1] for other in others]

    @pytest.mark.parametrize(
        "builtin,sign,total",
        [
            ("int_lin_le", 1, (ALG_SUM_LEQ_C, [7])),
            ("int_lin_ge", 1, (ALG_SUM_GEQ_C, [7])),
            # sum(-x_i) <= 7 is sum(s_j) >= -7, where the partial sums s_j have only positive coefficients
            ("int_lin_le", -1, (ALG_SUM_GEQ_C, [-7])),
            ("int_lin_ge", -1, (ALG_SUM_LEQ_C, [-7])),
        ],
    )
    def test_build_model_wide_inequality_is_split(self, builtin: str, sign: int, total: tuple[int, list[int]]) -> None:
        *others, (_, algorithm, parameters) = _wide_linear(builtin, [sign] * 101, (0, 9)).problem.propagators
        assert [other[1] for other in others] == [ALG_SUM_EQ] * 10
        assert (algorithm, list(parameters)) == total

    def test_build_model_wide_clause_is_split(self) -> None:
        # or(p_i) or or(not n_i): the negated literals and the others are in different partial sums when they can
        names = [f"p{i}" for i in range(55)], [f"n{i}" for i in range(55)]
        model = build_model(
            parse(
                "".join(f"var bool: {name};\n" for name in names[0] + names[1])
                + f"constraint bool_clause([{', '.join(names[0])}], [{', '.join(names[1])}]);\nsolve satisfy;"
            )
        )
        *others, (_, algorithm, parameters) = model.problem.propagators
        assert [other[1] for other in others] == [ALG_SUM_EQ] * 10
        assert (algorithm, list(parameters)) == (ALG_LINEAR_GEQ_C, [-1] * 5 + [1] * 5 + [1 - 55])

    def test_build_model_wide_linear_is_not_split_when_a_partial_sum_is_too_large(self) -> None:
        # 11 * 2^27 does not fit the domain of a variable: the constraint stays whole, and leaves no variable behind
        problem = _wide_linear("int_lin_eq", [1] * 101, (0, 1 << 27)).problem
        assert [prop[1] for prop in problem.propagators] == [ALG_SUM_EQ_C]
        assert len(problem.domains) == 101

    @pytest.mark.parametrize(
        "builtin,relation", [("int_lin_eq", operator.eq), ("int_lin_le", operator.le), ("int_lin_ge", operator.ge)]
    )
    def test_solve_wide_linear_against_brute_force(
        self, builtin: str, relation: Callable[[int, int], bool], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # a small limit, to split sums that brute force can solve; the same variable can be in several terms
        monkeypatch.setattr(builtins, "LINEAR_SPLIT_SIZE", 3)
        rng = random.Random(20261225)
        for _ in range(40):
            coeffs = [rng.choice([-6, -4, -1, 0, 1, 2, 3, 6]) for _ in range(rng.randint(4, 7))]
            terms = [rng.randrange(4) for _ in coeffs]
            boxes = [range(rng.randint(-3, 0), rng.randint(2, 4)) for _ in range(4)]
            witness = [rng.choice(box) for box in boxes]  # so that the constraint has a solution
            c = sum(a * witness[v] for a, v in zip(coeffs, terms))
            model = build_model(
                parse(
                    "".join(f"var {box[0]}..{box[-1]}: x{i};\n" for i, box in enumerate(boxes))
                    + f"constraint {builtin}({coeffs}, [{', '.join(f'x{v}' for v in terms)}], {c});\nsolve satisfy;"
                )
            )
            assert len(model.problem.domains) > 4  # the sum is split
            solutions = [tuple(solution[:4].tolist()) for solution in BacktrackSolver(model.problem).solve()]
            expected = [
                x
                for x in itertools.product(*boxes)
                if relation(sum(a * x[v] for a, v in zip(coeffs, terms, strict=True)), c)
            ]
            assert sorted(solutions) == expected, f"{coeffs} {terms} {boxes} {c}"

    def test_build_model_arity_one_reified_linear_needs_no_auxiliary_sum(self) -> None:
        # a one-term unit linear is the variable itself: one propagator against a constant, no sum variable
        model = build_model(
            parse(
                "var 0..9: x;\nvar bool: p;\nvar bool: q;\nvar bool: s;\nvar bool: t;\n"
                "constraint int_lin_eq_reif([1], [x], 5, p);\n"
                "constraint int_lin_ne_reif([-1], [x], -5, q);\n"
                "constraint int_lin_le_reif([-1], [x], -3, s);\n"
                "constraint int_lin_ge_reif([1], [x], 3, t);\n"
                "solve satisfy;"
            )
        )
        algorithms = [prop[1] for prop in model.problem.propagators]
        assert algorithms == [ALG_EQ_C_REIF, ALG_NEQ_C_REIF, ALG_LEQ_C_REIF, ALG_LEQ_C_REIF]
        # the eq/ne forms carry the rebased constant, negated for the -1 coefficient
        assert [prop[2] for prop in model.problem.propagators[:2]] == [[5], [5]]

    def test_build_model_arity_one_half_reified_linear_needs_no_auxiliary_sum(self) -> None:
        model = build_model(
            parse(
                "var 0..9: x;\nvar bool: p;\nvar bool: q;\n"
                "constraint int_lin_eq_imp([-1], [x], -5, p);\n"
                "constraint int_lin_le_imp([1], [x], 4, q);\n"
                "solve satisfy;"
            )
        )
        assert [prop[1] for prop in model.problem.propagators] == [ALG_EQ_C_IMP, ALG_LEQ_C_IMP]
        assert model.problem.propagators[0][2] == [5]

    @pytest.mark.parametrize(
        "constraint,expected",
        [
            ("int_lin_le_reif([-1], [x], -3, r)", [3, 4, 5]),  # r <=> -x <= -3  <=>  x >= 3
            ("int_lin_le_reif([1], [x], 3, r)", [0, 1, 2, 3]),  # r <=> x <= 3
            ("int_lin_ge_reif([-1], [x], -3, r)", [0, 1, 2, 3]),  # r <=> -x >= -3  <=>  x <= 3
            ("int_lin_ge_reif([1], [x], 3, r)", [3, 4, 5]),  # r <=> x >= 3
            ("int_lin_eq_reif([-1], [x], -3, r)", [3]),  # r <=> -x = -3  <=>  x = 3
            ("int_lin_ne_reif([1], [x], 3, r)", [0, 1, 2, 4, 5]),  # r <=> x != 3
        ],
    )
    def test_solve_fzn_arity_one_reified_linear_semantics(self, constraint: str, expected: list) -> None:
        # the rewritten fast path must select exactly the x values that satisfy the original constraint
        out = solve_fzn(
            f"var 0..5: x :: output_var;\nvar bool: r = true;\nconstraint {constraint};\nsolve satisfy;",
            all_solutions=True,
        )
        assert sorted(int(line.split("=")[1].strip(" ;")) for line in out.splitlines() if line.startswith("x =")) == (
            expected
        )

    def test_build_model_int_eq_against_a_constant_uses_the_dedicated_equality(self) -> None:
        # only one operand is a declared variable, so the equality is posted (not absorbed), as ALG_EQ
        model = build_model(parse("var 0..9: x;\nconstraint int_eq(x, 5);\nsolve satisfy;"))
        assert [prop[1] for prop in model.problem.propagators] == [ALG_EQ]

    def test_build_model_bool_not_uses_the_unit_coefficient_sum(self) -> None:
        model = build_model(parse("var bool: a;\nvar bool: b;\nconstraint bool_not(a, b);\nsolve satisfy;"))
        assert [prop[1] for prop in model.problem.propagators] == [ALG_SUM_EQ_C]
        assert model.problem.propagators[0][2] == [1]  # a + b = 1

    def test_build_model_single_polarity_bool_clause_routes_to_sum(self) -> None:
        # a purely positive clause is sum(pos) >= 1; a purely negative one is sum(neg) <= len(neg) - 1
        model = build_model(
            parse(
                "var bool: a;\nvar bool: b;\nvar bool: c;\n"
                "constraint bool_clause([a, b], []);\n"
                "constraint bool_clause([], [b, c]);\n"
                "solve satisfy;"
            )
        )
        assert [prop[1] for prop in model.problem.propagators] == [ALG_SUM_GEQ_C, ALG_SUM_LEQ_C]
        assert [prop[2] for prop in model.problem.propagators] == [[1], [1]]

    @pytest.mark.parametrize(
        "constraint,literals",
        [
            ("bool_clause([a, b], [c])", [(0, 1), (2, 1), (5, 0)]),  # [a >= 1], [b >= 1], [c <= 0]
            ("bool_clause_imp([a], [b], c)", [(0, 1), (3, 0), (5, 0)]),
            ("bool_or_imp(a, b, c)", [(0, 1), (2, 1), (5, 0)]),
            ("array_bool_or_imp([a, b], c)", [(0, 1), (2, 1), (5, 0)]),
        ],
    )
    def test_build_model_for_lcg_keeps_the_clauses(self, constraint: str, literals: list[tuple[int, int]]) -> None:
        text = f"var bool: a;\nvar bool: b;\nvar bool: c;\nconstraint {constraint};\nsolve satisfy;"
        model = build_model(parse(text), lcg=True)
        assert model.clauses == [literals]
        assert model.problem.propagators == []
        model = build_model(parse(text))
        assert model.clauses == []
        assert len(model.problem.propagators) == 1

    @pytest.mark.parametrize("lcg", [False, True])
    def test_solve_fzn_bool_clause_with_no_literal(self, lcg: bool) -> None:
        # the clause store takes no clause with no literal: it stays a propagator
        out = solve_fzn("var bool: a :: output_var;\nconstraint bool_clause([], []);\nsolve satisfy;", lcg=lcg)
        assert out == "=====UNSATISFIABLE=====\n"

    def test_solve_fzn_bool_clause_semantics_are_unchanged(self) -> None:
        out = solve_fzn(
            "var bool: a :: output_var;\nvar bool: b :: output_var;\n"
            "constraint bool_clause([a], [b]);\nsolve satisfy;",  # a or not b
            all_solutions=True,
        )
        assert out.count("----------") == 3  # every assignment except a=false, b=true
        assert "a = false;\nb = true;" not in out

    def test_solve_fzn_unit_coefficient_sum_solves_correctly(self) -> None:
        # x + y = 5, x + y <= 7 (redundant), x <= y: same solutions as the general propagator would give
        out = solve_fzn(
            "var 0..9: x :: output_var;\nvar 0..9: y :: output_var;\n"
            "constraint int_lin_eq([1, 1], [x, y], 5);\nconstraint int_le(x, y);\n"
            "solve satisfy;",
            all_solutions=True,
        )
        assert out.count("----------") == 3  # (0,5), (1,4), (2,3)
        assert "x = 0;\ny = 5;" in out and "x = 2;\ny = 3;" in out and "x = 3;" not in out

    def test_solve_fzn_bool_lin_eq_variable_result(self) -> None:
        # bool_lin_eq's result is a variable (unlike int_lin_eq's constant): sum of true booleans = s
        out = solve_fzn(
            "var bool: a :: output_var;\nvar bool: b :: output_var;\nvar bool: c :: output_var;\n"
            "var 0..3: s :: output_var;\n"
            "constraint bool_lin_eq([1, 1, 1], [a, b, c], s);\nconstraint int_eq(s, 2);\n"
            "solve satisfy;",
            all_solutions=True,
        )
        assert out.count("----------") == 3  # exactly two of the three booleans are true
        assert "s = 2;" in out and "s = 3;" not in out

    def test_solve_fzn_bool_lin_eq_non_unit_coefficients(self) -> None:
        # non-unit coefficients route through the general linear propagator: 2a + 3b = 3 forces a=0, b=1
        out = solve_fzn(
            "var bool: a :: output_var;\nvar bool: b :: output_var;\nvar 0..5: s :: output_var;\n"
            "constraint bool_lin_eq([2, 3], [a, b], s);\nconstraint int_eq(s, 3);\n"
            "solve satisfy;",
            all_solutions=True,
        )
        assert out.count("----------") == 1
        assert "a = false;" in out and "b = true;" in out

    def test_build_model_bool_lin_eq_negative_unit_coefficients_route_to_sum(self) -> None:
        # all-(-1) coefficients are -sum(b_i) = c, i.e. the booleans and c summing to zero
        model = build_model(
            parse(
                "var bool: a;\nvar bool: b;\nvar -2..0: s;\n"
                "constraint bool_lin_eq([-1, -1], [a, b], s);\nsolve satisfy;"
            )
        )
        assert [prop[1] for prop in model.problem.propagators] == [ALG_SUM_EQ_C]
        assert model.problem.propagators[0][2] == [0]

    def test_solve_fzn_bool_lin_eq_negative_unit_coefficients_solve_correctly(self) -> None:
        out = solve_fzn(
            "var bool: a :: output_var;\nvar bool: b :: output_var;\nvar -2..0: s :: output_var;\n"
            "constraint bool_lin_eq([-1, -1], [a, b], s);\nconstraint int_eq(s, -1);\n"
            "solve satisfy;",
            all_solutions=True,
        )
        assert out.count("----------") == 2  # exactly one of a, b is true
        assert "a = true;\nb = false;" in out
        assert "a = false;\nb = true;" in out

    def test_build_model_gcc_over_an_unbounded_domain_is_rejected(self) -> None:
        # the value range follows the domains: an unbounded 'var int' must be an error, not an allocation
        with pytest.raises(FznUnsupportedError) as exc:
            build_model(
                parse(
                    "var int: a;\nvar 0..3: b;\n"
                    "array [1..2] of var int: x = [a, b];\n"
                    "array [1..1] of int: cover = [1];\n"
                    "array [1..1] of int: lb = [0];\narray [1..1] of int: ub = [1];\n"
                    "constraint fzn_global_cardinality_low_up(x, cover, lb, ub);\nsolve satisfy;"
                )
            )
        message = str(exc.value)
        assert "value range" in message
        assert "var 0..n" in message  # the message points at the fix

    def test_build_model_gcc_over_a_bounded_domain_is_accepted(self) -> None:
        # the same model with explicit domains stays well within the limit
        model = build_model(
            parse(
                "var 0..3: a;\nvar 0..3: b;\n"
                "array [1..2] of var int: x = [a, b];\n"
                "array [1..1] of int: cover = [1];\n"
                "array [1..1] of int: lb = [0];\narray [1..1] of int: ub = [1];\n"
                "constraint fzn_global_cardinality_low_up(x, cover, lb, ub);\nsolve satisfy;"
            )
        )
        assert [prop[1] for prop in model.problem.propagators] == [ALG_GCC]
        assert model.problem.propagators[0][2] == [0, 0, 0, 0, 0, 2, 1, 2, 2]  # lo, 4 lower, 4 upper bounds

    def test_solve_fzn_all_different_plus_linear_satisfy(self) -> None:
        out = solve_fzn(
            "array [1..4] of int: c = [1, 1, 1, 1];\n"
            "var 1..4: a :: output_var;\nvar 1..4: b :: output_var;\n"
            "var 1..4: d :: output_var;\nvar 1..4: e :: output_var;\n"
            "array [1..4] of var int: q = [a, b, d, e];\n"
            "constraint fzn_all_different_int(q);\n"
            "constraint int_lin_eq(c, [a, b, d, e], 10);\n"
            "solve satisfy;"
        )
        assert "a = 1;" in out and "b = 2;" in out and "d = 3;" in out and "e = 4;" in out
        assert out.strip().endswith("----------")

    def test_solve_fzn_element_one_based_offset(self) -> None:
        out = solve_fzn(
            "array [1..3] of int: A = [10, 20, 30];\n"
            "var 2..2: i :: output_var;\nvar 10..30: v :: output_var;\n"
            "constraint array_int_element(i, A, v);\n"
            "solve satisfy;"
        )
        assert "v = 20;" in out  # A[2] (1-based) == 20

    def test_solve_fzn_var_element(self) -> None:
        out = solve_fzn(
            "var 7..7: w0;\nvar 8..8: w1;\nvar 9..9: w2;\n"
            "array [1..3] of var int: X = [w0, w1, w2];\n"
            "var 3..3: i :: output_var;\nvar 0..100: v :: output_var;\n"
            "constraint array_var_int_element(i, X, v);\n"
            "solve satisfy;"
        )
        assert "v = 9;" in out  # X[3] (1-based) == 9

    def test_build_model_var_element_variable_value_uses_element_l_eq(self) -> None:
        # an index that cannot be 0 addresses a padded array directly: no auxiliary 0-based index, no shift
        model = build_model(
            parse(
                "var 0..9: a;\nvar 0..9: b;\nvar 1..2: i;\nvar 0..9: v;\n"
                "array [1..2] of var int: X = [a, b];\n"
                "constraint array_var_int_element(i, X, v);\nsolve satisfy;"
            )
        )
        assert [prop[1] for prop in model.problem.propagators] == [ALG_ELEMENT_L_EQ]

    def test_build_model_var_element_constant_value_uses_element_l_eq_c(self) -> None:
        # a constant value routes to the specialized element_l_eq_c propagator, no auxiliary value variable
        model = build_model(
            parse(
                "var 0..9: a;\nvar 0..9: b;\nvar 1..2: i;\n"
                "array [1..2] of var int: X = [a, b];\n"
                "constraint array_var_int_element(i, X, 7);\nsolve satisfy;"
            )
        )
        algorithms = [prop[1] for prop in model.problem.propagators]
        assert algorithms == [ALG_ELEMENT_L_EQ_C]
        assert model.problem.propagators[0][2] == [7]  # params = [value]

    def test_build_model_element_padded_array_keeps_constants_aligned(self) -> None:
        # the constant array is padded with an unreachable leading entry so the 1-based index addresses it
        model = build_model(
            parse(
                "array [1..3] of int: A = [7, 8, 9];\nvar 1..3: i;\nvar 0..9: v;\n"
                "constraint array_int_element(i, A, v);\nsolve satisfy;"
            )
        )
        assert [prop[1] for prop in model.problem.propagators] == [ALG_ELEMENT_EQ]
        assert model.problem.propagators[0][2] == [7, 7, 8, 9]  # A[0] duplicated into the unreachable slot

    def test_build_model_element_index_reaching_zero_falls_back_to_shift(self) -> None:
        # padding is only sound when the index cannot be 0, so a 0-capable index keeps the shift
        model = build_model(
            parse(
                "array [1..3] of int: A = [7, 8, 9];\nvar 0..3: i;\nvar 0..9: v;\n"
                "constraint array_int_element(i, A, v);\nsolve satisfy;"
            )
        )
        assert [prop[1] for prop in model.problem.propagators] == [ALG_ADD_C_EQ, ALG_ELEMENT_EQ]

    def test_solve_fzn_var_element_constant_value_solves(self) -> None:
        # X[i] = 8 with X = [7, 8, 9] selects index 2 (1-based)
        out = solve_fzn(
            "var 7..7: w0;\nvar 8..8: w1;\nvar 9..9: w2;\n"
            "array [1..3] of var int: X = [w0, w1, w2];\n"
            "var 1..3: i :: output_var;\n"
            "constraint array_var_int_element(i, X, 8);\n"
            "solve satisfy;"
        )
        assert "i = 2;" in out

    def test_solve_fzn_gcc_permutation(self) -> None:
        out = solve_fzn(
            "var 0..2: a :: output_var;\nvar 0..2: b :: output_var;\nvar 0..2: c :: output_var;\n"
            "array [1..3] of var int: x = [a, b, c];\n"
            "array [1..3] of int: cover = [0, 1, 2];\n"
            "array [1..3] of int: lb = [1, 1, 1];\n"
            "array [1..3] of int: ub = [1, 1, 1];\n"
            "constraint fzn_global_cardinality_low_up(x, cover, lb, ub);\n"
            "constraint int_lt(a, b);\nconstraint int_lt(b, c);\n"
            "solve satisfy;"
        )
        assert "a = 0;" in out and "b = 1;" in out and "c = 2;" in out

    def test_solve_fzn_gcc_values_outside_cover_are_unconstrained(self) -> None:
        # alldifferent_except_0 becomes a gcc whose cover has only the non-zero values: 0 must stay free and can repeat
        # (regression for a false UNSAT)
        out = solve_fzn(
            "var 0..3: a :: output_var;\nvar 0..3: b :: output_var;\nvar 0..3: c :: output_var;\n"
            "array [1..3] of var int: x = [a, b, c];\n"
            "array [1..2] of int: cover = [1, 2];\n"  # only 1 and 2 are covered; 0 and 3 are free
            "array [1..2] of int: lb = [0, 0];\n"
            "array [1..2] of int: ub = [1, 1];\n"
            "constraint fzn_global_cardinality_low_up(x, cover, lb, ub);\n"
            "constraint int_eq(a, 0);\nconstraint int_eq(b, 0);\nconstraint int_eq(c, 0);\n"
            "solve satisfy;"
        )
        assert "a = 0;" in out and "b = 0;" in out and "c = 0;" in out

    def test_solve_fzn_disjunctive(self) -> None:
        # two length-3 tasks on a unary resource: s[0] is pinned to [0,2], forcing s[1] to start at/after 3
        out = solve_fzn(
            "array [1..2] of var 0..5: s :: output_array([1..2]);\n"
            "array [1..2] of int: d = [3, 3];\n"
            "constraint int_le(s[1], 2);\n"
            "constraint nucs_disjunctive(s, d);\n"
            "solve satisfy;",
        )
        # s[1] (0-based variable 0) <= 2, so s[2] >= 3; the first solution sets them to their minima
        assert "s = array1d(1..2, [0, 3]);" in out

    def test_solve_fzn_cumulative(self) -> None:
        # two height-2 tasks on a capacity-2 resource cannot overlap (2 + 2 > 2): with s[1] <= 2, s[2] >= 3
        out = solve_fzn(
            "array [1..2] of var 0..5: s :: output_array([1..2]);\n"
            "array [1..2] of int: d = [3, 3];\narray [1..2] of int: r = [2, 2];\n"
            "constraint int_le(s[1], 2);\n"
            "constraint nucs_cumulative(s, d, r, 2);\n"
            "solve satisfy;",
        )
        assert "s = array1d(1..2, [0, 3]);" in out

    def test_solve_fzn_cumulative_allows_overlap(self) -> None:
        # unlike disjunctive, two height-1 tasks may overlap under capacity 2, so s[2] is not pushed off s[1]
        out = solve_fzn(
            "array [1..2] of var 0..5: s :: output_array([1..2]);\n"
            "array [1..2] of int: d = [3, 3];\narray [1..2] of int: r = [1, 1];\n"
            "constraint int_le(s[1], 2);\n"
            "constraint nucs_cumulative(s, d, r, 2);\n"
            "solve satisfy;",
        )
        assert "s = array1d(1..2, [0, 0]);" in out

    def test_solve_fzn_cumulative_inconsistent(self) -> None:
        # three height-1 tasks all forced to run during [0, 2) overload a capacity-2 resource
        out = solve_fzn(
            "array [1..3] of var 0..0: s;\n"
            "array [1..3] of int: d = [2, 2, 2];\narray [1..3] of int: r = [1, 1, 1];\n"
            "constraint nucs_cumulative(s, d, r, 2);\nsolve satisfy;",
        )
        assert "UNSATISFIABLE" in out

    def test_solve_fzn_cumulative_variables(self) -> None:
        # the variables and the constants are in the order s, d, r, b: task 2 cannot run with task 1, so it has no demand
        out = solve_fzn(
            "array [1..2] of var 0..1: s :: output_array([1..2]);\n"
            "var 2..3: d :: output_var;\nvar 0..1: r :: output_var;\nvar 1..1: b;\n"
            "constraint nucs_cumulative(s, [d, 2], [1, r], b);\nsolve maximize d;",
        )
        assert "d = 3;" in out and "r = 0;" in out

    @pytest.mark.parametrize(
        "demand,free_search,energy",
        [
            ("2", False, True),
            ("2", True, True),
            ("r", False, True),
            # the free search loses more than it wins with the energetic rule when a demand is a variable
            ("r", True, False),
        ],
    )
    def test_build_model_cumulative_posts_the_energetic_rule(
        self, demand: str, free_search: bool, energy: bool
    ) -> None:
        model = build_model(
            parse(
                "array [1..2] of var 0..5: s;\nvar 0..2: r;\n"
                f"constraint nucs_cumulative(s, [3, 3], [2, {demand}], 2);\nsolve satisfy;"
            ),
            free_search=free_search,
        )
        algorithms = [algorithm for _, algorithm, _ in model.problem.propagators]
        assert algorithms == [ALG_CUMULATIVE_GENERAL] + [ALG_CUMULATIVE_ENERGY] * energy
        # alone, the energetic rule accepts wrong solutions: it must come last, and only add to the other propagator
        assert model.problem.redundant_propagators == [1] * energy

    def test_build_model_cumulative_ignores_a_capacity_that_covers_the_demands(self) -> None:
        # a diffn on wide domains gives a capacity that does not fit in the domains, which are int32
        model = build_model(
            parse(
                "array [1..2] of var 0..5: s;\nvar 0..2: r;\n"
                "constraint nucs_cumulative(s, [3, 3], [2, r], 3000000000);\n"
                "constraint nucs_cumulative(s, [3, 3], [2, r], 4);\nsolve satisfy;"
            )
        )
        assert model.problem.propagators == []
        model.problem.init()

    def test_solve_fzn_diffn(self) -> None:
        # rectangle 0 is a 2x2 square at the origin; rectangle 1 overlaps it vertically (y in [0,1]), so x[1] >= 2
        out = solve_fzn(
            "array [1..2] of var 0..5: x :: output_array([1..2]);\n"
            "array [1..2] of var 0..5: y;\n"
            "array [1..2] of int: dx = [2, 2];\narray [1..2] of int: dy = [2, 2];\n"
            "constraint int_eq(x[1], 0);\nconstraint int_eq(y[1], 0);\nconstraint int_le(y[2], 1);\n"
            "constraint nucs_diffn(x, y, dx, dy);\nsolve satisfy;",
        )
        # x[1] (0-based variable 0) = 0; first solution puts x[2] at its forced minimum 2
        assert "x = array1d(1..2, [0, 2]);" in out

    def test_solve_fzn_diffn_inconsistent(self) -> None:
        # two unit squares both pinned to the same cell must overlap
        out = solve_fzn(
            "array [1..2] of var 0..0: x;\narray [1..2] of var 0..0: y;\n"
            "array [1..2] of int: dx = [1, 1];\narray [1..2] of int: dy = [1, 1];\n"
            "constraint nucs_diffn(x, y, dx, dy);\nsolve satisfy;",
        )
        assert "UNSATISFIABLE" in out

    def test_solve_fzn_disjunctive_inconsistent(self) -> None:
        # three length-2 tasks cannot all fit, non-overlapping, into the window [0, 5]
        out = solve_fzn(
            "array [1..3] of var 0..3: s;\narray [1..3] of int: d = [2, 2, 2];\n"
            "constraint nucs_disjunctive(s, d);\nsolve satisfy;",
        )
        assert "UNSATISFIABLE" in out

    def test_solve_fzn_bool_builtins_and_bool_output(self) -> None:
        out = solve_fzn(
            "var bool: a :: output_var;\nvar bool: b :: output_var;\nvar bool: r :: output_var;\n"
            "constraint bool_eq(a, true);\n"  # a = true
            "constraint bool_not(a, b);\n"  # b = not a = false
            "constraint bool_le(b, a);\n"  # false <= true, consistent
            "array [1..2] of var bool: ps = [a, b];\n"
            "constraint array_bool_and(ps, r);\n"  # r = a /\\ b = false
            "solve satisfy;"
        )
        # booleans must be rendered as true/false, not 1/0
        assert "a = true;" in out
        assert "b = false;" in out
        assert "r = false;" in out

    def test_solve_fzn_table(self) -> None:
        out = solve_fzn(
            "var 1..3: a :: output_var;\nvar 1..3: b :: output_var;\n"
            "array [1..2] of var int: x = [a, b];\n"
            "array [1..6] of int: t = [1, 2, 2, 3, 3, 1];\n"  # rows (1,2) (2,3) (3,1), flattened row-major
            "constraint nucs_table_int(x, t);\n"
            "solve satisfy;",
            all_solutions=True,
        )
        assert out.count("----------") == 3  # exactly the three table rows
        assert "a = 1;\nb = 2;" in out and "a = 2;\nb = 3;" in out and "a = 3;\nb = 1;" in out

    @pytest.mark.parametrize(
        "x,y,rows",
        [
            ("1..3", "1..9", [1, 9, 2, 5, 3, 1]),  # all the rows are possible
            ("2..9", "1..9", [2, 5, 3, 1]),  # the minimum of a domain
            ("1..2", "1..9", [1, 9, 2, 5]),  # the maximum of a domain
            ("1..2", "1..5", [2, 5]),  # each column removes a row
            ("{1,3}", "1..9", [1, 9, 3, 1]),  # a hole in the first column
            ("1..9", "{1,9}", [1, 9, 3, 1]),  # a hole in the second column
            ("2..2", "1..9", [2, 5]),  # a constant selects its row
            ("4..9", "1..9", []),  # no row is possible
        ],
    )
    def test_build_model_table_keeps_the_possible_rows(self, x: str, y: str, rows: list[int]) -> None:
        text = f"var {x}: x :: output_var;\nvar {y}: y :: output_var;\n"
        text += "constraint nucs_table_int([x, y], [1, 9, 2, 5, 3, 1]);\nsolve satisfy;"
        relations = [p for p in build_model(parse(text)).problem.propagators if p[1] == ALG_RELATION]
        assert [(p[0], p[2]) for p in relations] == [([0, 1], rows)]
        assert solve_fzn(text, all_solutions=True).count("----------") == len(rows) // 2

    def test_build_model_table_shared_by_constraints(self) -> None:
        # each constraint selects its rows in the whole array, not in the rows that the constraint before it kept
        model = build_model(
            parse(
                "array [1..6] of int: t = [1, 9, 2, 5, 3, 1];\nvar 1..9: y;\nvar 1..9: z;\n"
                "constraint nucs_table_int([1, y], t);\nconstraint nucs_table_int([3, z], t);\n"
                "constraint nucs_table_int([1, 9, y], t);\nsolve satisfy;"  # the same array with three columns
            )
        )
        assert [p[2] for p in model.problem.propagators] == [[1, 9], [3, 1], [1, 9, 2]]
        assert set(model.tables) == {("t", 2), ("t", 3)}  # the array is read once for each number of columns

    @pytest.mark.parametrize(
        "constraint,solution_nb",
        [
            ("nucs_table_int([x, y], [])", 0),  # a table with no row
            ("nucs_table_int([], [])", 0),  # MiniZinc makes a table with no variable false
            ("nucs_table_int([x, y], [3000000000, 1, 2, 2])", 1),  # an impossible value that is not an int32
        ],
    )
    def test_solve_fzn_table_limit_cases(self, constraint: str, solution_nb: int) -> None:
        out = solve_fzn(
            f"var 1..3: x :: output_var;\nvar 1..3: y :: output_var;\nconstraint {constraint};\nsolve satisfy;",
            all_solutions=True,
        )
        assert out.count("----------") == solution_nb
        assert ("UNSATISFIABLE" in out) == (solution_nb == 0)

    def test_build_model_table_with_an_incomplete_row_raises(self) -> None:
        with pytest.raises(FznParseError, match="2 columns cannot have 3 cells"):
            build_model(parse("var 1..3: x;\nconstraint nucs_table_int([x, x], [1, 1, 2]);\nsolve satisfy;"))

    def test_solve_fzn_int_ne(self) -> None:
        out = solve_fzn(
            "var 1..2: x :: output_var;\nvar 1..2: y :: output_var;\n"
            "constraint int_ne(x, y);\nconstraint int_lt(x, y);\n"
            "solve satisfy;"
        )
        assert "x = 1;" in out and "y = 2;" in out

    def test_solve_fzn_int_lin_ne(self) -> None:
        out = solve_fzn(
            "var 1..2: x :: output_var;\nvar 1..2: y :: output_var;\n"
            "constraint int_lin_ne([1, 1], [x, y], 3);\nconstraint int_lt(x, y);\n"
            "solve satisfy;"
        )
        # x < y forces (1, 2) which sums to 3, excluded by the disequality -> unsatisfiable
        assert out.strip() == "=====UNSATISFIABLE====="

    def test_solve_fzn_set_in(self) -> None:
        out = solve_fzn(
            "var 0..10: x :: output_var;\nconstraint set_in(x, {1, 3, 5});\nconstraint int_lt(x, 4);\nsolve satisfy;",
            all_solutions=True,
        )
        # x in {1,3,5} and x < 4 -> {1, 3}
        assert out.count("----------") == 2
        assert "x = 1;" in out and "x = 3;" in out

    def test_solve_fzn_set_in_reif_range_true(self) -> None:
        # b is true so x must be in the contiguous range 1..2
        out = solve_fzn(
            "var 0..4: x :: output_var;\nconstraint set_in_reif(x, 1..2, true);\nsolve satisfy;",
            all_solutions=True,
        )
        assert out.count("----------") == 2
        assert "x = 1;" in out and "x = 2;" in out

    def test_solve_fzn_set_in_reif_range_false(self) -> None:
        # b is false so x must be outside 1..2
        out = solve_fzn(
            "var 0..4: x :: output_var;\nconstraint set_in_reif(x, 1..2, false);\nsolve satisfy;",
            all_solutions=True,
        )
        assert out.count("----------") == 3
        assert "x = 0;" in out and "x = 3;" in out and "x = 4;" in out
        assert "x = 1;" not in out and "x = 2;" not in out

    def test_solve_fzn_set_in_reif_non_contiguous(self) -> None:
        # b is true so x must be one of the (non-contiguous) literal values
        out = solve_fzn(
            "var 0..4: x :: output_var;\nconstraint set_in_reif(x, {1, 3}, true);\nsolve satisfy;",
            all_solutions=True,
        )
        assert out.count("----------") == 2
        assert "x = 1;" in out and "x = 3;" in out

    def test_solve_fzn_set_in_reif_non_contiguous_is_a_single_propagator(self) -> None:
        # a sparse set uses MEMBER_REIF: one propagator, no boolean per value
        model = build_model(
            parse("var 0..9: x;\nvar bool: b;\nconstraint set_in_reif(x, {1, 4, 8}, b);\nsolve satisfy;")
        )
        assert [prop[1] for prop in model.problem.propagators] == [ALG_MEMBER_REIF]
        assert model.problem.propagators[0][2] == [1, 4, 8]
        assert len(model.problem.domains) == 2  # x and b, nothing else

    def test_solve_fzn_set_in_reif_non_contiguous_prunes_both_ways(self) -> None:
        # b false removes the values on the bounds of x (0, 1 and 9) but not the hole at 5
        out = solve_fzn(
            "var 0..9: x :: output_var;\nconstraint set_in_reif(x, {0, 1, 5, 9}, false);\nsolve satisfy;",
            all_solutions=True,
        )
        # the bounds are filtered to 2..8, then the search refutes the interior 5: 2, 3, 4, 6, 7, 8
        assert out.count("----------") == 6
        assert "x = 0;" not in out and "x = 1;" not in out and "x = 9;" not in out

    def test_solve_fzn_set_in_reif_derives_reif(self) -> None:
        # x is fixed to 2 which is in 1..3, so b is forced true
        out = solve_fzn("var 2..2: x;\nvar bool: b :: output_var;\nconstraint set_in_reif(x, 1..3, b);\nsolve satisfy;")
        assert "b = true;" in out

    def test_solve_fzn_set_in_reif_used_for_counting(self) -> None:
        # set_in_reif into a linear sum is the decomposition of `among`: a count of 2 puts x and y in 1..2
        out = solve_fzn(
            "var 0..3: x :: output_var;\nvar 0..3: y :: output_var;\nvar bool: bx;\nvar bool: by;\n"
            "constraint set_in_reif(x, 1..2, bx);\nconstraint set_in_reif(y, 1..2, by);\n"
            "constraint bool_lin_eq([1, 1], [bx, by], 2);\n"
            "solve satisfy;",
            all_solutions=True,
        )
        assert out.count("----------") == 4  # x, y each independently in {1, 2}
        assert "x = 0;" not in out and "x = 3;" not in out

    def test_solve_fzn_int_le_reif(self) -> None:
        out = solve_fzn(
            "var 0..5: x :: output_var;\nvar bool: r :: output_var;\n"
            "constraint int_le_reif(x, 2, r);\nconstraint bool_eq(r, false);\n"
            "solve satisfy;",
            all_solutions=True,
        )
        # r is false so x <= 2 must not hold -> x in {3, 4, 5}
        assert out.count("----------") == 3
        assert "x = 3;" in out and "x = 5;" in out
        assert "x = 2;" not in out

    def test_solve_fzn_int_lt_reif(self) -> None:
        out = solve_fzn(
            "var 0..5: x :: output_var;\nvar bool: r :: output_var;\n"
            "constraint int_lt_reif(x, 3, r);\nconstraint bool_eq(r, true);\n"
            "solve satisfy;",
            all_solutions=True,
        )
        # r is true so x < 3 -> x in {0, 1, 2}
        assert out.count("----------") == 3
        assert "x = 0;" in out and "x = 2;" in out
        assert "x = 3;" not in out

    def test_solve_fzn_bool_le_reif_detects_truth_value(self) -> None:
        out = solve_fzn(
            "var bool: a :: output_var;\nvar bool: b :: output_var;\nvar bool: r :: output_var;\n"
            "constraint bool_eq(a, true);\nconstraint bool_eq(b, false);\n"
            "constraint bool_le_reif(a, b, r);\n"  # r <=> (true <= false) -> r = false
            "solve satisfy;"
        )
        assert "r = false;" in out

    def test_solve_fzn_int_ne_reif(self) -> None:
        out = solve_fzn(
            "var 0..3: x :: output_var;\nvar bool: r :: output_var;\n"
            "constraint int_ne_reif(x, 2, r);\nconstraint bool_eq(r, false);\n"
            "solve satisfy;"
        )
        # r is false so x != 2 must not hold -> x = 2
        assert "x = 2;" in out

    def test_solve_fzn_bool_xor_reif(self) -> None:
        out = solve_fzn(
            "var bool: a :: output_var;\nvar bool: b :: output_var;\nvar bool: r :: output_var;\n"
            "constraint bool_eq(a, true);\nconstraint bool_eq(b, false);\n"
            "constraint bool_xor(a, b, r);\n"  # r <=> (true xor false) -> r = true
            "solve satisfy;"
        )
        assert "r = true;" in out

    def test_solve_fzn_bool_xor_binary(self) -> None:
        out = solve_fzn(
            "var bool: a :: output_var;\nvar bool: b :: output_var;\n"
            "constraint bool_xor(a, b);\nconstraint bool_eq(a, true);\n"  # a xor b, a = true -> b = false
            "solve satisfy;"
        )
        assert "a = true;" in out and "b = false;" in out

    def test_solve_fzn_bool_or(self) -> None:
        out = solve_fzn(
            "var bool: a :: output_var;\nvar bool: b :: output_var;\nvar bool: r :: output_var;\n"
            "constraint bool_eq(a, true);\nconstraint bool_eq(b, false);\n"
            "constraint bool_or(a, b, r);\n"  # r <=> (true or false) -> r = true
            "solve satisfy;"
        )
        assert "r = true;" in out

    def test_solve_fzn_array_bool_or(self) -> None:
        out = solve_fzn(
            "var bool: a :: output_var;\nvar bool: b :: output_var;\nvar bool: r :: output_var;\n"
            "constraint bool_eq(a, false);\nconstraint bool_eq(b, false);\n"
            "array [1..2] of var bool: ps = [a, b];\n"
            "constraint array_bool_or(ps, r);\n"  # r <=> (false or false) -> r = false
            "solve satisfy;"
        )
        assert "r = false;" in out

    def test_solve_fzn_bool_clause(self) -> None:
        out = solve_fzn(
            "var bool: a :: output_var;\nvar bool: b :: output_var;\n"
            "constraint bool_eq(a, false);\n"
            "constraint bool_clause([a], [b]);\n"  # a or not b, with a = false -> b = false
            "solve satisfy;"
        )
        assert "a = false;" in out and "b = false;" in out

    def test_solve_fzn_bool_eq_reif(self) -> None:
        out = solve_fzn(
            "var bool: a :: output_var;\nvar bool: b :: output_var;\nvar bool: r :: output_var;\n"
            "constraint bool_eq(a, true);\nconstraint bool_eq(b, false);\n"
            "constraint bool_eq_reif(a, b, r);\n"  # r <=> (true = false) -> r = false
            "solve satisfy;"
        )
        assert "r = false;" in out

    def test_solve_fzn_bool_lin_le(self) -> None:
        out = solve_fzn(
            "var bool: a :: output_var;\nvar bool: b :: output_var;\n"
            "constraint bool_eq(a, true);\n"
            "constraint bool_lin_le([1, 1], [a, b], 1);\n"  # a + b <= 1, a = true -> b = false
            "solve satisfy;"
        )
        assert "a = true;" in out and "b = false;" in out

    def test_solve_fzn_array_bool_element(self) -> None:
        out = solve_fzn(
            "array [1..3] of bool: A = [true, false, true];\n"
            "var 2..2: i :: output_var;\nvar bool: c :: output_var;\n"
            "constraint array_bool_element(i, A, c);\n"  # c = A[2] (1-based) = false
            "solve satisfy;"
        )
        assert "c = false;" in out

    def test_solve_fzn_int_lin_eq_reif(self) -> None:
        out = solve_fzn(
            "var 0..5: x :: output_var;\nvar 0..5: y :: output_var;\nvar bool: r :: output_var;\n"
            "constraint int_lin_eq_reif([1, 1], [x, y], 4, r);\nconstraint bool_eq(r, true);\n"
            "constraint int_eq(x, 1);\n"
            "solve satisfy;"
        )
        # r true so x + y = 4, x = 1 -> y = 3
        assert "y = 3;" in out

    def test_solve_fzn_int_lin_le_reif(self) -> None:
        out = solve_fzn(
            "var 0..5: x :: output_var;\nvar bool: r :: output_var;\n"
            "constraint int_lin_le_reif([1], [x], 2, r);\nconstraint bool_eq(r, false);\n"
            "solve satisfy;",
            all_solutions=True,
        )
        # r false so NOT(x <= 2) -> x in {3, 4, 5}
        assert out.count("----------") == 3
        assert "x = 3;" in out and "x = 5;" in out
        assert "x = 2;" not in out

    def test_solve_fzn_int_lin_ne_reif(self) -> None:
        out = solve_fzn(
            "var 0..3: x :: output_var;\nvar 0..3: y :: output_var;\nvar bool: r :: output_var;\n"
            "constraint int_lin_ne_reif([1, 1], [x, y], 2, r);\nconstraint bool_eq(r, false);\n"
            "constraint int_eq(x, 0);\n"
            "solve satisfy;"
        )
        # r false so x + y = 2 must hold, x = 0 -> y = 2
        assert "y = 2;" in out

    def test_solve_fzn_int_lin_le_reif_binary_difference(self) -> None:
        # the difference pattern is posted as r <=> x <= y + c, with no new variable; check the two directions
        out = solve_fzn(
            "var 0..9: x :: output_var;\nvar bool: r :: output_var;\n"
            "constraint int_eq(x, 4);\nvar 0..9: y;\nconstraint int_eq(y, 2);\n"
            "constraint int_lin_le_reif([1, -1], [x, y], 1, r);\n"  # 4 - 2 = 2 <= 1 ? no -> r false
            "solve satisfy;"
        )
        assert "r = false;" in out
        out = solve_fzn(
            "var 0..9: x :: output_var;\nvar 0..9: y :: output_var;\nvar bool: r;\n"
            "constraint int_eq(y, 3);\nconstraint bool_eq(r, true);\n"
            "constraint int_lin_le_reif([-1, 1], [x, y], 1, r);\n"  # r true: y - x <= 1 -> x >= 2
            "solve satisfy;",
            all_solutions=True,
        )
        # x in {2,...,9}; never below 2
        assert "x = 2;" in out and "x = 1;" not in out and "x = 0;" not in out

    def test_solve_fzn_int_lin_le_imp(self) -> None:
        # r -> (x <= 2): r true enforces the inequality
        out = solve_fzn(
            "var 0..5: x :: output_var;\nvar bool: r;\n"
            "constraint int_lin_le_imp([1], [x], 2, r);\nconstraint bool_eq(r, true);\n"
            "solve satisfy;",
            all_solutions=True,
        )
        assert out.count("----------") == 3  # x in {0, 1, 2}
        assert "x = 2;" in out and "x = 3;" not in out
        # r false: x is free; this is the difference between imp and reif
        out = solve_fzn(
            "var 0..5: x :: output_var;\nvar bool: r;\n"
            "constraint int_lin_le_imp([1], [x], 2, r);\nconstraint bool_eq(r, false);\n"
            "solve satisfy;",
            all_solutions=True,
        )
        assert out.count("----------") == 6  # x in {0, ..., 5}, all allowed

    def test_solve_fzn_int_lin_le_imp_binary_difference(self) -> None:
        # the [1,-1]/[-1,1] difference pattern is posted directly as r -> x <= y + c (no aux variable)
        out = solve_fzn(
            "var 0..9: x :: output_var;\nvar 0..9: y;\nvar bool: r;\n"
            "constraint int_eq(y, 3);\nconstraint bool_eq(r, true);\n"
            "constraint int_lin_le_imp([1, -1], [x, y], 1, r);\n"  # r true: x - y <= 1 -> x <= 4
            "solve satisfy;",
            all_solutions=True,
        )
        assert "x = 4;" in out and "x = 5;" not in out
        # contrapositive: x - y <= 1 is impossible (min x - y = 5 - 2 = 3) -> r forced false
        out = solve_fzn(
            "var 5..9: x :: output_var;\nvar 0..2: y;\nvar bool: r :: output_var;\n"
            "constraint int_lin_le_imp([1, -1], [x, y], 1, r);\n"
            "solve satisfy;"
        )
        assert "r = false;" in out

    def test_solve_fzn_int_lin_ge_reif_binary_difference(self) -> None:
        out = solve_fzn(
            "var 0..9: x :: output_var;\nvar bool: r :: output_var;\n"
            "constraint int_eq(x, 4);\nvar 0..9: y;\nconstraint int_eq(y, 2);\n"
            "constraint int_lin_ge_reif([1, -1], [x, y], 3, r);\n"  # 4 - 2 = 2 >= 3 ? no -> r false
            "solve satisfy;"
        )
        assert "r = false;" in out
        out = solve_fzn(
            "var 0..9: x :: output_var;\nvar 0..9: y;\nvar bool: r;\n"
            "constraint int_eq(y, 2);\nconstraint bool_eq(r, true);\n"
            "constraint int_lin_ge_reif([1, -1], [x, y], 3, r);\n"  # r true: x - 2 >= 3 -> x >= 5
            "solve satisfy;",
            all_solutions=True,
        )
        assert "x = 5;" in out and "x = 4;" not in out

    def test_solve_fzn_array_int_maximum_minimum(self) -> None:
        out = solve_fzn(
            "var 0..9: a;\nvar 0..9: b;\nvar 0..9: c;\n"
            "var 0..9: lo :: output_var;\nvar 0..9: hi :: output_var;\n"
            "constraint int_eq(a, 3);\nconstraint int_eq(b, 7);\nconstraint int_eq(c, 5);\n"
            "array [1..3] of var int: x = [a, b, c];\n"
            "constraint array_int_maximum(hi, x);\nconstraint array_int_minimum(lo, x);\n"
            "solve satisfy;"
        )
        assert "hi = 7;" in out and "lo = 3;" in out

    def test_solve_fzn_int_ge_gt(self) -> None:
        out = solve_fzn(
            "var 0..5: x :: output_var;\n"
            "constraint int_ge(x, 3);\nconstraint int_gt(5, x);\n"  # x >= 3 and 5 > x -> x in {3, 4}
            "solve satisfy;",
            all_solutions=True,
        )
        assert out.count("----------") == 2
        assert "x = 3;" in out and "x = 4;" in out

    def test_solve_fzn_int_ge_reif(self) -> None:
        out = solve_fzn(
            "var 0..5: x :: output_var;\nvar bool: r :: output_var;\n"
            "constraint int_ge_reif(x, 3, r);\nconstraint bool_eq(r, true);\n"
            "solve satisfy;",
            all_solutions=True,
        )
        # r true so x >= 3 -> x in {3, 4, 5}
        assert out.count("----------") == 3
        assert "x = 3;" in out and "x = 5;" in out
        assert "x = 2;" not in out

    def test_solve_fzn_int_lin_ge(self) -> None:
        out = solve_fzn(
            "var 0..5: x :: output_var;\nvar 0..5: y :: output_var;\n"
            "constraint int_lin_ge([1, 1], [x, y], 9);\nconstraint int_eq(x, 5);\n"  # x + y >= 9, x = 5 -> y >= 4
            "solve satisfy;",
            all_solutions=True,
        )
        assert out.count("----------") == 2  # y in {4, 5}
        assert "y = 4;" in out and "y = 5;" in out

    def test_solve_fzn_bool_lt(self) -> None:
        out = solve_fzn(
            "var bool: a :: output_var;\nvar bool: b :: output_var;\n"
            "constraint bool_lt(a, b);\n"  # a < b -> a = false, b = true
            "solve satisfy;"
        )
        assert "a = false;" in out and "b = true;" in out

    def test_solve_fzn_count_eq(self) -> None:
        out = solve_fzn(
            "var 1..3: a;\nvar 1..3: b;\nvar 1..3: c;\nvar 0..3: n :: output_var;\n"
            "constraint int_eq(a, 2);\nconstraint int_eq(b, 2);\nconstraint int_eq(c, 1);\n"
            "array [1..3] of var int: x = [a, b, c];\n"
            "constraint count_eq(x, 2, n);\n"  # number of 2s among [2, 2, 1] -> 2
            "solve satisfy;"
        )
        assert "n = 2;" in out

    @pytest.mark.parametrize(
        "constraint,algorithms",
        [
            # a constant divisor: the bound-consistent propagator
            ("int_div(x, 3, q)", [ALG_DIV_C_EQ]),
            # a variable divisor: x = p + r, p = q * y, abs(x) = abs(p) + abs(r), abs(r) <= abs(y) - 1, and the
            # redundant abs(p) = abs(q) * abs(y)
            ("int_div(x, y, q)", [ALG_MUL_EQ, ALG_SUM_EQ] + [ALG_ABS_EQ] * 5 + [ALG_SUM_EQ, ALG_LEQ_C, ALG_MUL_EQ]),
        ],
    )
    def test_build_model_int_div(self, constraint: str, algorithms: list[int]) -> None:
        model = build_model(
            parse(f"var -9..9: x;\nvar -3..3: y;\nvar -9..9: q;\nconstraint {constraint};\nsolve satisfy;")
        )
        assert [prop[1] for prop in model.problem.propagators] == algorithms

    def test_solve_fzn_int_div_by_a_variable_on_wide_domains(self) -> None:
        # var int has the bounds -2^27..2^27: a new domain from a product of bounds went past int32
        out = solve_fzn(
            "var int: x :: output_var;\nvar int: y :: output_var;\nvar int: q :: output_var;\n"
            "constraint int_eq(x, -7);\nconstraint int_eq(y, 2);\nconstraint int_div(x, y, q);\nsolve satisfy;"
        )
        assert "q = -3;" in out

    @pytest.mark.parametrize(
        "constraint,algorithms,count_first",
        [
            # a variable value: one reified equality for each x_i, and their sum is the count
            ("count_eq(x, y, n)", [ALG_EQ_REIF] * 3 + [ALG_SUM_EQ], None),
            # a variable count: a new count variable, then the comparison; count_geq(x, y, c) is count <= c, and
            # count_leq(x, y, c) is c <= count
            ("count_geq(x, 2, n)", [ALG_COUNT_EQ, ALG_LEQ_C], True),
            ("count_leq(x, 2, n)", [ALG_COUNT_EQ, ALG_LEQ_C], False),
            # both
            ("count_geq(x, y, n)", [ALG_EQ_REIF] * 3 + [ALG_SUM_EQ, ALG_LEQ_C], True),
        ],
    )
    def test_build_model_count_with_a_variable(
        self, constraint: str, algorithms: list[int], count_first: bool | None
    ) -> None:
        model = build_model(
            parse(f"var 1..3: y;\nvar 0..3: n;\narray [1..3] of var 1..3: x;\nconstraint {constraint};\nsolve satisfy;")
        )
        propagators = model.problem.propagators
        assert [prop[1] for prop in propagators] == algorithms
        if count_first is not None:
            # the count is the last variable of the propagator before the comparison
            count, n = propagators[-2][0][-1], model.vars["n"]
            assert propagators[-1][0] == ([count, n] if count_first else [n, count])

    def test_build_model_count_eq_constant_count_uses_count_eq_c(self) -> None:
        # a constant count routes to the specialized count_eq_c propagator, no auxiliary counter variable
        model = build_model(parse("array [1..3] of var 1..3: x;\nconstraint count_eq(x, 2, 2);\nsolve satisfy;"))
        assert [prop[1] for prop in model.problem.propagators] == [ALG_COUNT_EQ_C]
        assert model.problem.propagators[0][2] == [2, 2]  # params = [value, count]

    def test_build_model_count_eq_variable_count_uses_count_eq(self) -> None:
        # a variable count still uses the variable-counter propagator
        model = build_model(
            parse("var 0..3: n;\narray [1..3] of var 1..3: x;\nconstraint count_eq(x, 2, n);\nsolve satisfy;")
        )
        assert [prop[1] for prop in model.problem.propagators] == [ALG_COUNT_EQ]

    def test_solve_fzn_count_leq(self) -> None:
        # count_leq(x, 2, 2): 2 is at most the number of x_i equal to 2; with c fixed to 1, a and b must be 2
        out = solve_fzn(
            "var 1..3: a :: output_var;\nvar 1..3: b :: output_var;\nvar 1..3: c :: output_var;\n"
            "constraint int_eq(c, 1);\n"
            "array [1..3] of var int: x = [a, b, c];\n"
            "constraint count_leq(x, 2, 2);\n"
            "solve satisfy;"
        )
        assert "a = 2;" in out and "b = 2;" in out and "c = 1;" in out

    def test_build_model_count_leq_maps_to_count_geq_c(self) -> None:
        model = build_model(parse("array [1..3] of var 1..3: x;\nconstraint count_leq(x, 2, 2);\nsolve satisfy;"))
        assert [prop[1] for prop in model.problem.propagators] == [ALG_COUNT_GEQ_C]
        assert model.problem.propagators[0][2] == [2, 2]

    def test_solve_fzn_count_geq_too_many_unsatisfiable(self) -> None:
        # count_geq(x, 2, 1): 1 is at least the number of x_i equal to 2, but all three are 2 -> inconsistent
        out = solve_fzn(
            "var 2..2: a;\nvar 2..2: b;\nvar 2..2: c;\n"
            "array [1..3] of var int: x = [a, b, c];\n"
            "constraint count_geq(x, 2, 1);\n"
            "solve satisfy;"
        )
        assert "----------" not in out

    def test_build_model_count_geq_maps_to_count_leq_c(self) -> None:
        model = build_model(parse("array [1..3] of var 1..3: x;\nconstraint count_geq(x, 2, 1);\nsolve satisfy;"))
        assert [prop[1] for prop in model.problem.propagators] == [ALG_COUNT_LEQ_C]
        assert model.problem.propagators[0][2] == [2, 1]

    def test_build_model_nvalue_maps_to_nvalue(self) -> None:
        # n is declared first (index 0), a/b/c next; nvalue puts the x variables first and the count last
        model = build_model(
            parse(
                "var 0..3: n;\nvar 0..2: a;\nvar 0..2: b;\nvar 0..2: c;\n"
                "array [1..3] of var int: x = [a, b, c];\n"
                "constraint fzn_nvalue(n, x);\nsolve satisfy;"
            )
        )
        (propagator,) = model.problem.propagators
        assert propagator[1] == ALG_NVALUE
        assert list(propagator[0]) == [1, 2, 3, 0]

    def test_solve_fzn_if_then_else_var_int(self) -> None:
        # y = if c then x else 0, x and y in 0..2: c true gives 3 solutions, c false gives 3; the constant becomes a
        # fixed variable
        out = solve_fzn(
            "var bool: c :: output_var;\nvar 0..2: x :: output_var;\nvar 0..2: y :: output_var;\n"
            "array [1..2] of var bool: cs = [c, true];\narray [1..2] of var int: xs = [x, 0];\n"
            "constraint nucs_if_then_else_var_int(cs, xs, y);\nsolve satisfy;",
            all_solutions=True,
        )
        solutions = set()
        for block in out.split("----------")[:-1]:
            values = dict(line.rstrip(";").split(" = ") for line in block.split("\n") if " = " in line)
            solutions.add((values["c"] == "true", int(values["x"]), int(values["y"])))
        assert solutions == {(c, x, x if c else 0) for c in (False, True) for x in range(3)}

    def test_solve_fzn_if_then_else_int(self) -> None:
        # y = if a then 3 elseif b then 7 else 5: every constant value becomes a fixed variable
        out = solve_fzn(
            "var bool: a :: output_var;\nvar bool: b :: output_var;\nvar 0..9: y :: output_var;\n"
            "array [1..3] of var bool: cs = [a, b, true];\n"
            "constraint nucs_if_then_else_int(cs, [3, 7, 5], y);\nsolve satisfy;",
            all_solutions=True,
        )
        solutions = set()
        for block in out.split("----------")[:-1]:
            values = dict(line.rstrip(";").split(" = ") for line in block.split("\n") if " = " in line)
            solutions.add((values["a"] == "true", values["b"] == "true", int(values["y"])))
        expected = {(a, b, 3 if a else 7 if b else 5) for a in (False, True) for b in (False, True)}
        assert solutions == expected

    def test_solve_fzn_member_int(self) -> None:
        # an unsorted array with a repeat: x ranges over its distinct values only
        out = solve_fzn(
            "var 0..8: x :: output_var;\nconstraint nucs_member_int([7, 3, 5, 3], x);\nsolve satisfy;",
            all_solutions=True,
        )
        assert sorted(int(line.split(" = ")[1].rstrip(";")) for line in out.split("\n") if " = " in line) == [3, 5, 7]

    def test_build_model_member_int_reif_sparse_maps_to_member_reif(self) -> None:
        # an unsorted array with a repeat still gives the sorted distinct values the propagator expects
        model = build_model(
            parse("var 0..9: x;\nvar bool: b;\nconstraint nucs_member_int_reif([7, 3, 5, 3], x, b);\nsolve satisfy;")
        )
        (propagator,) = model.problem.propagators
        assert propagator[1] == ALG_MEMBER_REIF
        assert list(propagator[2]) == [3, 5, 7]

    def test_solve_fzn_member_int_reif(self) -> None:
        out = solve_fzn(
            "var 0..8: x :: output_var;\nvar bool: b :: output_var;\n"
            "constraint nucs_member_int_reif([7, 3, 5, 3], x, b);\nsolve satisfy;",
            all_solutions=True,
        )
        solutions = set()
        for block in out.split("----------")[:-1]:
            values = dict(line.rstrip(";").split(" = ") for line in block.split("\n") if " = " in line)
            solutions.add((int(values["x"]), values["b"] == "true"))
        assert solutions == {(x, x in (3, 5, 7)) for x in range(9)}

    def test_solve_fzn_nvalue_counts_distinct(self) -> None:
        out = solve_fzn(
            "var 0..3: n :: output_var;\nvar 1..1: a;\nvar 1..1: b;\nvar 2..2: c;\n"
            "array [1..3] of var int: x = [a, b, c];\n"
            "constraint fzn_nvalue(n, x);\nsolve satisfy;"
        )
        assert "n = 2;" in out  # {1, 1, 2} -> 2 distinct values

    def test_solve_fzn_nvalue_one_forces_all_equal(self) -> None:
        # n = 1 forces a single distinct value: the intersection of [0,5], [2,3], [3,9] is {3}
        out = solve_fzn(
            "var 1..1: n;\nvar 0..5: a :: output_var;\nvar 2..3: b :: output_var;\nvar 3..9: c :: output_var;\n"
            "array [1..3] of var int: x = [a, b, c];\n"
            "constraint fzn_nvalue(n, x);\nsolve satisfy;",
            all_solutions=True,
        )
        assert out.count("----------") == 1
        assert "a = 3;" in out and "b = 3;" in out and "c = 3;" in out

    def test_build_model_value_precede_maps_to_value_precede(self) -> None:
        model = build_model(
            parse("array [1..3] of var 0..3: x;\nconstraint fzn_value_precede_int(1, 2, x);\nsolve satisfy;")
        )
        (propagator,) = model.problem.propagators
        assert propagator[1] == ALG_VALUE_PRECEDE
        assert propagator[2] == [1, 2]  # params [s, t]

    def test_solve_fzn_value_precede_solves(self) -> None:
        # value 1 must precede value 2: 5 of the 9 (a, b) pairs remain, and a is never 2
        out = solve_fzn(
            "var 0..2: a :: output_var;\nvar 0..2: b :: output_var;\n"
            "array [1..2] of var int: x = [a, b];\n"
            "constraint fzn_value_precede_int(1, 2, x);\nsolve satisfy;",
            all_solutions=True,
        )
        assert out.count("----------") == 5
        assert "a = 2;" not in out

    def test_build_model_value_precede_chain_maps_to_one_chain(self) -> None:
        # a 3-value chain posts a single chain propagator: k, the smallest value, the chain, the index table
        model = build_model(
            parse("array [1..4] of var 0..3: x;\nconstraint fzn_value_precede_chain_int([1, 2, 3], x);\nsolve satisfy;")
        )
        propagators = model.problem.propagators
        assert [p[1] for p in propagators] == [ALG_VALUE_PRECEDE_CHAIN]
        assert propagators[0][2] == [3, 1, 1, 2, 3, 0, 1, 2]

    def test_build_model_value_precede_chain_repeated_value_maps_to_pairwise(self) -> None:
        # a repeated value has no single chain index, so each consecutive pair gets its own value_precede
        model = build_model(
            parse("array [1..4] of var 0..3: x;\nconstraint fzn_value_precede_chain_int([1, 2, 1], x);\nsolve satisfy;")
        )
        propagators = model.problem.propagators
        assert [p[1] for p in propagators] == [ALG_VALUE_PRECEDE, ALG_VALUE_PRECEDE]
        assert [p[2] for p in propagators] == [[1, 2], [2, 1]]

    def test_solve_fzn_value_precede_chain_solves(self) -> None:
        # chain [0, 1, 2] over 3 vars: enumerate and compare with the brute-force chain semantics
        from itertools import product

        def valid(xs):  # type: ignore[no-untyped-def]
            return all(xs[:i].count(prev) > 0 for i, v in enumerate(xs) for prev in [v - 1] if 1 <= v <= 2)

        out = solve_fzn(
            "var 0..2: a :: output_var;\nvar 0..2: b :: output_var;\nvar 0..2: c :: output_var;\n"
            "array [1..3] of var int: x = [a, b, c];\n"
            "constraint fzn_value_precede_chain_int([0, 1, 2], x);\nsolve satisfy;",
            all_solutions=True,
        )
        expected = sum(1 for xs in product(range(3), repeat=3) if valid(xs))
        assert out.count("----------") == expected

    def test_build_model_lex_less_maps_to_lexleq_with_sentinels(self) -> None:
        # a and b are variables 0 to 3; lex_less becomes lexleq over (a ++ [1]) and (b ++ [0]), with the constants at 4
        # and 5
        model = build_model(
            parse(
                "var 0..1: a0;\nvar 0..1: a1;\nvar 0..1: b0;\nvar 0..1: b1;\n"
                "array [1..2] of var int: a = [a0, a1];\narray [1..2] of var int: b = [b0, b1];\n"
                "constraint fzn_lex_less_int(a, b);\nsolve satisfy;"
            )
        )
        (propagator,) = model.problem.propagators
        assert propagator[1] == ALG_LEXLEQ
        one, zero = model.var_index_of(1), model.var_index_of(0)
        assert list(propagator[0]) == [0, 1, one, 2, 3, zero]  # (a ++ [1]) ++ (b ++ [0])

    @pytest.mark.parametrize("constraint, strict", [("fzn_lex_less_int", True), ("fzn_lex_lesseq_int", False)])
    @pytest.mark.parametrize("x_nb, y_nb", list(itertools.product(range(4), repeat=2)))
    def test_solve_fzn_lex_on_arrays_of_different_lengths(
        self, constraint: str, strict: bool, x_nb: int, y_nb: int
    ) -> None:
        # the order of Python tuples is the lexicographic order of MiniZinc, also when one array is a prefix of the
        # other: (1,) < (1, 0); before the fix, lexleq cut x ++ y in the middle, and lex_less on lengths 3 and 2 gave 26
        # solutions instead of 12
        a = [f"a{i}" for i in range(x_nb)]
        b = [f"b{i}" for i in range(y_nb)]
        out = solve_fzn(
            "".join(f"var 0..1: {v} :: output_var;\n" for v in a + b)
            + f"array [1..{x_nb}] of var int: a = [{', '.join(a)}];\n"
            + f"array [1..{y_nb}] of var int: b = [{', '.join(b)}];\n"
            + f"constraint {constraint}(a, b);\nsolve satisfy;",
            all_solutions=True,
        )
        expected = sum(
            1
            for x in itertools.product(range(2), repeat=x_nb)
            for y in itertools.product(range(2), repeat=y_nb)
            if (x < y if strict else x <= y)
        )
        assert out.count("----------") == expected, (x_nb, y_nb)

    def test_solve_fzn_lex_less_solves(self) -> None:
        from itertools import product

        out = solve_fzn(
            "var 0..1: a0 :: output_var;\nvar 0..1: a1 :: output_var;\n"
            "var 0..1: b0 :: output_var;\nvar 0..1: b1 :: output_var;\n"
            "array [1..2] of var int: a = [a0, a1];\narray [1..2] of var int: b = [b0, b1];\n"
            "constraint fzn_lex_less_int(a, b);\nsolve satisfy;",
            all_solutions=True,
        )
        # count strict-lex pairs over {0,1}^2: (a0,a1) <_lex (b0,b1)
        expected = sum(1 for a in product(range(2), repeat=2) for b in product(range(2), repeat=2) if a < b)
        assert out.count("----------") == expected

    def test_solve_fzn_lex_greater_solves_via_swap(self) -> None:
        # MiniZinc lowers lex_greater(a, b) to fzn_lex_less_int(b, a); check the swapped form solves
        from itertools import product

        out = solve_fzn(
            "var 0..1: a0 :: output_var;\nvar 0..1: a1 :: output_var;\n"
            "var 0..1: b0 :: output_var;\nvar 0..1: b1 :: output_var;\n"
            "array [1..2] of var int: a = [a0, a1];\narray [1..2] of var int: b = [b0, b1];\n"
            "constraint fzn_lex_less_int(b, a);\nsolve satisfy;",  # a >_lex b
            all_solutions=True,
        )
        expected = sum(1 for a in product(range(2), repeat=2) for b in product(range(2), repeat=2) if a > b)
        assert out.count("----------") == expected

    def test_build_model_increasing_maps_to_increasing(self) -> None:
        model = build_model(parse("array [1..3] of var 0..2: x;\nconstraint fzn_increasing_int(x);\nsolve satisfy;"))
        assert [prop[1] for prop in model.problem.propagators] == [ALG_INCREASING]

    def test_solve_fzn_increasing_solve(self) -> None:
        # non-decreasing triples over {0, 1, 2}: there are C(3 + 3 - 1, 3) = 10 of them
        out = solve_fzn(
            "array [1..3] of var 0..2: x :: output_array([1..3]);\nconstraint fzn_increasing_int(x);\nsolve satisfy;",
            all_solutions=True,
        )
        assert out.count("----------") == 10
        assert "x = array1d(1..3, [0, 1, 1]);" in out
        assert "x = array1d(1..3, [2, 1, 0]);" not in out  # not non-decreasing

    def test_build_model_strictly_increasing_maps_to_strictly_increasing(self) -> None:
        model = build_model(
            parse("array [1..3] of var 0..4: x;\nconstraint fzn_strictly_increasing_int(x);\nsolve satisfy;")
        )
        assert [prop[1] for prop in model.problem.propagators] == [ALG_STRICTLY_INCREASING]

    def test_solve_fzn_strictly_increasing_solve(self) -> None:
        # strictly increasing triples over {0..4}: there are C(5, 3) = 10 of them
        out = solve_fzn(
            "array [1..3] of var 0..4: x :: output_array([1..3]);\n"
            "constraint fzn_strictly_increasing_int(x);\nsolve satisfy;",
            all_solutions=True,
        )
        assert out.count("----------") == 10
        assert "x = array1d(1..3, [0, 1, 2]);" in out
        assert "x = array1d(1..3, [0, 0, 1]);" not in out  # not strictly increasing

    def test_build_model_decreasing_reuses_increasing_on_reversed_list(self) -> None:
        # a, b, c are variables 0, 1, 2; decreasing reuses the increasing propagator over the reversed list
        model = build_model(
            parse("var 0..3: a;\nvar 0..3: b;\nvar 0..3: c;\nconstraint fzn_decreasing_int([a, b, c]);\nsolve satisfy;")
        )
        (propagator,) = model.problem.propagators
        assert propagator[1] == ALG_INCREASING
        assert list(propagator[0]) == [2, 1, 0]  # increasing over [c, b, a] == a >= b >= c

    def test_solve_fzn_decreasing_solve(self) -> None:
        # non-increasing triples over {0, 1, 2}: there are C(3 + 3 - 1, 3) = 10 of them
        out = solve_fzn(
            "var 0..2: a :: output_var;\nvar 0..2: b :: output_var;\nvar 0..2: c :: output_var;\n"
            "constraint fzn_decreasing_int([a, b, c]);\nsolve satisfy;",
            all_solutions=True,
        )
        assert out.count("----------") == 10
        assert "a = 2;\nb = 1;\nc = 0;" in out
        assert "a = 0;\nb = 1;\nc = 2;" not in out  # increasing not allowed

    def test_build_model_strictly_decreasing_reuses_strictly_increasing_on_reversed_list(self) -> None:
        model = build_model(
            parse(
                "var 0..4: a;\nvar 0..4: b;\nvar 0..4: c;\n"
                "constraint fzn_strictly_decreasing_int([a, b, c]);\nsolve satisfy;"
            )
        )
        (propagator,) = model.problem.propagators
        assert propagator[1] == ALG_STRICTLY_INCREASING
        assert list(propagator[0]) == [2, 1, 0]

    def test_solve_fzn_strictly_decreasing_solve(self) -> None:
        # strictly decreasing triples over {0..4}: there are C(5, 3) = 10 of them
        out = solve_fzn(
            "var 0..4: a :: output_var;\nvar 0..4: b :: output_var;\nvar 0..4: c :: output_var;\n"
            "constraint fzn_strictly_decreasing_int([a, b, c]);\nsolve satisfy;",
            all_solutions=True,
        )
        assert out.count("----------") == 10
        assert "a = 2;\nb = 1;\nc = 0;" in out

    def test_solve_fzn_circuit(self) -> None:
        # 3 nodes, 1-based successors: the only Hamiltonian circuits are the two 3-cycles
        out = solve_fzn(
            "var 1..3: a :: output_var;\nvar 1..3: b :: output_var;\nvar 1..3: c :: output_var;\n"
            "array [1..3] of var int: x = [a, b, c];\n"
            "constraint nucs_circuit(x, 1);\n"
            "solve satisfy;",
            all_solutions=True,
        )
        # (a,b,c) = (2,3,1) or (3,1,2); the subtour solutions like (1,3,2) are excluded
        assert out.count("----------") == 2
        assert "a = 2;\nb = 3;\nc = 1;" in out and "a = 3;\nb = 1;\nc = 2;" in out

    def test_solve_fzn_circuit_zero_based(self) -> None:
        # 3 nodes with 0-based successors: the offset is a parameter, so the successors are used as they are. Only the
        # two 3-cycles are circuits.
        out = solve_fzn(
            "var 0..2: a :: output_var;\nvar 0..2: b :: output_var;\nvar 0..2: c :: output_var;\n"
            "array [1..3] of var int: x = [a, b, c];\n"
            "constraint nucs_circuit(x, 0);\n"
            "solve satisfy;",
            all_solutions=True,
        )
        # 0->1->2->0 = (1,2,0) and 0->2->1->0 = (2,0,1); subtour solutions are excluded
        assert out.count("----------") == 2
        assert "a = 1;\nb = 2;\nc = 0;" in out and "a = 2;\nb = 0;\nc = 1;" in out

    def test_build_model_circuit_uses_variables_directly(self) -> None:
        # the offset is a parameter: ALLDIFFERENT + CIRCUIT_CHAINS only, no shifted copies, for each offset
        for offset, domain in ((0, "0..2"), (1, "1..3"), (-4, "-4..-2")):
            model = build_model(
                parse(f"array [1..3] of var {domain}: x;\nconstraint nucs_circuit(x, {offset});\nsolve satisfy;")
            )
            assert [prop[1] for prop in model.problem.propagators] == [ALG_ALLDIFFERENT, ALG_CIRCUIT_CHAINS]
            assert len(model.problem.domains) == 3
            assert model.problem.propagators[1][2] == [offset]

    def test_solve_fzn_circuit_self_loop_unsatisfiable(self) -> None:
        # forcing node 1 to point to itself cannot be part of a single circuit over 3 nodes
        out = solve_fzn(
            "var 1..3: a :: output_var;\nvar 1..3: b :: output_var;\nvar 1..3: c :: output_var;\n"
            "array [1..3] of var int: x = [a, b, c];\n"
            "constraint nucs_circuit(x, 1);\nconstraint int_eq(a, 1);\n"
            "solve satisfy;"
        )
        assert out.strip() == "=====UNSATISFIABLE====="

    def test_build_model_subcircuit_maps_to_alldifferent_and_subcircuit(self) -> None:
        model = build_model(parse("array [1..3] of var 1..3: x;\nconstraint nucs_subcircuit(x, 1);\nsolve satisfy;"))
        # the 1-based numbering is a parameter of the sub-circuit propagator, so x is used as it is
        assert [prop[1] for prop in model.problem.propagators] == [ALG_ALLDIFFERENT, ALG_SUBCIRCUIT]
        assert len(model.problem.domains) == 3
        assert model.problem.propagators[1][2] == [1]

    @pytest.mark.parametrize("name,algorithm", [("nucs_connected", ALG_CONNECTED), ("nucs_tree", ALG_TREE)])
    def test_build_model_subgraph_shifts_the_labels_of_the_nodes(self, name: str, algorithm: int) -> None:
        model = build_model(
            parse(
                "array [1..3] of var bool: ns;\narray [1..2] of var bool: es;\n"
                f"constraint {name}([5, 6], [6, 7], 5, ns, es);\nsolve satisfy;"
            )
        )
        # the nodes, then the edges; the number of nodes, then the two ends of the edges, from 0
        assert model.problem.propagators == [([0, 1, 2, 3, 4], algorithm, [3, 0, 1, 1, 2])]

    def test_solve_fzn_subcircuit_solves_without_duplicates(self) -> None:
        # over 3 nodes: all self-loops, three 2-cycles and two 3-cycles = 6, each found once
        out = solve_fzn(
            "var 1..3: a :: output_var;\nvar 1..3: b :: output_var;\nvar 1..3: c :: output_var;\n"
            "array [1..3] of var int: x = [a, b, c];\n"
            "constraint nucs_subcircuit(x, 1);\nsolve satisfy;",
            all_solutions=True,
        )
        assert out.count("----------") == 6
        assert "a = 1;\nb = 2;\nc = 3;" in out  # the empty sub-circuit (all self-loops)
        assert "a = 2;\nb = 1;\nc = 3;" in out  # the 2-cycle (1 2) with 3 excluded

    def test_solve_fzn_subcircuit_two_cycles_unsatisfiable(self) -> None:
        # 4 nodes pinned to two disjoint 2-cycles (1 2) and (3 4) is not a single sub-circuit
        out = solve_fzn(
            "array [1..4] of var int: x = [a, b, c, d];\n"
            "var 1..4: a;\nvar 1..4: b;\nvar 1..4: c;\nvar 1..4: d;\n"
            "constraint nucs_subcircuit(x, 1);\n"
            "constraint int_eq(a, 2);\nconstraint int_eq(b, 1);\n"
            "constraint int_eq(c, 4);\nconstraint int_eq(d, 3);\n"
            "solve satisfy;"
        )
        assert out.strip() == "=====UNSATISFIABLE====="

    def test_solve_fzn_inverse(self) -> None:
        # 1-based inverse permutations: y is the inverse of x; fixing x pins y
        out = solve_fzn(
            "array [1..3] of var 1..3: x;\narray [1..3] of var 1..3: y :: output_array([1..3]);\n"
            "constraint nucs_inverse(x, y, 1, 1);\n"
            "constraint int_eq(x[1], 2);\nconstraint int_eq(x[2], 3);\nconstraint int_eq(x[3], 1);\n"
            "solve satisfy;"
        )
        # x = [2,3,1] -> inverse y = [3,1,2]
        assert "y = array1d(1..3, [3, 1, 2]);" in out

    def test_solve_fzn_inverse_infers_both_ways(self) -> None:
        out = solve_fzn(
            "array [1..3] of var 1..3: x :: output_array([1..3]);\narray [1..3] of var 1..3: y;\n"
            "constraint nucs_inverse(x, y, 1, 1);\n"
            "constraint int_eq(y[1], 2);\nconstraint int_eq(y[2], 3);\nconstraint int_eq(y[3], 1);\n"
            "solve satisfy;"
        )
        # y = [2,3,1] -> x = inverse = [3,1,2]
        assert "x = array1d(1..3, [3, 1, 2]);" in out

    def test_build_model_inverse_adds_redundant_alldifferents(self) -> None:
        # an alldifferent on each array, and only one for an array that is its own inverse
        for args, algorithms in (
            ("x, y", [ALG_ALLDIFFERENT, ALG_ALLDIFFERENT, ALG_INVERSE]),
            ("x, x", [ALG_ALLDIFFERENT, ALG_INVERSE]),
        ):
            model = build_model(
                parse(
                    "array [1..3] of var 1..3: x;\narray [1..3] of var 1..3: y;\n"
                    f"constraint nucs_inverse({args}, 1, 1);\nsolve satisfy;"
                )
            )
            assert [algorithm for _, algorithm, _ in model.problem.propagators] == algorithms
            assert model.problem.redundant_propagators == list(range(len(algorithms) - 1))

    def test_solve_inverse_with_a_hall_interval_needs_no_search(self) -> None:
        # a, b and c have two values: the alldifferents see it at the root, INVERSE alone only after a decision
        model = build_model(
            parse(
                "var 2..3: a;\nvar 2..3: b;\nvar 2..3: c;\nvar 1..5: d;\nvar 1..5: e;\n"
                "array [1..5] of var int: x = [a, b, c, d, e];\narray [1..5] of var 1..5: y;\n"
                "constraint nucs_inverse(x, y, 1, 1);\nsolve satisfy;"
            )
        )
        solver = BacktrackSolver(model.problem)
        assert solver.find_all() == []
        assert solver.statistics[STATS_IDX_SOLVER_CHOICE_NB] == 0

    def test_build_model_unsupported_builtin(self) -> None:
        with pytest.raises(FznUnsupportedError):
            build_model(parse("var 0..1: x;\nvar 0..1: y;\nconstraint int_pow(x, y, x);\nsolve satisfy;"))

    def test_solve_fzn_var_times_var(self) -> None:
        out = solve_fzn(
            "var 2..2: x :: output_var;\nvar 3..3: y :: output_var;\nvar 0..81: z :: output_var;\n"
            "constraint int_times(x, y, z);\nsolve satisfy;"
        )
        assert "z = 6;" in out  # 2 * 3 = 6

    def test_solve_fzn_int_mod(self) -> None:
        out = solve_fzn(
            "var 17..17: x :: output_var;\nvar 5..5: y :: output_var;\nvar -20..20: z :: output_var;\n"
            "constraint int_mod(x, y, z);\nsolve satisfy;"
        )
        assert "z = 2;" in out  # 17 mod 5 = 2

    def test_solve_fzn_int_mod_negative_dividend(self) -> None:
        # truncated division: the remainder takes the sign of the dividend, so -17 mod 5 = -2
        out = solve_fzn(
            "var -17..-17: x :: output_var;\nvar 5..5: y :: output_var;\nvar -20..20: z :: output_var;\n"
            "constraint int_mod(x, y, z);\nsolve satisfy;"
        )
        assert "z = -2;" in out

    def test_build_model_int_mod_constant_divisor_uses_mod_c_eq(self) -> None:
        # a literal divisor routes to the bound-consistent constant-modulus propagator (no divisor variable)
        model = build_model(parse("var 0..9: x;\nvar -9..9: z;\nconstraint int_mod(x, 5, z);\nsolve satisfy;"))
        algorithms = [prop[1] for prop in model.problem.propagators]
        assert algorithms == [ALG_MOD_C_EQ]
        assert model.problem.propagators[0][2] == [5]  # params = [modulus]

    def test_build_model_int_mod_variable_divisor_uses_mod_eq(self) -> None:
        model = build_model(
            parse("var 0..9: x;\nvar 1..9: y;\nvar -9..9: z;\nconstraint int_mod(x, y, z);\nsolve satisfy;")
        )
        assert [prop[1] for prop in model.problem.propagators] == [ALG_MOD_EQ]

    def test_solve_fzn_int_mod_constant_divisor_prunes_dividend(self) -> None:
        # the constant-modulus propagator also prunes x to the residue class fixed by z (x mod 7 = 3)
        out = solve_fzn(
            "var 0..100: x :: output_var;\nvar 3..3: z :: output_var;\n"
            "constraint int_mod(x, 7, z);\n"
            "solve :: int_search([x], input_order, indomain_min, complete) satisfy;"
        )
        assert "x = 3;" in out  # smallest non-negative x with x mod 7 = 3

    @pytest.mark.parametrize("constraint,implied", HALF_REIFIED_BUILTINS)
    def test_solve_fzn_half_reified_builtin_semantics(self, constraint: str, implied: Callable) -> None:
        # the solutions are exactly the assignments satisfying r -> C: C when r is true, anything when r is false
        out = solve_fzn(
            "var 0..3: x :: output_var;\nvar 0..3: y :: output_var;\n"
            "var bool: a :: output_var;\nvar bool: b :: output_var;\nvar bool: r :: output_var;\n"
            f"constraint {constraint};\nsolve satisfy;",
            all_solutions=True,
        )
        found = set()
        for block in out.split("----------")[:-1]:
            values = dict(line.rstrip(";").split(" = ") for line in block.split("\n") if " = " in line)
            found.add(tuple(int({"true": "1", "false": "0"}.get(values[k], values[k])) for k in "xyabr"))
        expected = {
            (x, y, a, b, r)
            for x, y, a, b, r in itertools.product(range(4), range(4), range(2), range(2), range(2))
            if not r or implied({"x": x, "y": y, "a": a, "b": b})
        }
        assert found == expected

    @pytest.mark.parametrize("operands", ["x, y", "x, 2", "2, x", "x, p[2]", "p[2], x"])
    @pytest.mark.parametrize("name", COMPARISONS)
    def test_solve_fzn_comparison(self, name: str, operands: str) -> None:
        # the three forms share one factory: a wrong order of the operands, or a wrong constant, changes the solutions
        x, y = (operand.replace("p[2]", "2") for operand in operands.split(", "))
        for form, links in (
            (f"int_{name}({operands})", lambda c, r: c),
            (f"int_{name}_reif({operands}, r)", lambda c, r: c == bool(r)),
            (f"int_{name}_imp({operands}, r)", lambda c, r: c or not r),
        ):
            expected = set()
            for values in itertools.product(range(4), range(4), range(2)):
                names = dict(zip("xyr", values))
                if links(COMPARISONS[name](names.get(x, 2), names.get(y, 2)), names["r"]):
                    expected.add(values)
            assert self._solutions_over_x_y_r(form) == expected, form

    @pytest.mark.parametrize("coeffs", [[1], [-1], [1, -1], [-1, 1], [1, 1], [2, -1]])
    @pytest.mark.parametrize("name", ["eq_reif", "ne_reif", "le_reif", "ge_reif", "eq_imp", "ne_imp", "le_imp"])
    def test_solve_fzn_reified_linear(self, name: str, coeffs: list[int]) -> None:
        # each shape of the coefficients has its own operands and its own sign of the constant
        comparison, form = name.split("_")
        for c in (-1, 0, 2):
            expected = set()
            for x, y, r in itertools.product(range(4), range(4), range(2)):
                holds = COMPARISONS[comparison](sum(a * v for a, v in zip(coeffs, (x, y))), c)
                if holds == bool(r) or (form == "imp" and not r):
                    expected.add((x, y, r))
            variables = "[x]" if len(coeffs) == 1 else "[x, y]"
            assert self._solutions_over_x_y_r(f"int_lin_{name}({coeffs}, {variables}, {c}, r)") == expected, c

    @staticmethod
    def _solutions_over_x_y_r(constraint: str) -> set[tuple[int, ...]]:
        """
        Returns the solutions (x, y, r) of a constraint over x, y in 0..3 and the boolean r, where p is [1, 2].
        """
        out = solve_fzn(
            "array [1..2] of int: p = [1, 2];\n"
            "var 0..3: x :: output_var;\nvar 0..3: y :: output_var;\nvar 0..1: r :: output_var;\n"
            f"constraint {constraint};\nsolve satisfy;",
            all_solutions=True,
        )
        solutions = set()
        for block in out.split("----------")[:-1]:
            values = dict(line.rstrip(";").split(" = ") for line in block.split("\n") if " = " in line)
            solutions.add(tuple(int(values[name]) for name in "xyr"))
        return solutions

    @pytest.mark.parametrize(
        "constraint,algorithm,parameters",
        [
            # the constant is the first operand
            ("int_eq_reif(5, x, r)", ALG_EQ_C_REIF, [5]),
            ("int_ne_reif(5, x, r)", ALG_NEQ_C_REIF, [5]),
            ("int_eq_imp(5, x, r)", ALG_EQ_C_IMP, [5]),
            ("int_ne_imp(5, x, r)", ALG_NEQ_C_IMP, [5]),
            ("int_times(5, x, y)", ALG_MUL_C_EQ, [5]),
            # the constant is an element of an array of constants
            ("int_eq_reif(x, p[2], r)", ALG_EQ_C_REIF, [6]),
            ("int_ne_reif(p[2], x, r)", ALG_NEQ_C_REIF, [6]),
            ("int_times(x, p[1], y)", ALG_MUL_C_EQ, [5]),
            ("int_div(x, p[1], y)", ALG_DIV_C_EQ, [5]),
            ("int_mod(x, p[1], y)", ALG_MOD_C_EQ, [5]),
            ("count_eq([x, y], p[1], p[2])", ALG_COUNT_EQ_C, [5, 6]),
            ("array_var_int_element(y, [x, x], p[2])", ALG_ELEMENT_L_EQ_C, [6]),
        ],
    )
    def test_build_model_constant_operand(self, constraint: str, algorithm: int, parameters: list[int]) -> None:
        # a constant that the adapter does not see becomes a variable, and the general propagator
        model = build_model(
            parse(
                "array [1..2] of int: p = [5, 6];\nvar 0..9: x;\nvar 1..9: y;\nvar bool: r;\n"
                f"constraint {constraint};\nsolve satisfy;"
            )
        )
        ((_, posted_algorithm, posted_parameters),) = model.problem.propagators
        assert (posted_algorithm, posted_parameters) == (algorithm, parameters)

    def test_build_model_half_reified_constant_disequality_uses_neq_c_imp(self) -> None:
        model = build_model(parse("var 0..9: x;\nvar bool: r;\nconstraint int_ne_imp(x, 4, r);\nsolve satisfy;"))
        assert [prop[1] for prop in model.problem.propagators] == [ALG_NEQ_C_IMP]
        assert model.problem.propagators[0][2] == [4]

    def test_build_model_set_in_imp_encodings(self) -> None:
        def algorithms(domain: str, values: str) -> list[int]:
            model = build_model(
                parse(f"var {domain}: x;\nvar bool: r;\nconstraint set_in_imp(x, {values}, r);\nsolve satisfy;")
            )
            assert len(model.problem.domains) <= 4  # x, r and at most two constants: no auxiliary booleans
            return [prop[1] for prop in model.problem.propagators]

        assert algorithms("0..9", "2..5") == [ALG_LEQ_C_IMP, ALG_LEQ_C_IMP]  # two-sided range
        assert algorithms("0..9", "0..5") == [ALG_LEQ_C_IMP]  # anchored on x's lower bound
        assert algorithms("0..9", "-3..12") == []  # x is always in the set: nothing to post
        assert algorithms("0..9", "{1, 4, 6}") == [ALG_MEMBER_IMP]

    def test_build_model_bool_connective_imps_need_no_reified_propagator(self) -> None:
        # r -> (a and b) is r <= a, r <= b and r -> (a or b) the clause a or b or not r
        model = build_model(
            parse(
                "var bool: a;\nvar bool: b;\nvar bool: r;\nvar bool: s;\n"
                "constraint bool_and_imp(a, b, r);\nconstraint array_bool_or_imp([a, b], s);\nsolve satisfy;"
            )
        )
        assert [prop[1] for prop in model.problem.propagators] == [ALG_LEQ_C, ALG_LEQ_C, ALG_LINEAR_GEQ_C]


def _wide_linear(builtin: str, coeffs: list[int], domain: tuple[int, int]) -> FznModel:
    """
    Builds the model of one linear constraint, with the constant 7 and a different variable for each coefficient.
    """
    n = len(coeffs)
    return build_model(
        parse(
            "".join(f"var {domain[0]}..{domain[1]}: x{i};\n" for i in range(n))
            + f"constraint {builtin}({coeffs}, [{', '.join(f'x{i}' for i in range(n))}], 7);\nsolve satisfy;"
        )
    )
