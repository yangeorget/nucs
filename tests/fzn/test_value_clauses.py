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
from itertools import combinations

import pytest

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN
from nucs.fzn import value_clauses
from nucs.fzn.model import FznModel, build_model
from nucs.fzn.parser import parse
from nucs.fzn.search_annotations import search_heuristics
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver
from nucs.solvers.lcg.lcg_solver import LcgSolver

# The simplest join: the last two columns are the same variable, so the table is on x and y, with the rows (0, 0),
# (1, 1), (3, 0) and (3, 1). x has the values 0, 1 and 3, so [x = 1] is the only literal that needs a 0/1 variable.
JOINED_COPY = (
    "var 0..3: x;\nvar 0..1: y;\nconstraint nucs_table_int([x, y, y], [0,0,0, 1,1,1, 3,0,0, 3,1,1, 7,1,1, 1,0,1]);\n"
)
# q and r are the quotient and the remainder of z = y - 1 by 2
JOINED_TABLE = """var 0..1: x;
var 1..4: y;
var 0..3: z;
var 0..1: q;
var 0..1: r;
constraint int_lin_eq([1,-1],[y,z],1):: defines_var(z);
constraint int_div(z,2,q):: defines_var(q);
constraint int_mod(z,2,r):: defines_var(r);
"""
# f has the indices 1..2 and the values 5..6, invf has the indices 5..6 and the values 1..2, and f[2] = 5
INVERSE = """var 5..6: f1;
var 5..5: f2;
var 1..2: invf5;
var 1..2: invf6;
constraint nucs_inverse([f1, f2], [invf5, invf6], 5, 1);
"""


class TestValueClauses:
    def test_joined_copies(self) -> None:
        model = build_lcg_model(JOINED_COPY)
        x, y, b = range(3)  # b is [x = 1]
        assert model.problem.domains == [(0, 3), (0, 1), (0, 1)]
        assert clauses_of(model) == {
            # x is in 0..3, not 2
            frozenset({ge(x, 0)}),
            frozenset({le(x, 3)}),
            frozenset({le(x, 1), ge(x, 3)}),
            # b <=> x = 1, and x has one of its values
            frozenset({le(b, 0), ge(x, 1)}),
            frozenset({le(b, 0), le(x, 1)}),
            frozenset({ge(b, 1), le(x, 0), ge(x, 2)}),
            frozenset({le(x, 0), ge(b, 1), ge(x, 3)}),
            # y is in 0..1
            frozenset({ge(y, 0)}),
            frozenset({le(y, 1)}),
            frozenset({le(y, 0), ge(y, 1)}),
            # x = 0 needs y = 0, and x = 1 needs y = 1; x = 3 goes with each value of y
            frozenset({ge(x, 1), le(y, 0)}),
            frozenset({le(b, 0), ge(y, 1)}),
            # y = 0 needs x = 0 or x = 3, and y = 1 needs x = 1 or x = 3
            frozenset({ge(y, 1), le(x, 0), ge(x, 3)}),
            frozenset({le(y, 0), ge(b, 1), ge(x, 3)}),
        }

    def test_the_table_stays_a_propagator(self) -> None:
        # the clauses are redundant: BacktrackSolver gets the same problem without them
        assert len(build_lcg_model(JOINED_COPY).problem.propagators) == 1
        model = build_model(parse(JOINED_COPY + "solve satisfy;"))
        assert model.clauses == []
        assert len(model.problem.domains) == 2

    def test_join_gives_a_table_on_the_common_variable(self) -> None:
        # the rows (x, q, r) are (0, 0, 1), (1, 1, 0) and (1, 1, 1): y is 2 with x = 0, and 3 or 4 with x = 1
        joined = build_lcg_model(JOINED_TABLE + "constraint nucs_table_int([x, q, r], [0,0,1, 1,1,0, 1,1,1]);\n")
        x, y, _z, _q, _r = range(5)
        clauses = clauses_of(joined)
        assert {frozenset({ge(y, 2)}), frozenset({le(y, 4)})} <= clauses  # y = 1 has no row
        assert frozenset({ge(x, 1), le(y, 2)}) in clauses  # x = 0 needs y = 2
        assert {var_side >> 1 for clause in clauses for var_side, _ in clause} == {x, y, 5}  # 5 is [y = 3]

    @pytest.mark.parametrize(
        "text",
        [
            # no join: the clauses of such a table, on two variables, cost as much as they give
            "var 0..3: x;\nvar 0..3: y;\nconstraint nucs_table_int([x, y], [0,1, 1,2]);\n",
            # three columns, and no two of them on a common variable
            "var 0..3: x;\nvar 0..3: y;\nvar 0..3: z;\nconstraint nucs_table_int([x, y, z], [0,1,2, 1,2,3]);\n",
            # three columns are left after the join
            "var 0..3: x;\nvar 0..3: y;\nvar 0..3: z;\nconstraint nucs_table_int([x, y, z, z], [0,1,2,2]);\n",
            # too many values of x
            "var 0..200: x;\nvar 0..3: y;\nconstraint nucs_table_int([x, y, y], [0,1,1, 1,2,2]);\n",
            # no possible row
            "var 0..3: x;\nvar 0..3: y;\nconstraint nucs_table_int([x, y, y], [0,4,4, 4,0,0, 1,2,3]);\n",
            # an inverse with no table: the clauses win less often than they lose
            INVERSE,
            # an inverse with a variable that has too many values: the table on another variable gets nothing
            (
                "var 1..2: f1;\nvar 1..300: f2;\nvar 1..2: g1;\nvar 1..2: g2;\nvar 0..3: x;\n"
                "constraint nucs_inverse([f1, f2], [g1, g2], 1, 1);\nconstraint nucs_table_int([f1, x], [1,1, 2,2]);\n"
            ),
            # a table that does not use the variables of the inverse
            INVERSE + "var 0..3: x;\nvar 0..3: y;\nconstraint nucs_table_int([x, y], [0,1, 1,2]);\n",
            # a table that shares only a constant with the inverse: the model has one variable for each constant
            (
                "var 1..2: f2;\nvar 1..2: g2;\nvar 1..4: x;\nconstraint nucs_inverse([1, f2], [1, g2], 1, 1);\n"
                "constraint nucs_table_int([x, 1], [1,1, 2,1, 4,1]);\n"
            ),
            # a circuit with a variable that has too many values, and one with more values than variables
            "var 1..3: x;\nvar 1..300: y;\nvar 1..3: z;\nconstraint nucs_circuit([x, y, z], 1);\n",
            "var 1..3: x;\nvar 1..4: y;\nvar 1..3: z;\nconstraint nucs_circuit([x, y, z], 1);\n",
            # an all_different with more values than variables: the clauses win as often as they lose
            "var 1..3: x;\nvar 1..4: y;\nvar 1..3: z;\nconstraint fzn_all_different_int([x, y, z]);\n",
            # no table: the element alone gets no literal
            "var 1..2: i;\nvar 0..3: x;\nvar 0..3: y;\nconstraint array_var_int_element(i, [x, y], x);\n",
            # an element with a constant result, on an index with no literal: no new variable for the constant
            (
                "var 1..2: i;\nvar 0..3: x;\nvar 0..3: y;\nconstraint array_var_int_element(i, [x, y], 2);\n"
                "constraint nucs_table_int([x, y], [0,1, 1,2]);\n"
            ),
            # the remainder of a negative value is negative in MiniZinc, so it is not a function here
            (
                "var 0..1: x;\nvar -3..3: y;\nvar -1..1: r;\nvar -1..1: q;\nconstraint int_mod(y, 2, r);\n"
                "constraint int_div(y, 3, q);\nconstraint nucs_table_int([x, q, r], [0,0,1, 1,1,0]);\n"
            ),
        ],
    )
    def test_no_clause(self, text: str) -> None:
        model = build_lcg_model(text)
        assert model.clauses == []
        assert model.problem.domains == build_model(parse(text + "solve satisfy;")).problem.domains

    def test_too_many_rows_give_no_clause(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(value_clauses, "MAX_ROW_NB", 3)
        assert build_lcg_model(JOINED_COPY).clauses == []  # it has 4 possible rows

    def test_a_table_on_a_joined_variable_gets_clauses(self) -> None:
        text = "var 0..1: z;\nvar 0..1: u;\nvar 0..1: v;\n"
        rows = "0,1, 1,0"
        model = build_lcg_model(
            JOINED_COPY
            + text
            + f"constraint nucs_table_int([z, x], [{rows}]);\nconstraint nucs_table_int([u, v], [{rows}]);\n"
        )
        x, y, z, _u, _v = range(5)
        clauses = clauses_of(model)
        # the second table leaves the values 0 and 1 to x, and x = 0 needs z = 1
        assert {frozenset({le(x, 1)}), frozenset({ge(x, 1), ge(z, 1)})} <= clauses
        assert {var_side >> 1 for clause in clauses for var_side, _ in clause} == {x, y, z}  # not u and v

    def test_element_and_permutation_use_the_literals_of_a_table(self) -> None:
        text = (
            "var 1..2: i;\nvar 0..1: x;\nvar 0..1: y;\nvar 0..1: z;\n"
            "constraint nucs_table_int([i, i, z], [1,1,0, 1,1,1, 2,2,0, 2,2,1]);\n"
            "constraint array_var_int_element(i, [x, y], z);\nconstraint fzn_all_different_int([x, y]);\n"
        )
        clauses = clauses_of(build_lcg_model(text))
        i, x, y, z = range(4)
        # i = 2 and y = 1 give z = 1, and i = 2 and z = 1 give y = 1
        assert {frozenset({le(i, 1), le(y, 0), ge(z, 1)}), frozenset({le(i, 1), le(z, 0), ge(y, 1)})} <= clauses
        # x or y is 0, and x or y is 1
        assert {frozenset({le(x, 0), le(y, 0)}), frozenset({ge(x, 1), ge(y, 1)})} <= clauses

    def test_inverse_with_a_table(self) -> None:
        model = build_lcg_model(INVERSE + "var 0..1: x;\nconstraint nucs_table_int([f1, x], [5,0, 6,1]);\n")
        f1, f2, invf5, invf6, x = range(5)
        assert len(model.problem.domains) == 5  # each value is a first or a last one, so a bound states it
        expected = [
            # f1 and x are in their domains, and have one of their values
            *({ge(f1, 5)}, {le(f1, 6)}, {le(f1, 5), ge(f1, 6)}, {ge(x, 0)}, {le(x, 1)}, {le(x, 0), ge(x, 1)}),
            # the table: f1 = 5 <=> x = 0
            *({ge(f1, 6), le(x, 0)}, {le(f1, 5), ge(x, 1)}, {ge(x, 1), le(f1, 5)}, {le(x, 0), ge(f1, 6)}),
            *({ge(f2, 5)}, {le(f2, 5)}),
            *({ge(invf5, 1)}, {le(invf5, 2)}, {le(invf5, 1), ge(invf5, 2)}),
            *({ge(invf6, 1)}, {le(invf6, 2)}, {le(invf6, 1), ge(invf6, 2)}),
            # f1 = 5 <=> invf5 = 1, and f1 = 6 <=> invf6 = 1
            *({ge(f1, 6), le(invf5, 1)}, {le(f1, 5), ge(invf5, 2)}),
            *({le(f1, 5), le(invf6, 1)}, {ge(f1, 6), ge(invf6, 2)}),
            # f2 = 5 <=> invf5 = 2, and f2 is never 6, so invf6 is never 2
            *({ge(f2, 6), ge(invf5, 2)}, {le(f2, 5), le(invf5, 1)}, {le(invf6, 1)}),
        ]
        assert clauses_of(model) == {frozenset(clause) for clause in expected}

    def test_an_inverse_after_another_inverse(self) -> None:
        # only h is in the table: the clauses go from inverse(g, h) to inverse(f, g), also when it is the first one
        declarations = "".join(f"var 1..3: {array}{i};\n" for array in "fgh" for i in (1, 2, 3))
        table = "var 0..2: z;\nconstraint nucs_table_int([h1, z], [1,0, 2,1, 3,2, 1,1]);\n"
        inverses = [
            f"constraint nucs_inverse([{a}1, {a}2, {a}3], [{b}1, {b}2, {b}3], 1, 1);\n" for a, b in ("gh", "fg")
        ]
        model = build_lcg_model(declarations + "".join(inverses) + table)
        assert len(model.value_variables) == 10  # one for each variable with three values
        assert len(build_lcg_model(declarations + "".join(inverses[::-1]) + table).clauses) == len(model.clauses)

    def test_a_constant_links_no_all_different(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # the join gives literals to the constant 1, which is also in the all_different
        monkeypatch.setattr(value_clauses, "MAX_ALL_DIFFERENT_CLAUSE_NB", 0)  # no clauses of its own
        text = "var 0..2: x;\nvar 1..3: y;\nvar 1..3: z;\nconstraint nucs_table_int([1, x, x], [1,0,0, 1,2,2]);\n"
        model = build_lcg_model(text + "constraint fzn_all_different_int([1, y, z]);\n")
        assert model.clauses == build_lcg_model(text).clauses != []

    def test_a_table_with_a_constant_removes_values(self) -> None:
        # the table leaves the values 1 and 4 to x, so x needs no 0/1 variable in the clauses of the circuit
        variables = "".join(f"var 1..4: {name};\n" for name in "xyzu")
        circuit = "constraint nucs_circuit([x, y, z, u], 1);\n"
        table = "constraint nucs_table_int([x, 1], [1,1, 2,3, 4,1]);\n"
        model = build_lcg_model(variables + table + circuit)
        x = 0
        assert len(model.value_variables) == 6  # the values 2 and 3 of y, z and u
        assert frozenset({le(x, 1), ge(x, 4)}) in clauses_of(model)

    @pytest.mark.parametrize("name", ["circuit", "subcircuit"])
    def test_circuit(self, name: str) -> None:
        # the nodes are 2, 3 and 4
        model = build_lcg_model(f"var 2..4: x;\nvar 2..4: y;\nvar 2..4: z;\nconstraint nucs_{name}([x, y, z], 2);\n")
        x, y, z, x3, y3, z3 = range(6)  # x3 is [x = 3]
        clauses = clauses_of(model)
        # a node has the successor 2, and so for 3 and 4
        assert {
            frozenset({le(x, 2), le(y, 2), le(z, 2)}),
            frozenset({ge(x3, 1), ge(y3, 1), ge(z3, 1)}),
            frozenset({ge(x, 4), ge(y, 4), ge(z, 4)}),
        } <= clauses
        # in a circuit, no node is its own successor
        loops = {frozenset({ge(x, 3)}), frozenset({le(y3, 0)}), frozenset({le(z, 3)})}
        assert loops <= clauses if name == "circuit" else loops.isdisjoint(clauses)

    def test_a_circuit_and_an_all_different_on_the_same_variables(self) -> None:
        # the join gives literals to x, so the all_different gets the clauses that the circuit needs, and then its own
        text = (
            "var 1..3: x;\nvar 1..3: y;\nvar 1..3: z;\nvar 0..1: u;\n"
            "constraint nucs_table_int([u, x, x], [0,1,1, 0,2,2, 1,3,3]);\nconstraint nucs_circuit([x, y, z], 1);\n"
        )
        model = build_lcg_model(text + "constraint fzn_all_different_int([z, y, x]);\n")
        pair_nb = 3 * 3  # for each value, one clause for each pair: the clauses of the circuit do not come two times
        assert len(model.clauses) == len(build_lcg_model(text).clauses) + pair_nb

    def test_all_different(self) -> None:
        declarations = "var 1..3: x;\nvar 1..3: y;\nvar 1..3: z;\n"
        model = build_lcg_model(declarations + "constraint fzn_all_different_int([x, y, z]);\n")
        x, y, z, x2, y2, z2 = range(6)  # x2 is [x = 2]
        clauses = clauses_of(model)
        # one variable has each value
        assert {
            frozenset({le(x, 1), le(y, 1), le(z, 1)}),
            frozenset({ge(x2, 1), ge(y2, 1), ge(z2, 1)}),
            frozenset({ge(x, 3), ge(y, 3), ge(z, 3)}),
        } <= clauses
        # and only one
        for v, w in combinations((x, y, z), 2):
            assert {frozenset({ge(v, 2), ge(w, 2)}), frozenset({le(v, 2), le(w, 2)})} <= clauses
        for v, w in combinations((x2, y2, z2), 2):
            assert frozenset({le(v, 0), le(w, 0)}) in clauses

    def test_an_all_different_with_fixed_variables(self) -> None:
        # the values 2 and 4 are not for x, y and z, which keep 1, 3 and 5: only the value 3 needs 0/1 variables
        declarations = "var 1..5: x;\nvar 1..5: y;\nvar 1..5: z;\nvar 4..4: u;\n"
        model = build_lcg_model(declarations + "constraint fzn_all_different_int([x, 2, y, z, u]);\n")
        x, y = 0, 1
        assert len(model.value_variables) == 3
        x3, y3, _ = model.value_variables
        pairs = [(ge(x, 2), ge(y, 2)), (le(x3, 0), le(y3, 0)), (le(x, 4), le(y, 4))]
        holes = [(le(x, 1), ge(x, 3)), (le(x, 3), ge(x, 5))]
        assert {frozenset(pair) for pair in pairs + holes} <= clauses_of(model)

    def test_an_all_different_with_no_value_left(self) -> None:
        model = build_lcg_model("var 1..2: x;\nvar 1..2: y;\nconstraint fzn_all_different_int([x, 1, 2, y]);\n")
        assert LcgSolver(model.problem, debug=True, clauses=model.clauses).find_all() == []

    def test_an_all_different_with_a_variable_two_times(self) -> None:
        # the propagator finds that there is no solution; a clause must not have the same literal two times
        assert build_lcg_model("var 1..2: x;\nconstraint fzn_all_different_int([x, x]);\n").clauses == []

    def test_an_all_different_with_too_many_clauses_gets_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        text = "var 1..3: x;\nvar 1..3: y;\nvar 2..3: z;\nconstraint fzn_all_different_int([x, y, z]);\n"
        pair_nb = 1 + 2 * 3  # x and y have the value 1, and the three variables have each other value
        monkeypatch.setattr(value_clauses, "MAX_ALL_DIFFERENT_CLAUSE_NB", pair_nb)
        assert build_lcg_model(text).clauses
        monkeypatch.setattr(value_clauses, "MAX_ALL_DIFFERENT_CLAUSE_NB", pair_nb - 1)
        assert build_lcg_model(text).clauses == []

    @pytest.mark.parametrize(
        "constraint",
        [
            "constraint nucs_table_int([x, u], [1,1, 2,3, 4,2]);\n",
            "constraint nucs_table_int([u, u], [0,0, 1,1, 3,3]);\nconstraint array_var_int_element(x, [1, 0, 2, 3], v);\n",
        ],
    )
    def test_an_all_different_starts_no_other_clause(self, constraint: str) -> None:
        # the fixed variable removes a value of x and y, which must not link the table to the all_different
        declarations = "".join(f"var 1..4: {name};\n" for name in "xyz") + "var 0..3: u;\nvar 0..3: v;\n"
        all_different = "constraint fzn_all_different_int([x, y, 3, z]);\n"
        alone = build_lcg_model(declarations + all_different)
        table = build_lcg_model(declarations + constraint.split("\n")[0] + "\n")
        model = build_lcg_model(declarations + constraint + all_different)
        assert len(model.clauses) == len(alone.clauses) + len(table.clauses)

    def test_an_element_on_a_circuit_variable_gets_no_clause(self) -> None:
        circuit = "var 1..3: x;\nvar 1..3: y;\nvar 1..3: z;\nvar 0..3: u;\nconstraint nucs_circuit([x, y, z], 1);\n"
        table = "var 0..1: v;\nvar 0..1: w;\nconstraint nucs_table_int([v, w], [0,1, 1,0]);\n"
        element = "constraint array_var_int_element(x, [1, 0, 2], u);\n"
        # with a table, the elements are examined
        model, expected = build_lcg_model(circuit + table + element), build_lcg_model(circuit + table)
        assert len(model.clauses) == len(expected.clauses)

    def test_an_element_with_too_many_clauses_gets_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        table = (
            "var 1..2: i;\nvar 0..3: x;\nvar 0..3: y;\nvar 0..3: z;\nconstraint nucs_table_int([i, i], [1,1, 2,2]);\n"
        )
        element = "constraint array_var_int_element(i, [x, y], z);\n"
        clause_nb = 2 * (4 + 4)  # for each value of i, one clause for each value of x or y, and of z
        monkeypatch.setattr(value_clauses, "MAX_ELEMENT_CLAUSE_NB", clause_nb)
        assert len(build_lcg_model(table + element).problem.domains) > 4  # with the 0/1 variables of x, y and z
        monkeypatch.setattr(value_clauses, "MAX_ELEMENT_CLAUSE_NB", clause_nb - 1)
        model = build_lcg_model(table + element)
        assert len(model.problem.domains) == len(build_model(parse(table + element + "solve satisfy;")).problem.domains)
        assert clauses_of(model) == clauses_of(build_lcg_model(table))

    def test_element_with_index_values_out_of_the_array(self) -> None:
        model = build_lcg_model(
            "var -5..3: i;\nvar 0..1: x;\nvar 0..1: y;\nvar 0..1: z;\n"
            "constraint nucs_table_int([i, i, z], [-5,-5,0, 0,0,1, 2,2,0, 3,3,1]);\n"
            "constraint array_var_int_element(i, [x, y], z);\n"
        )
        solutions = LcgSolver(model.problem, debug=True, clauses=model.clauses).find_all()
        assert sorted(tuple(solution.tolist()[:4]) for solution in solutions) == [(2, 0, 0, 0), (2, 1, 0, 0)]

    @pytest.mark.parametrize(
        "make_text,min_solution_nb", [("table", 1000), ("permutation", 500), ("all_different", 1000)]
    )
    def test_find_all_against_backtrack_solver(self, make_text: str, min_solution_nb: int) -> None:
        # the debug mode checks each explanation; the 0/1 variables must have one value for each solution, else a
        # solution comes more than once
        solution_nb = clause_nb = 0
        for seed in range(200):
            rng = random.Random(seed)
            text = RANDOM_TEXTS[make_text](rng)
            expected_model = build_model(parse(text))
            expected = sorted(tuple(s.tolist()) for s in BacktrackSolver(expected_model.problem).find_all())
            model = build_model(parse(text), lcg=True)
            solver = LcgSolver(model.problem, searches=search_heuristics(model), debug=True, clauses=model.clauses)
            variable_nb = len(expected_model.problem.domains)
            found = sorted(tuple(solution.tolist()[:variable_nb]) for solution in solver.find_all())
            assert found == expected, f"seed {seed}\n{text}"
            solution_nb += len(expected)
            clause_nb += len(model.clauses)
        assert solution_nb > min_solution_nb and clause_nb > 3000


def ge(variable: int, value: int) -> tuple[int, int]:
    return (variable << 1) | DOMAIN_MIN, value


def le(variable: int, value: int) -> tuple[int, int]:
    return (variable << 1) | DOMAIN_MAX, value


def build_lcg_model(text: str) -> FznModel:
    return build_model(parse(text + "solve satisfy;"), lcg=True)


def clauses_of(model: FznModel) -> set[frozenset[tuple[int, int]]]:
    return {frozenset(clause) for clause in model.clauses}


def random_text(rng: random.Random) -> str:
    """
    Makes a small random model: 3 or 4 variables, functions of one of them, tables, and sometimes an element and an
    all_different.

    :param rng: the random generator
    :type rng: random.Random

    :return: the FlatZinc text
    :rtype: str
    """
    names = [f"x{i}" for i in range(rng.randint(3, 4))]
    lines = ["var 0..6: q;", "var 0..1: r;", "var 0..9: p;"]
    for name in names:
        values = sorted(rng.sample(range(7), rng.randint(2, 4)))
        lines.append(f"var {{{', '.join(map(str, values))}}}: {name};" if rng.random() < 0.3 else f"var 0..4: {name};")
    lines += [
        "constraint int_div(x0, 2, q) :: defines_var(q);",
        "constraint int_mod(x0, 2, r) :: defines_var(r);",
        "constraint int_lin_eq([1, -1], [p, q], 1) :: defines_var(p);",  # p = q + 1
    ]
    pool = [*names, "p", "q", "r"]
    for _ in range(rng.randint(1, 3)):
        columns = rng.sample(pool, 2) if rng.random() < 0.3 else rng.sample([rng.choice(names[1:]), "p", "r"], 3)
        rows = [
            [rng.randint(0, {"r": 1, "p": 3, "q": 2}.get(column, 4)) for column in columns]
            for _ in range(rng.randint(5, 20))
        ]
        cells = ", ".join(str(value) for row in rows for value in row)
        lines.append(f"constraint nucs_table_int([{', '.join(columns)}], [{cells}]);")
    if rng.random() < 0.6:
        elements = [rng.choice([*names, "3"]) for _ in range(rng.randint(2, 6))]
        lines.append(
            f"constraint array_var_int_element({rng.choice(pool)}, [{', '.join(elements)}], {rng.choice(pool)});"
        )
    if rng.random() < 0.4:
        lines.append(f"constraint fzn_all_different_int([{', '.join(names)}]);")
    return "\n".join([*lines, "solve satisfy;"])


def random_permutation_text(rng: random.Random) -> str:
    """
    Makes a small random model: a circuit, a subcircuit or an inverse on any index sets, and tables with two columns on
    its variables. A domain can have a hole, or only one value.

    :param rng: the random generator
    :type rng: random.Random

    :return: the FlatZinc text
    :rtype: str
    """
    n = rng.randint(1, 5)
    base, other_base = rng.randint(-2, 3), rng.randint(-2, 3)
    kind = rng.choice(["circuit", "subcircuit", "inverse", "inverse"])
    arrays = {"x": range(base, base + n)}
    if kind == "inverse":
        arrays = {"x": range(other_base, other_base + n), "y": range(base, base + n)}
    lines = ["var 0..2: z;"]
    for array, values in arrays.items():
        for i in range(n):
            domain = sorted(rng.sample(values, rng.randint(max(1, n - 2), n)))
            lines.append(f"var {{{', '.join(map(str, domain))}}}: {array}{i};")
    names = {array: [f"{array}{i}" for i in range(n)] for array in arrays}
    if kind == "inverse":
        lines.append(
            f"constraint nucs_inverse([{', '.join(names['x'])}], [{', '.join(names['y'])}], {other_base}, {base});"
        )
    else:
        lines.append(f"constraint nucs_{kind}([{', '.join(names['x'])}], {base});")
    for _ in range(rng.randint(0, 2)):
        array = rng.choice(list(arrays))
        columns = [rng.choice(names[array]), rng.choice([name for name in (*names[array], "z")])]
        ranges = [range(3) if column == "z" else arrays[array] for column in columns]
        cells = ", ".join(str(rng.choice(values)) for _ in range(rng.randint(3, 12)) for values in ranges)
        lines.append(f"constraint nucs_table_int([{', '.join(columns)}], [{cells}]);")
    return "\n".join([*lines, "solve satisfy;"])


def random_all_different_text(rng: random.Random) -> str:
    """
    Makes a small random model: one to three all_different on some of the same variables and constants, and sometimes a
    table or an element on them. A domain can have a hole, or only one value.

    :param rng: the random generator
    :type rng: random.Random

    :return: the FlatZinc text
    :rtype: str
    """
    names = [f"x{i}" for i in range(rng.randint(2, 5))]
    values = range(-1, len(names) - 1 + rng.randint(0, 1))
    lines = ["var 0..2: z;"]
    for name in names:
        domain = sorted(rng.sample(values, rng.randint(1, len(values))))
        lines.append(f"var {{{', '.join(map(str, domain))}}}: {name};")
    for _ in range(rng.randint(1, 3)):
        terms = rng.sample(names, rng.choice([len(names), rng.randint(2, len(names))]))
        if rng.random() < 0.3:
            terms.insert(rng.randint(0, len(terms)), str(rng.randint(-1, 4)))
        lines.append(f"constraint fzn_all_different_int([{', '.join(terms)}]);")
    if rng.random() < 0.3:
        columns = [rng.choice(names), "z", "z"]
        rows = [[rng.randint(-1, 4), value, value] for value in rng.choices(range(3), k=rng.randint(3, 12))]
        cells = ", ".join(str(value) for row in rows for value in row)
        lines.append(f"constraint nucs_table_int([{', '.join(columns)}], [{cells}]);")
    if rng.random() < 0.3:
        elements = [rng.choice([*names, "3"]) for _ in range(rng.randint(2, 4))]
        lines.append(f"constraint array_var_int_element({rng.choice(names)}, [{', '.join(elements)}], z);")
    return "\n".join([*lines, "solve satisfy;"])


RANDOM_TEXTS = {
    "table": random_text,
    "permutation": random_permutation_text,
    "all_different": random_all_different_text,
}
