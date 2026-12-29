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
            # no table: the element alone gets no literal
            "var 1..2: i;\nvar 0..3: x;\nvar 0..3: y;\nconstraint array_var_int_element(i, [x, y], x);\n",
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

    def test_find_all_against_backtrack_solver(self) -> None:
        # the debug mode checks each explanation; the 0/1 variables must have one value for each solution, else a
        # solution comes more than once
        solution_nb = clause_nb = 0
        for seed in range(200):
            text = random_text(random.Random(seed))
            expected_model = build_model(parse(text))
            expected = sorted(tuple(s.tolist()) for s in BacktrackSolver(expected_model.problem).find_all())
            model = build_model(parse(text), lcg=True)
            solver = LcgSolver(model.problem, searches=search_heuristics(model), debug=True, clauses=model.clauses)
            variable_nb = len(expected_model.problem.domains)
            found = sorted(tuple(solution.tolist()[:variable_nb]) for solution in solver.find_all())
            assert found == expected, f"seed {seed}\n{text}"
            solution_nb += len(expected)
            clause_nb += len(model.clauses)
        assert solution_nb > 1000 and clause_nb > 3000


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
