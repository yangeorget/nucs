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
Redundant clauses on the values of the variables of a FlatZinc model, for :class:`LcgSolver`.

The domains of NuCS are intervals, and a literal of :class:`LcgSolver` is a bound. So a table cannot remove a value that
is inside a domain, and no learned clause can say that x is not v. The clauses of this module give the two, with one 0/1
variable for each such value. design/lcg.md, 5.4, gives the rules and the reasons, and tells why only some tables get
clauses.
"""

from collections.abc import Callable, Sequence
from itertools import pairwise
from typing import TYPE_CHECKING

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN
from nucs.fzn.parser import Constraint

if TYPE_CHECKING:
    from nucs.fzn.model import FznModel

# a variable with more values, or a table with more rows, gets no clauses
MAX_VALUE_NB = 200
MAX_ROW_NB = 2000
# and so does an element that needs more clauses: their number is the product of two domains, up to 80,000
MAX_ELEMENT_CLAUSE_NB = 2000

Literal = tuple[int, int]  # (var_side, value), see LcgSolver
Function = Callable[[int], int]


class ValueClauses:
    """
    The clauses on the values of the variables, and the 0/1 variables that they need.

    A table with columns that are functions of the same variable x becomes a table on x. Each variable of such a table
    gets one literal for each value v, true iff the variable is v. The clauses then state these tables, and the other
    tables, the elements and the permutations that use the same variables. The propagators of these constraints stay:
    the clauses are redundant. A model with no such table gets no clause.
    """

    def __init__(self, model: "FznModel") -> None:
        """
        Inits with no clause.

        :param model: the model, whose variables are allocated and whose constraints are posted
        :type model: FznModel
        """
        self.model = model
        self.clauses = model.clauses
        self.functions: dict[int, tuple[int, Function]] = {}  # y: (x, f) when a constraint states y = f(x)
        self.values: dict[int, Sequence[int]] = {}  # the possible values of the variables of the tables, ascending
        self.literals: dict[int, dict[int, Literal]] = {}  # for each variable with literals, the one of each value

    def add(self, constraints: list[Constraint]) -> None:
        """
        Adds the clauses to the model.

        :param constraints: the constraints of the model
        :type constraints: list[Constraint]
        """
        table_constraints = [constraint for constraint in constraints if constraint.name == "nucs_table_int"]
        if not table_constraints:
            return
        for constraint in constraints:
            self._read_function(constraint)
        # all the tables before the first literal: each one can remove values, which then need no literal
        others: list[tuple[Constraint, list[int]]] = []
        tables: list[tuple[list[int], list[tuple[int, ...]]]] = []
        for constraint in table_constraints:
            columns = self.model.var_list_of(constraint.args[0])
            joined = self._joined_table(constraint, columns)
            if joined:
                tables.append(joined)
            elif len(columns) == 2:
                others.append((constraint, columns))
        if not tables:
            return
        joined_variables = set(self.values)
        for constraint, columns in others:
            if not joined_variables.isdisjoint(columns) and (
                table := self._possible_rows(columns, self._rows_of(constraint, 2))
            ):
                tables.append(table)
        for variables, rows in tables:
            self._add_table(variables, rows)
        for constraint in constraints:
            if constraint.name == "array_var_int_element":
                self._add_element(constraint)
        for constraint in constraints:
            if constraint.name in ("fzn_all_different_int", "all_different_int"):
                self._add_permutation(self.model.var_list_of(constraint.args[0]))

    def _read_function(self, constraint: Constraint) -> None:
        """
        Records a constraint that states y = f(x): a division or a remainder by a constant, or a linear equality on two
        variables that defines one of them.

        :param constraint: the constraint
        :type constraint: Constraint
        """
        if constraint.name in ("int_div", "int_mod"):
            divisor = self.model.constant_of(constraint.args[1])
            if divisor is None or divisor <= 0:
                return
            x, y = self.model.var_index_of(constraint.args[0]), self.model.var_index_of(constraint.args[2])
            if self.model.problem.domains[x][DOMAIN_MIN] >= 0:  # the divisions of MiniZinc and Python differ below 0
                self.functions[y] = x, _quotient(divisor) if constraint.name == "int_div" else _remainder(divisor)
        elif constraint.name == "int_lin_eq":
            defined = [ann.args[0] for ann in constraint.annotations if ann.name == "defines_var" and ann.args]
            coeffs = self.model.int_list_of(constraint.args[0]) if defined else []
            if len(coeffs) != 2:
                return
            variables, y = self.model.var_list_of(constraint.args[1]), self.model.var_index_of(defined[0])
            if y in variables and variables[0] != variables[1]:
                position = variables.index(y)
                if abs(coeffs[position]) == 1:
                    c = self.model.const_of(constraint.args[2])
                    self.functions[y] = variables[1 - position], _linear(coeffs[position], coeffs[1 - position], c)

    def _root_of(self, variable: int) -> tuple[int, list[Function]]:
        """
        Follows the functions from a variable to the one that gives its value.

        :param variable: the variable
        :type variable: int

        :return: the last variable, and the functions from it to the first one, in the order to apply them
        :rtype: tuple[int, list[Function]]
        """
        path: list[Function] = []
        seen = {variable}
        while variable in self.functions and self.functions[variable][0] not in seen:
            variable, function = self.functions[variable]
            seen.add(variable)
            path.append(function)
        return variable, path[::-1]

    def _values_of(self, variable: int) -> Sequence[int] | None:
        """
        Returns the possible values of a variable.

        :param variable: the variable
        :type variable: int

        :return: the values, in ascending order, or None when there are more than MAX_VALUE_NB
        :rtype: Optional[Sequence[int]]
        """
        if variable in self.values:
            return self.values[variable]
        lo, hi = self.model.problem.domains[variable]
        values = self.model.sparse_values.get(variable, range(lo, hi + 1))
        return values if len(values) <= MAX_VALUE_NB else None

    def _joined_table(
        self, constraint: Constraint, columns: list[int]
    ) -> tuple[list[int], list[tuple[int, ...]]] | None:
        """
        Reads a table, with one column on x in the place of all the columns that are functions of the same variable x.

        :param constraint: the table constraint
        :type constraint: Constraint
        :param columns: the variables of its columns
        :type columns: list[int]

        :return: the variables, two at most, and the possible rows; None when no two columns are functions of the same
                 variable, when more than two columns are left, or when _possible_rows refuses the table
        :rtype: Optional[tuple[list[int], list[tuple[int, ...]]]]
        """
        roots = [self._root_of(variable) for variable in columns]
        # the first root that two columns share: with another one, more than two columns are left
        root = next((x for i, (x, _) in enumerate(roots) if x in [other for other, _ in roots[:i]]), None)
        kept = [i for i, (x, _) in enumerate(roots) if x != root]
        if root is None or len(kept) > 1 or root in [columns[i] for i in kept]:  # functions in a cycle can give a copy
            return None
        joined = [i for i in range(len(columns)) if i not in kept]
        antecedents: dict[tuple[int, ...], list[int]] = {}
        for value in self._values_of(root) or ():
            antecedents.setdefault(tuple(_apply(roots[i][1], value) for i in joined), []).append(value)
        rows = [
            (*(row[i] for i in kept), value)
            for row in self._rows_of(constraint, len(columns))
            for value in antecedents.get(tuple(row[i] for i in joined), ())
        ]
        return self._possible_rows([columns[i] for i in kept] + [root], rows)

    def _rows_of(self, constraint: Constraint, column_nb: int) -> list[tuple[int, ...]]:
        """
        Returns the rows of a table constraint, each one once.

        :param constraint: the table constraint
        :type constraint: Constraint
        :param column_nb: the number of columns
        :type column_nb: int

        :return: the rows
        :rtype: list[tuple[int, ...]]
        """
        cells = iter(self.model.int_list_of(constraint.args[1]))
        return list(dict.fromkeys(zip(*[cells] * column_nb, strict=True)))

    def _possible_rows(
        self, variables: list[int], rows: list[tuple[int, ...]]
    ) -> tuple[list[int], list[tuple[int, ...]]] | None:
        """
        Removes the rows with an impossible value, and records the values that the others permit.

        :param variables: the variables of a table
        :type variables: list[int]
        :param rows: its rows
        :type rows: list[tuple[int, ...]]

        :return: the variables and the possible rows; None when a variable has too many values, or is there twice, or
                 when there are too many rows or none
        :rtype: Optional[tuple[list[int], list[tuple[int, ...]]]]
        """
        columns = [self._values_of(variable) for variable in variables]
        if None in columns or len(set(variables)) < len(variables):
            return None
        possible = [set(column or ()) for column in columns]
        rows = [row for row in rows if all(value in column for value, column in zip(row, possible, strict=True))]
        if not 0 < len(rows) <= MAX_ROW_NB:
            return None
        for variable, column in zip(variables, zip(*rows, strict=True), strict=True):
            self.values[variable] = sorted(set(column))
        return variables, rows

    def _literals_of(self, variable: int) -> dict[int, Literal]:
        """
        Returns the literals of the values of a variable, which has at most MAX_VALUE_NB of them. The first call makes
        them, with the clauses that link them to the bounds.

        The first and the last value need no 0/1 variable: a bound states them.

        :param variable: the variable
        :type variable: int

        :return: for each possible value, in ascending order, the literal that is true iff the variable has this value
        :rtype: dict[int, Literal]
        """
        if variable in self.literals:
            return self.literals[variable]
        values = self._values_of(variable)
        assert values
        self.clauses += [[_at_least(variable, values[0])], [_at_most(variable, values[-1])]]
        self.clauses += [[_at_most(variable, v), _at_least(variable, w)] for v, w in pairwise(values) if w > v + 1]
        literals = self.literals[variable] = dict.fromkeys(values, _at_most(variable, values[0]))
        for value in values[1:-1]:
            literal = literals[value] = _at_least(self.model.problem.add_variable((0, 1)), 1)
            self.clauses += [
                [_negate(literal), _at_least(variable, value)],
                [_negate(literal), _at_most(variable, value)],
                [literal, _at_most(variable, value - 1), _at_least(variable, value + 1)],
            ]
        if len(values) > 1:
            literals[values[-1]] = _at_least(variable, values[-1])
            self.clauses.append(list(literals.values()))
        return literals

    def _add_table(self, variables: list[int], rows: list[tuple[int, ...]]) -> None:
        """
        Adds the clauses of a table: a value of a variable needs one of the values that the rows give with it.

        :param variables: the variables, two at most
        :type variables: list[int]
        :param rows: the rows
        :type rows: list[tuple[int, ...]]
        """
        literals = [self._literals_of(variable) for variable in variables]
        if len(variables) == 1:
            return  # the literals are enough: only the values of the rows have one
        for i, others in enumerate(reversed(literals)):
            supports: dict[int, list[Literal]] = {value: [] for value in literals[i]}
            for row in rows:
                # a later table can have removed a value of the row
                if row[i] in supports and row[1 - i] in others:
                    supports[row[i]].append(others[row[1 - i]])
            self.clauses += [
                [_negate(literals[i][value]), *support]
                for value, support in supports.items()
                if len(support) < len(others)
            ]

    def _add_element(self, constraint: Constraint) -> None:
        """
        Adds the clauses of a constraint x[i] = y, when the values of i have literals: if i is v, then x[v] and y have
        the same value. Adds none when there are more than MAX_ELEMENT_CLAUSE_NB.

        :param constraint: the element constraint
        :type constraint: Constraint
        """
        index, y = self.model.var_index_of(constraint.args[0]), self.model.var_index_of(constraint.args[2])
        if index not in self.literals:
            return
        elements = self.model.var_list_of(constraint.args[1])
        reached = [(value, elements[value - 1]) for value in self.literals[index] if 1 <= value <= len(elements)]
        columns = [self._values_of(variable) for variable in (y, *(x for _, x in reached))]
        if None in columns:
            return
        y_value_nb, *x_value_nbs = [len(column or ()) for column in columns]
        if sum(x_value_nbs) + len(reached) * y_value_nb > MAX_ELEMENT_CLAUSE_NB:
            return
        y_literals = self._literals_of(y)
        for value, x in reached:
            is_elsewhere, x_literals = _negate(self.literals[index][value]), self._literals_of(x)
            for literals, others in ((x_literals, y_literals), (y_literals, x_literals)):
                self.clauses += [
                    [is_elsewhere, _negate(literal), *([others[v]] if v in others else [])]
                    for v, literal in literals.items()
                ]

    def _add_permutation(self, variables: list[int]) -> None:
        """
        Adds the clauses of an all_different with as many values as variables, when a variable has literals: one of the
        variables has each value.

        :param variables: the variables
        :type variables: list[int]
        """
        if not any(variable in self.literals for variable in variables):
            return
        columns = [self._values_of(variable) for variable in variables]
        values = {value for column in columns if column is not None for value in column}
        if None in columns or len(values) != len(variables):
            return
        literals = [self._literals_of(variable) for variable in variables]
        self.clauses += [[column[value] for column in literals if value in column] for value in sorted(values)]


def _at_least(variable: int, value: int) -> Literal:
    return (variable << 1) | DOMAIN_MIN, value


def _at_most(variable: int, value: int) -> Literal:
    return (variable << 1) | DOMAIN_MAX, value


def _negate(literal: Literal) -> Literal:
    var_side, value = literal
    return var_side ^ 1, value - 1 if var_side & 1 == DOMAIN_MIN else value + 1


def _quotient(divisor: int) -> Function:
    return lambda x: x // divisor


def _remainder(divisor: int) -> Function:
    return lambda x: x % divisor


def _linear(a: int, b: int, c: int) -> Function:
    # a * y + b * x = c, where a is 1 or -1
    return lambda x: a * (c - b * x)


def _apply(functions: list[Function], value: int) -> int:
    for function in functions:
        value = function(value)
    return value
