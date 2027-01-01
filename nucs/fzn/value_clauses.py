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
variable for each such value. design/lcg.md, 5.4, gives the rules and the reasons, and tells why only some constraints
get clauses.
"""

from collections import Counter
from collections.abc import Callable, Container, Iterable, Sequence
from itertools import combinations, pairwise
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
# and an all_different that needs more clauses for its pairs of variables: n variables with n values need n^2(n - 1)/2
MAX_ALL_DIFFERENT_CLAUSE_NB = 30_000

Literal = tuple[int, int]  # (var_side, value), see LcgSolver
Function = Callable[[int], int]
Table = tuple[list[int], list[tuple[int, ...]]]  # the variables, and the rows
Inverse = tuple[list[int], list[int], int, int]  # the arguments of nucs_inverse


class ValueClauses:
    """
    The clauses on the values of the variables, and the 0/1 variables that they need.

    Each variable of the clauses gets one literal for each value v, true iff the variable is v. Three groups of
    constraints get clauses:

    - the tables around a join or an inverse. A table with columns that are functions of the same variable x is a join:
      it becomes a table on x. The tables with two columns that use a variable of a join or of an inverse come with it,
      and then the inverses, the elements and the permutations that use the same variables;
    - each circuit and subcircuit, alone;
    - each all_different with as many values as variables, alone.

    The propagators of these constraints stay: the clauses are redundant. The other models get no clause. The model
    keeps the list of the 0/1 variables, so that the free search chooses them last.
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
        self.permutations: set[frozenset[int]] = set()  # the variables of the permutations that have their clauses

    def add(self, constraints: list[Constraint]) -> None:
        """
        Adds the clauses to the model.

        :param constraints: the constraints of the model
        :type constraints: list[Constraint]
        """
        by_name: dict[str, list[Constraint]] = {}
        for constraint in constraints:
            by_name.setdefault(constraint.name, []).append(constraint)
        all_differents = [
            self.model.var_list_of(constraint.args[0])
            for name in ("fzn_all_different_int", "all_different_int")
            for constraint in by_name.get(name, [])
        ]
        tables: list[Table] = []
        inverses: list[Inverse] = []
        table_constraints = by_name.get("nucs_table_int", [])
        if table_constraints:
            for constraint in constraints:
                self._read_function(constraint)
            inverses = [inverse for c in by_name.get("nucs_inverse", []) if (inverse := self.read_inverse(c))]
            tables = self._read_tables(table_constraints, {x for i in inverses for x in i[0] + i[1]})
        # before the first literal, like the tables: a value that is removed needs no literal. And after the tables,
        # which must not see the variables of an all_different as those of a join
        for variables in all_differents:
            self.remove_fixed_values(variables)
        for variables, rows in tables:
            self._add_table(variables, rows)
        # an inverse gives literals to all its variables, so another one can follow it
        while linked := [inverse for inverse in inverses if self._share(inverse[0] + inverse[1], self.literals)]:
            for inverse in linked:
                self._add_inverse(*inverse)
                inverses.remove(inverse)
        if self.literals:
            for constraint in by_name.get("array_var_int_element", []):
                self._add_element(constraint)
            for variables in all_differents:
                if self._share(variables, self.literals):
                    self._add_permutation(variables)
        # after the elements, which must not see the literals of a circuit or of an all_different alone: their clauses
        # cost more than they give
        for name in ("nucs_circuit", "nucs_subcircuit"):
            for constraint in by_name.get(name, []):
                self._add_circuit(constraint)
        for variables in all_differents:
            self._add_all_different(variables)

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

    def values_of(self, variable: int) -> Sequence[int] | None:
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

    def _is_fixed(self, variable: int) -> bool:
        """
        Tells whether a variable has only one value. It is often a constant, which has one variable in the whole model.

        :param variable: the variable
        :type variable: int

        :return: True if and only if the variable has one value
        :rtype: bool
        """
        lo, hi = self.model.problem.domains[variable]
        return lo == hi

    def _share(self, variables: Iterable[int], others: Container[int]) -> bool:
        """
        Tells whether a variable of a constraint is one of other variables, so that clauses can go from one constraint
        to the other. A fixed variable tells nothing: without this rule, two constraints with the same constant would be
        linked.

        :param variables: the variables of the constraint
        :type variables: Iterable[int]
        :param others: the other variables
        :type others: Container[int]

        :return: True if and only if a variable that is not fixed is in others
        :rtype: bool
        """
        return any(variable in others and not self._is_fixed(variable) for variable in variables)

    def _read_tables(self, constraints: list[Constraint], others: set[int]) -> list[Table]:
        """
        Reads the tables that get clauses: the joins, and the tables with two columns that use a variable of a join or
        one of the other variables. A table with a fixed column gets no clause for this column, but its rows remove
        values of the other variable.

        :param constraints: the table constraints
        :type constraints: list[Constraint]
        :param others: the other variables
        :type others: set[int]

        :return: the tables, with their possible rows
        :rtype: list[Table]
        """
        tables: list[Table] = []
        pairs: list[tuple[Constraint, list[int]]] = []
        for constraint in constraints:
            columns = self.model.var_list_of(constraint.args[0])
            joined = self._joined_table(constraint, columns)
            if joined:
                tables.append(joined)
            elif len(columns) == 2:
                pairs.append((constraint, columns))
        variables = others.union(self.values)
        for constraint, columns in pairs:
            linked = self._share(columns, variables)
            if linked or any(self._is_fixed(variable) for variable in columns):
                table = self._possible_rows(columns, self._rows_of(constraint, 2))
                if table and linked:
                    tables.append(table)
        return tables

    def read_inverse(self, constraint: Constraint) -> Inverse | None:
        """
        Reads an inverse constraint.

        :param constraint: the inverse constraint
        :type constraint: Constraint

        :return: its two arrays and their offsets, or None when a variable has too many values
        :rtype: Optional[Inverse]
        """
        f, invf = (self.model.var_list_of(term) for term in constraint.args[:2])
        if any(self.values_of(variable) is None for variable in f + invf):
            return None
        f_offset, invf_offset = (self.model.const_of(term) for term in constraint.args[2:])
        return f, invf, f_offset, invf_offset

    def _joined_table(self, constraint: Constraint, columns: list[int]) -> Table | None:
        """
        Reads a table, with one column on x in the place of all the columns that are functions of the same variable x.

        :param constraint: the table constraint
        :type constraint: Constraint
        :param columns: the variables of its columns
        :type columns: list[int]

        :return: the variables, two at most, and the possible rows; None when no two columns are functions of the same
                 variable, when more than two columns are left, or when _possible_rows refuses the table
        :rtype: Optional[Table]
        """
        roots = [self._root_of(variable) for variable in columns]
        # the first root that two columns share: with another one, more than two columns are left
        root = next((x for i, (x, _) in enumerate(roots) if x in [other for other, _ in roots[:i]]), None)
        kept = [i for i, (x, _) in enumerate(roots) if x != root]
        if root is None or len(kept) > 1 or root in [columns[i] for i in kept]:  # functions in a cycle can give a copy
            return None
        joined = [i for i in range(len(columns)) if i not in kept]
        antecedents: dict[tuple[int, ...], list[int]] = {}
        for value in self.values_of(root) or ():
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

    def _possible_rows(self, variables: list[int], rows: list[tuple[int, ...]]) -> Table | None:
        """
        Removes the rows with an impossible value, and records the values that the others permit.

        :param variables: the variables of a table
        :type variables: list[int]
        :param rows: its rows
        :type rows: list[tuple[int, ...]]

        :return: the variables and the possible rows; None when a variable has too many values, or is there twice, or
                 when there are too many rows or none
        :rtype: Optional[Table]
        """
        columns = [self.values_of(variable) for variable in variables]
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
        values = self.values_of(variable)
        assert values
        self.clauses += [[_at_least(variable, values[0])], [_at_most(variable, values[-1])]]
        self.clauses += [[_at_most(variable, v), _at_least(variable, w)] for v, w in pairwise(values) if w > v + 1]
        literals = self.literals[variable] = dict.fromkeys(values, _at_most(variable, values[0]))
        for value in values[1:-1]:
            self.model.value_variables.append(self.model.problem.add_variable((0, 1)))
            literals[value] = _at_least(self.model.value_variables[-1], 1)
            self.link(self.model.value_variables[-1], variable, value)
        if len(values) > 1:
            literals[values[-1]] = _at_least(variable, values[-1])
            self.clauses.append(list(literals.values()))
        return literals

    def link(self, value_variable: int, variable: int, value: int) -> None:
        """
        Adds the clauses that make a 0/1 variable 1 iff a variable has a value.

        :param value_variable: the 0/1 variable
        :type value_variable: int
        :param variable: the variable
        :type variable: int
        :param value: the value
        :type value: int
        """
        literal = _at_least(value_variable, 1)
        self.clauses += [
            [_negate(literal), _at_least(variable, value)],
            [_negate(literal), _at_most(variable, value)],
            [literal, _at_most(variable, value - 1), _at_least(variable, value + 1)],
        ]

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
        index = self.model.var_index_of(constraint.args[0])
        if index not in self.literals:
            return
        y = self.model.var_index_of(constraint.args[2])  # makes a variable when y is a constant
        elements = self.model.var_list_of(constraint.args[1])
        reached = [(value, elements[value - 1]) for value in self.literals[index] if 1 <= value <= len(elements)]
        columns = [self.values_of(variable) for variable in (y, *(x for _, x in reached))]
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

    def _add_inverse(self, f: list[int], invf: list[int], f_offset: int, invf_offset: int) -> None:
        """
        Adds the clauses of an inverse: f[i] is j iff invf[j] is i. When one of the two values is impossible, the other
        one is too.

        :param f: the variables of the first array
        :type f: list[int]
        :param invf: the variables of the second array
        :type invf: list[int]
        :param f_offset: the value of a variable of f that gives the first variable of invf
        :type f_offset: int
        :param invf_offset: the value of a variable of invf that gives the first variable of f
        :type invf_offset: int
        """
        invf_literals = [self._literals_of(variable) for variable in invf]
        for i, variable in enumerate(f, invf_offset):
            f_literals = self._literals_of(variable)
            for j, others in enumerate(invf_literals, f_offset):
                literal, other = f_literals.get(j), others.get(i)
                if literal and other:
                    self.clauses += [[_negate(literal), other], [literal, _negate(other)]]
                elif impossible := literal or other:
                    self.clauses.append([_negate(impossible)])

    def _add_circuit(self, constraint: Constraint) -> None:
        """
        Adds the clauses of a circuit or of a subcircuit: each node is the successor of a node. In a circuit, no node is
        its own successor, except a node that is alone.

        :param constraint: the circuit or subcircuit constraint
        :type constraint: Constraint
        """
        successors = self.model.var_list_of(constraint.args[0])
        self._add_permutation(successors)
        if constraint.name == "nucs_circuit" and len(successors) > 1:
            for node, variable in enumerate(successors, self.model.const_of(constraint.args[1])):
                if node in self.literals.get(variable, ()):
                    self.clauses.append([_negate(self.literals[variable][node])])

    def remove_fixed_values(self, variables: list[int]) -> None:
        """
        Removes the values of the fixed variables of an all_different from the possible values of its other variables.

        :param variables: the variables
        :type variables: list[int]
        """
        fixed = {self.model.problem.domains[variable][DOMAIN_MIN] for variable in variables if self._is_fixed(variable)}
        if not fixed:
            return
        for variable in variables:
            values = self.values_of(variable)
            if values is not None and not self._is_fixed(variable):
                # with no value left, the model has no solution: the propagator finds it
                self.values[variable] = [value for value in values if value not in fixed] or values

    def _add_all_different(self, variables: list[int]) -> None:
        """
        Adds the clauses of an all_different with as many values as variables: one of the variables has each value, and
        only one. Adds none when the pairs of variables need more than MAX_ALL_DIFFERENT_CLAUSE_NB.

        :param variables: the variables
        :type variables: list[int]
        """
        columns = [self.values_of(variable) for variable in variables]
        variable_nbs = Counter(value for column in columns for value in column or ())
        if None in columns or not len(variables) == len(set(variables)) == len(variable_nbs):
            return
        if sum(nb * (nb - 1) // 2 for nb in variable_nbs.values()) > MAX_ALL_DIFFERENT_CLAUSE_NB:
            return
        self._add_permutation(variables)
        literals = [self._literals_of(variable) for variable in variables]
        for value in sorted(variable_nbs):
            column = [_negate(others[value]) for others in literals if value in others]
            self.clauses += [list(pair) for pair in combinations(column, 2)]

    def _add_permutation(self, variables: list[int]) -> None:
        """
        Adds the clauses of variables that are all different, when they have as many values as variables: one of the
        variables has each value. Adds them once, when an all_different and a circuit have the same variables.

        :param variables: the variables
        :type variables: list[int]
        """
        columns = [self.values_of(variable) for variable in variables]
        values = {value for column in columns if column is not None for value in column}
        permutation = frozenset(variables)
        if None in columns or len(values) != len(variables) or permutation in self.permutations:
            return
        self.permutations.add(permutation)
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
