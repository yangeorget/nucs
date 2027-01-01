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
"""
The domain-consistent filters of a FlatZinc model, for the constraints that ask for one with the annotation domain.

The domains of NuCS are intervals, so an all_different or an inverse cannot remove a value that is inside a domain. The
filters of this module do it on 0/1 variables, one for each value of a variable. The elements that use one of these
variables as their index read the same 0/1 variables. design/propagators.md, "Values inside the domains", gives the
reasons.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING

from nucs.fzn.parser import Constraint
from nucs.fzn.value_clauses import Inverse, ValueClauses
from nucs.propagators.propagators import ALG_ALLDIFFERENT_VALUES, ALG_EQ_IMP

if TYPE_CHECKING:
    from nucs.fzn.model import FznModel

# the 0/1 variables of one filter: 200 variables with 200 values, the limit of a variable. The trigger map compares each
# cell of a propagator with all the others when a variable is there more than once (0.4 s for 50,000 cells, 2.6 s for
# 180,000), and no time limit stops it. The largest filter of the MiniZinc Challenges has 2,704 cells
MAX_ENTRY_NB = 40_000


class ValueFilters:
    """
    The filters, and the 0/1 variables that they need.

    An all_different and an inverse get a filter when they have the annotation domain. The filter is redundant: the
    propagators of the constraint stay. With :class:`BacktrackSolver`, the model must also have an element whose index is
    one of their variables: else the values that the filter removes reach no other constraint, and the filter costs more
    than it gives.
    """

    def __init__(self, model: "FznModel", value_clauses: ValueClauses) -> None:
        """
        Inits with no filter.

        :param model: the model, whose variables are allocated and whose constraints are posted
        :type model: FznModel
        :param value_clauses: the values of the variables, and the 0/1 variables that the model already has for them
        :type value_clauses: ValueClauses
        """
        self.model = model
        self.value_clauses = value_clauses
        self.entries: dict[tuple[int, int], int] = {}  # (x, v): the 0/1 variable that is 1 iff x = v

    def add(self, constraints: list[Constraint]) -> None:
        """
        Adds the filters to the model.

        :param constraints: the constraints of the model
        :type constraints: list[Constraint]
        """
        asking = [c for c in constraints if any(ann.name == "domain" for ann in c.annotations)]
        inverses = [
            inverse
            for constraint in asking
            if constraint.name == "nucs_inverse"
            and (inverse := self.value_clauses.read_inverse(constraint))
            and all(map(self._is_small, inverse[:2]))
        ]
        all_differents = [
            variables
            for constraint in asking
            if constraint.name in ("fzn_all_different_int", "all_different_int")
            and self._is_small(variables := self.model.var_list_of(constraint.args[0]))
        ]
        filtered = {x for variables in all_differents for x in variables}.union(*(f + invf for f, invf, *_ in inverses))
        elements = [
            (index, constraint)
            for constraint in (constraints if filtered else [])
            if constraint.name == "array_var_int_element"
            and (index := self.model.var_index_of(constraint.args[0])) in filtered
        ]
        if not self.model.stores_clauses and not elements:
            return
        # all the values first: a 0/1 variable of a value that is removed later would be in no filter
        for variables in all_differents:
            self.value_clauses.remove_fixed_values(variables)
        for inverse in inverses:
            self._remove_values_without_pair(inverse)
        # f[i] = j and invf[j] = i have the same 0/1 variable
        for inverse in inverses:
            for x, j, y, i in self._pairs_of(inverse):
                if (y, i) not in self.entries:
                    self._set_entry(y, i, self._entry_of(x, j))
        # with the clauses, which link invf to the 0/1 variables, one filter is enough for an inverse
        groups = [side for f, invf, *_ in inverses for side in ([f] if self.model.stores_clauses else [f, invf])]
        for group in dict.fromkeys(map(tuple, groups + all_differents)):
            self._add_filter(group)
        for index, constraint in elements:
            self._add_element(index, constraint)

    def _is_small(self, variables: Sequence[int]) -> bool:
        """
        Tells whether variables that are all different can have a filter: none has too many values, and the filter has
        MAX_ENTRY_NB 0/1 variables at most.

        :param variables: the variables
        :type variables: Sequence[int]

        :return: True if and only if they can have a filter
        :rtype: bool
        """
        columns = [self.value_clauses.values_of(variable) for variable in variables]
        return None not in columns and len(columns) * len(set().union(*(c or () for c in columns))) <= MAX_ENTRY_NB

    def _entry_of(self, variable: int, value: int) -> int:
        """
        Returns the 0/1 variable that is 1 iff a variable has a value. The first call makes it, when the clauses on the
        values do not have one.

        :param variable: the variable
        :type variable: int
        :param value: one of its possible values
        :type value: int

        :return: the 0/1 variable
        :rtype: int
        """
        if (variable, value) not in self.entries:
            literal = self.value_clauses.literals.get(variable, {}).get(value)
            if literal is not None and literal[0] >> 1 != variable:  # the others are bounds of the variable
                self.entries[variable, value] = literal[0] >> 1
            else:
                self.model.value_variables.append(self.model.problem.add_variable((0, 1)))
                self._set_entry(variable, value, self.model.value_variables[-1])
        return self.entries[variable, value]

    def _set_entry(self, variable: int, value: int, entry: int) -> None:
        """
        Makes a 0/1 variable the one of a value. With BacktrackSolver, the filter of the variable links the two.

        :param variable: the variable
        :type variable: int
        :param value: one of its possible values
        :type value: int
        :param entry: the 0/1 variable
        :type entry: int
        """
        self.entries[variable, value] = entry
        if self.model.stores_clauses:
            self.value_clauses.link(entry, variable, value)

    def _pairs_of(self, inverse: Inverse) -> list[tuple[int, int, int, int]]:
        """
        Returns the values of an inverse that go together: f[i] = j and invf[j] = i.

        :param inverse: the arguments of the inverse constraint
        :type inverse: Inverse

        :return: f[i], j, invf[j] and i, when both values are possible
        :rtype: list[tuple[int, int, int, int]]
        """
        f, invf, f_offset, invf_offset = inverse
        columns = [set(self.value_clauses.values_of(y) or ()) for y in invf]
        return [
            (x, j, invf[j - f_offset], i)
            for i, x in enumerate(f, invf_offset)
            for j in self.value_clauses.values_of(x) or ()
            if 0 <= j - f_offset < len(invf) and i in columns[j - f_offset]
        ]

    def _remove_values_without_pair(self, inverse: Inverse) -> None:
        """
        Removes a value of a variable of an inverse when the value that goes with it is impossible.

        :param inverse: the arguments of the inverse constraint
        :type inverse: Inverse
        """
        possible: dict[int, set[int]] = {variable: set() for variable in inverse[0] + inverse[1]}
        for x, j, y, i in self._pairs_of(inverse):
            possible[x].add(j)
            possible[y].add(i)
        if all(possible.values()):  # else the model has no solution: the propagators find it
            self.value_clauses.values.update({variable: sorted(values) for variable, values in possible.items()})

    def _add_filter(self, variables: Sequence[int]) -> None:
        """
        Adds the filter of variables that are all different.

        :param variables: the variables
        :type variables: Sequence[int]
        """
        columns = [self.value_clauses.values_of(variable) or () for variable in variables]
        values = sorted({value for column in columns for value in column})
        entries = [
            # a value that a variable does not have needs no 0/1 variable of its own
            self._entry_of(variable, value) if value in column else self.model.var_index_of(0)
            for variable, column in zip(variables, map(set, columns), strict=True)
            for value in values
        ]
        # redundant: a call costs much more than one of the other propagators, so it waits for them
        self.model.problem.add_propagator(ALG_ALLDIFFERENT_VALUES, [*variables, *entries], values, redundant=True)

    def _add_element(self, index: int, constraint: Constraint) -> None:
        """
        Links the 0/1 variables of an index to the elements: if the index is v, then x[v] = y. So v is impossible when
        x[v] and y have no common value.

        :param index: the index, a variable with 0/1 variables
        :type index: int
        :param constraint: the element constraint
        :type constraint: Constraint
        """
        elements = self.model.var_list_of(constraint.args[1])
        y = self.model.var_index_of(constraint.args[2])
        for value in self.value_clauses.values_of(index) or ():
            if 1 <= value <= len(elements):
                self.model.problem.add_propagator(ALG_EQ_IMP, [self._entry_of(index, value), elements[value - 1], y])
