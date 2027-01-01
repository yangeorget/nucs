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
The :class:`FznModel` turns the parsed FlatZinc statements into a NuCS :class:`Problem`.

It keeps a symbol table from FlatZinc names to NuCS variables or constants, allocates one NuCS variable per class of
equal variables, and posts each constraint through the builtin registry.
"""

from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np
from numpy.typing import NDArray

from nucs.fzn.builtins import BUILTINS
from nucs.fzn.errors import FznParseError, FznUnsupportedError
from nucs.fzn.parser import (
    Ann,
    ArrayAccess,
    ArrayDecl,
    Constraint,
    Id,
    ParDecl,
    Range,
    SetLit,
    Solve,
    Statement,
    Term,
    VarDecl,
)
from nucs.fzn.value_clauses import ValueClauses
from nucs.fzn.value_filters import ValueFilters
from nucs.problems.problem import Problem
from nucs.propagators.propagators import ALG_MEMBER

# The builtins that state that two variables are equal: an equality class gives them for free. int_lin_eq can also state
# it (see _alias_operands).
_ALIAS_BUILTINS = ("bool2int", "bool_eq", "int_eq")
# The variable selectors that count or weigh the propagators of a variable: they do not see the clauses of a clause store.
DEGREE_SELECTORS = ("occurrence", "most_constrained", "dom_w_deg")


@dataclass(frozen=True)
class OutputItem:
    """
    An output variable or output array, as a slice of the values of the output plan.
    """

    name: str
    is_array: bool
    lo: int  # 0 for a variable
    hi: int
    is_bool: bool
    start: int
    end: int


class OutputPlan:
    """
    The output items of a model, with their terms resolved once.

    All the terms are in one array, so that the values of a solution come from one gather.
    """

    def __init__(self, items: list[OutputItem], terms: list[tuple[int, int]]) -> None:
        """
        Inits the plan.

        :param items: the output items, in output order
        :type items: list[OutputItem]
        :param terms: for each term of the items, in order, the NuCS variable and 0, or -1 and the constant
        :type terms: list[tuple[int, int]]
        """
        self.items = items
        variables = np.array([variable for variable, _ in terms], dtype=np.int64)
        self.is_variable = variables >= 0
        # a constant reads variable 0, then np.where removes it
        self.variables = np.where(self.is_variable, variables, 0)
        self.constants = np.array([constant for _, constant in terms], dtype=np.int64)
        self.all_variables = bool(self.is_variable.all())
        # with no variable term, the solution can be empty: variable 0 does not exist
        self.constant_values: list[int] | None = None if self.is_variable.any() else self.constants.tolist()

    def values(self, solution: NDArray) -> list[int]:
        """
        Returns the values of all the terms of the output items in a solution.

        :param solution: the solution array indexed by NuCS variable
        :type solution: NDArray

        :return: the values, in the order of the terms
        :rtype: list[int]
        """
        if self.constant_values is not None:
            return self.constant_values
        if self.all_variables:
            return solution[self.variables].tolist()
        return np.where(self.is_variable, solution[self.variables], self.constants).tolist()


class FznModel:
    """
    A symbol table and NuCS problem built from parsed FlatZinc statements.
    """

    def __init__(self, lcg: bool = False, free_search: bool = False) -> None:
        """
        Inits an empty model.

        :param lcg: whether LcgSolver will solve the model: the clauses are then not in the problem, but in the clauses
                    attribute, which the solver needs, unless the search uses one of DEGREE_SELECTORS. Defaults to False
        :type lcg: bool
        :param free_search: whether the search will be free (-f): it does not use the selectors of the annotations, so
                            DEGREE_SELECTORS change nothing. Defaults to False
        :type free_search: bool
        """
        self.lcg = lcg
        self.free_search = free_search
        self.stores_clauses = lcg  # build changes it for a search that uses one of DEGREE_SELECTORS
        self.clauses: list[list[tuple[int, int]]] = []  # as (var_side, value) literals, see LcgSolver
        self.value_variables: list[int] = []  # the 0/1 variables that ValueClauses adds
        self.problem = Problem([])
        self.sparse_values: dict[int, list[int]] = {}  # the values of the NuCS variables whose domain has holes
        self.consts: dict[str, int | list[int]] = {}
        self.vars: dict[str, int] = {}
        self.arrays: dict[str, list[Term]] = {}
        self.tables: dict[tuple[str, int] | None, tuple[NDArray, list[list[int]]]] = {}  # see table_of
        self.const_var_cache: dict[int, int] = {}
        # The variables are allocated after the equality classes are known (see build): the order of pending_names is
        # the allocation order.
        self.pending_names: list[str] = []
        self.alias_parent: dict[str, str] = {}  # union-find over the declared names
        self.alias_domain: dict[str, tuple[int, int, list[int] | None]] = {}  # per class root
        # the equalities of `var ...: b = a;` with disjoint domains
        self.deferred_constraints: list[Constraint] = []
        # output_items: ("scalar", name, is_bool) or ("array", name, lo, hi, is_bool)
        self.output_items: list[tuple] = []
        self.solve: Solve = Solve("satisfy")

    def build(self, statements: list[Statement]) -> "FznModel":
        """
        Builds the model: a declaration pass, an aliasing pass, one NuCS variable per equality class, then a constraint
        pass.

        ``bool2int``, ``bool_eq`` and ``int_eq`` state that two variables are equal, and one variable is cheaper than
        two plus a propagator: so the aliasing pass runs before the allocation.

        :param statements: the parsed statements
        :type statements: List[Statement]

        :return: this model
        :rtype: FznModel
        """
        constraints: list[Constraint] = []
        for statement in statements:
            if isinstance(statement, ParDecl):
                self.consts[statement.name] = statement.value  # type: ignore[assignment]
            elif isinstance(statement, VarDecl):
                self._declare_var(statement)
            elif isinstance(statement, ArrayDecl):
                self._declare_array(statement)
            elif isinstance(statement, Solve):
                self.solve = statement
            elif isinstance(statement, Constraint):
                constraints.append(statement)
        self.stores_clauses = self.lcg and (self.free_search or not _has_degree_selector(self.solve.annotations))
        # after all the declarations, so that the forward references resolve
        constraints = self._absorb_aliases(constraints) + self.deferred_constraints
        self._allocate_variables()
        for constraint in constraints:
            handler = BUILTINS.get(constraint.name)
            if handler is None:
                raise FznUnsupportedError(f"constraint '{constraint.name}' is not supported")
            handler(self, constraint.args)
        value_clauses = ValueClauses(self)
        if self.stores_clauses:
            value_clauses.add(constraints)
        ValueFilters(self, value_clauses).add(constraints)
        return self

    def _find(self, name: str) -> str:
        """
        Returns the representative of a declared variable's equality class, compressing the path to it.

        :param name: the variable name
        :type name: str

        :return: the name representing the class
        :rtype: str
        """
        root = name
        while self.alias_parent[root] != root:
            root = self.alias_parent[root]
        while self.alias_parent[name] != root:
            self.alias_parent[name], name = root, self.alias_parent[name]
        return root

    def _union(self, name: str, other: str) -> bool:
        """
        Merges the equality classes of two declared variables, intersecting their domains.

        :param name: a variable name
        :type name: str
        :param other: the name of a variable always equal to it
        :type other: str

        :return: False when the two domains do not intersect, leaving the classes untouched
        :rtype: bool
        """
        root, other_root = self._find(name), self._find(other)
        if root == other_root:
            return True
        domain, other_domain = self.alias_domain.get(root), self.alias_domain.get(other_root)
        if domain is None or other_domain is None:
            merged = other_domain if domain is None else domain
        else:
            intersection = _intersect_domains(domain, other_domain)
            if intersection is None:
                return False
            merged = intersection
        self.alias_parent[other_root] = root
        self.alias_domain.pop(other_root, None)
        if merged is not None:
            self.alias_domain[root] = merged
        return True

    def _declare_pending(self, name: str, lo: int, hi: int, values: list[int] | None) -> None:
        """
        Records a variable to allocate once its equality class is known.

        :param name: the variable name
        :type name: str
        :param lo: the lower bound of its domain
        :type lo: int
        :param hi: the upper bound of its domain
        :type hi: int
        :param values: the explicit allowed values of a non-contiguous domain, or None
        :type values: Optional[List[int]]
        """
        self.alias_parent[name] = name
        self.alias_domain[name] = (lo, hi, values)
        self.pending_names.append(name)

    def _absorb_aliases(self, constraints: list[Constraint]) -> list[Constraint]:
        """
        Merges the equality classes of the constraints that state two declared variables equal, and returns the other
        constraints.

        Only two declared variables with intersecting domains are merged: a constant goes to its handler, and an
        unsatisfiable equality is left to the propagation.

        :param constraints: the parsed constraints
        :type constraints: List[Constraint]

        :return: the constraints that were not absorbed
        :rtype: List[Constraint]
        """
        kept = []
        for constraint in constraints:
            operands = self._alias_operands(constraint)
            if operands is not None and self._union(*operands):
                continue
            kept.append(constraint)
        return kept

    def _alias_operands(self, constraint: Constraint) -> tuple[str, str] | None:
        """
        Returns the two declared names that a constraint states equal, or None.

        This includes ``int_lin_eq([1, -1], [x, y], 0)`` (in both orders), which MiniZinc writes when it could not merge
        the variables. A non-zero right-hand side makes y an offset of x, which a class cannot express. A constant
        operand goes to the regular handler.

        :param constraint: the parsed constraint
        :type constraint: Constraint

        :return: the pair of variable names, or None
        :rtype: Optional[Tuple[str, str]]
        """
        if constraint.name in _ALIAS_BUILTINS and len(constraint.args) == 2:
            terms = [self._deref(constraint.args[0]), self._deref(constraint.args[1])]
        elif constraint.name == "int_lin_eq" and len(constraint.args) == 3:
            if self.const_of(constraint.args[2]) != 0 or self.int_list_of(constraint.args[0]) not in (
                [1, -1],
                [-1, 1],
            ):
                return None
            terms = [self._deref(term) for term in self._elements_of(constraint.args[1])]
        else:
            return None
        if len(terms) != 2:
            return None
        left, right = terms
        if (
            isinstance(left, Id)
            and isinstance(right, Id)
            and left.name in self.alias_parent
            and right.name in self.alias_parent
        ):
            return left.name, right.name
        return None

    def _allocate_variables(self) -> None:
        """
        Allocates one NuCS variable per equality class, in declaration order, and points every name of a
        class at it.
        """
        allocated: dict[str, int] = {}
        for name in self.pending_names:
            root = self._find(name)
            if root not in allocated:
                lo, hi, values = self.alias_domain[root]
                index = self.problem.add_variable((lo, hi))
                allocated[root] = index
                if values is not None:
                    # a domain with holes: its interval plus a member constraint
                    self.problem.add_propagator(ALG_MEMBER, [index], values)
                    self.sparse_values[index] = values
        for name in self.alias_parent:
            self.vars[name] = allocated[self._find(name)]

    def _declare_var(self, decl: VarDecl) -> None:
        """
        Declares a scalar variable, resolving literal assignments to constants and identifier
        assignments to aliases.

        :param decl: the variable declaration
        :type decl: VarDecl
        """
        if isinstance(decl.rhs, bool):
            self.consts[decl.name] = int(decl.rhs)
        elif isinstance(decl.rhs, int):
            self.consts[decl.name] = decl.rhs
        elif isinstance(decl.rhs, Id):
            if decl.rhs.name in self.alias_parent:
                # an alias joins the class of its right-hand side with its own domain: `var 0..2: b = a;` also
                # constrains a
                self._declare_pending(decl.name, decl.lo, decl.hi, decl.values)
                if not self._union(decl.name, decl.rhs.name):
                    # Disjoint domains: the class cannot hold both. A propagator refutes the equality, so the model is
                    # reported unsatisfiable.
                    self.deferred_constraints.append(Constraint("int_eq", [Id(decl.name), Id(decl.rhs.name)]))
            elif decl.rhs.name in self.consts:
                self.consts[decl.name] = self.consts[decl.rhs.name]
            else:
                raise FznParseError(f"unknown identifier '{decl.rhs.name}'")
        else:
            self._declare_pending(decl.name, decl.lo, decl.hi, decl.values)
        for ann in decl.annotations:
            if ann.name == "output_var":
                self.output_items.append(("scalar", decl.name, decl.is_bool))

    def _declare_array(self, decl: ArrayDecl) -> None:
        """
        Declares an array of parameters or variables.

        :param decl: the array declaration
        :type decl: ArrayDecl
        """
        if decl.is_var and not decl.elems:
            # one NuCS variable per element
            if decl.size is None or decl.lo is None or decl.hi is None:
                raise FznUnsupportedError(f"variable array '{decl.name}' without a known size is not supported")
            elems: list[Term] = []
            for i in range(decl.size):
                elem_name = f"{decl.name}[{i + 1}]"
                self._declare_pending(elem_name, decl.lo, decl.hi, decl.values)
                elems.append(Id(elem_name))
            self.arrays[decl.name] = elems
        elif decl.is_var:
            self.arrays[decl.name] = decl.elems
        else:
            self.consts[decl.name] = [int(e) for e in decl.elems]  # type: ignore[arg-type]
            self.arrays[decl.name] = decl.elems
        for ann in decl.annotations:
            if ann.name == "output_array":
                lo, hi = _index_set_bounds(decl, ann)
                self.output_items.append(("array", decl.name, lo, hi, decl.is_bool))

    def var_index_of(self, term: Term) -> int:
        """
        Returns a NuCS variable index for any term, creating a cached singleton-domain variable for an
        integer constant.

        :param term: the term to resolve
        :type term: Term

        :return: a NuCS variable index
        :rtype: int
        """
        term = self._deref(term)
        if isinstance(term, Id) and term.name in self.vars:
            return self.vars[term.name]
        value = self.constant_of(term)
        if value is not None:
            return self._const_var(value)
        if isinstance(term, Id):
            raise FznParseError(f"'{term.name}' is not a scalar variable")
        raise FznParseError(f"cannot use {term!r} as a variable")

    def _const_var(self, value: int) -> int:
        """
        Returns a cached NuCS variable bound to a single constant value.

        :param value: the constant value
        :type value: int

        :return: the NuCS variable index
        :rtype: int
        """
        if value not in self.const_var_cache:
            self.const_var_cache[value] = self.problem.add_variable((value, value))
        return self.const_var_cache[value]

    def constant_of(self, term: Term) -> int | None:
        """
        Returns the value of a term that is a scalar constant: an integer, a boolean (0 or 1), the name of a parameter,
        or an array access to one of these.

        :param term: the term to resolve
        :type term: Term

        :return: the value, or None when the term is not a scalar constant
        :rtype: Optional[int]
        """
        term = self._deref(term)
        value = self.consts.get(term.name) if isinstance(term, Id) else term
        return int(value) if isinstance(value, int) else None  # a bool is an int

    def const_of(self, term: Term) -> int:
        """
        Resolves a term that must be a scalar constant, see constant_of.

        :param term: the term to resolve
        :type term: Term

        :return: the constant value
        :rtype: int
        """
        value = self.constant_of(term)
        if value is None:
            raise FznUnsupportedError(f"expected an integer constant, got {self._deref(term)!r}")
        return value

    def var_list_of(self, term: Term) -> list[int]:
        """
        Resolves an array term (an identifier or an inline literal) to a list of NuCS variable indices.

        :param term: the term to resolve
        :type term: Term

        :return: the list of NuCS variable indices
        :rtype: List[int]
        """
        return [self.var_index_of(e) for e in self._elements_of(term)]

    def int_list_of(self, term: Term) -> list[int]:
        """
        Resolves an array term to a list of integer constants.

        :param term: the term to resolve
        :type term: Term

        :return: the list of constants
        :rtype: List[int]
        """
        # nearly all the elements are integers: a call for each one made the build of a large array 3 to 8 times slower
        return [e if type(e) is int else self.const_of(e) for e in self._elements_of(term)]

    def table_of(self, term: Term, column_nb: int) -> tuple[NDArray, list[list[int]]]:
        """
        Resolves an array term to the rows of a table. A named array is read once: many constraints can share it.

        :param term: the term to resolve, a table flattened row-major
        :type term: Term
        :param column_nb: the number of columns, at least 1
        :type column_nb: int

        :return: the rows, and the [min, max] of each column; no bounds when the table has no row
        :rtype: tuple[NDArray, list[list[int]]]
        """
        key = (term.name, column_nb) if isinstance(term, Id) else None
        if key in self.tables:
            return self.tables[key]
        cells = np.array(self.int_list_of(term), dtype=np.int64)
        if len(cells) % column_nb:
            raise FznParseError(f"a table with {column_nb} columns cannot have {len(cells)} cells")
        rows = cells.reshape(-1, column_nb)
        table = rows, np.stack((rows.min(axis=0), rows.max(axis=0)), axis=1).tolist() if len(rows) else []
        if key is not None:
            self.tables[key] = table
        return table

    def set_values_of(self, term: Term) -> list[int]:
        """
        Resolves a set term (a ``{..}`` literal or a ``lo..hi`` range) to its sorted list of values.

        :param term: the term to resolve
        :type term: Term

        :return: the allowed values, in strictly ascending order
        :rtype: List[int]
        """
        term = self._deref(term)
        if isinstance(term, SetLit):
            return term.values
        if isinstance(term, Range):
            return list(range(term.lo, term.hi + 1))
        raise FznUnsupportedError(f"expected a set, got {term!r}")

    @cached_property
    def output_plan(self) -> OutputPlan:
        """
        Returns the output items with their terms resolved. It is built at the first call, when the model is complete.

        :return: the output plan
        :rtype: OutputPlan
        """
        items: list[OutputItem] = []
        terms: list[tuple[int, int]] = []
        for item in self.output_items:
            start = len(terms)
            if item[0] == "scalar":
                _, name, is_bool = item
                terms.append(self._resolve_output_term(Id(name)))
                items.append(OutputItem(name, False, 0, 0, is_bool, start, start + 1))
            else:
                _, name, lo, hi, is_bool = item
                terms.extend(self._resolve_output_term(term) for term in self._elements_of(Id(name)))
                items.append(OutputItem(name, True, lo, hi, is_bool, start, len(terms)))
        return OutputPlan(items, terms)

    def _resolve_output_term(self, term: Term) -> tuple[int, int]:
        """
        Resolves a term of an output item to a NuCS variable or to a constant, without allocating any variable.

        :param term: the term to resolve
        :type term: Term

        :return: the NuCS variable and 0, or -1 and the value of the constant
        :rtype: tuple[int, int]
        """
        term = self._deref(term)
        if isinstance(term, Id) and term.name in self.vars:
            return self.vars[term.name], 0
        value = self.constant_of(term)
        if value is None:
            raise FznParseError(f"cannot resolve value of {term!r}")
        return -1, value

    def _deref(self, term: Term) -> Term:
        """
        Resolves an array element access ``name[index]`` to its underlying element term, leaving any other
        term unchanged.

        :param term: the term to dereference
        :type term: Term

        :return: the dereferenced term
        :rtype: Term
        """
        if isinstance(term, ArrayAccess):
            if term.name not in self.arrays:
                raise FznParseError(f"'{term.name}' is not an array")
            elems = self.arrays[term.name]
            if not 1 <= term.index <= len(elems):
                raise FznParseError(f"array index {term.index} out of bounds for '{term.name}'")
            return elems[term.index - 1]
        return term

    def _elements_of(self, term: Term) -> list[Term]:
        """
        Returns the element terms of an array term (an inline literal or a named array).

        :param term: the array term
        :type term: Term

        :return: the element terms
        :rtype: List[Term]
        """
        if isinstance(term, list):
            return term
        if isinstance(term, Id) and term.name in self.arrays:
            return self.arrays[term.name]
        raise FznUnsupportedError(f"expected an array, got {term!r}")


def _intersect_values(values: list[int] | None, other: list[int] | None, lo: int, hi: int) -> list[int] | None:
    """
    Intersects two lists of allowed values in the interval lo..hi.

    None means all the values of the interval; the interval is never built, so an unbounded domain stays cheap.

    :param values: the allowed values, or None
    :type values: Optional[List[int]]
    :param other: the other allowed values, or None
    :type other: Optional[List[int]]
    :param lo: the lower bound to restrict to
    :type lo: int
    :param hi: the upper bound to restrict to
    :type hi: int

    :return: the allowed values in ascending order, or None when the interval is not restricted
    :rtype: Optional[List[int]]
    """
    if values is None:
        if other is None:
            return None
        return [value for value in other if lo <= value <= hi]
    if other is None:
        return [value for value in values if lo <= value <= hi]
    allowed = set(other)
    return [value for value in values if lo <= value <= hi and value in allowed]


def _intersect_domains(
    domain: tuple[int, int, list[int] | None], other: tuple[int, int, list[int] | None]
) -> tuple[int, int, list[int] | None] | None:
    """
    Intersects two variable domains, each an interval plus an optional list of allowed values.

    :param domain: a (lo, hi, values) domain
    :type domain: Tuple[int, int, Optional[List[int]]]
    :param other: the other (lo, hi, values) domain
    :type other: Tuple[int, int, Optional[List[int]]]

    :return: the intersected domain, or None when the two do not intersect
    :rtype: Optional[Tuple[int, int, Optional[List[int]]]]
    """
    lo = max(domain[0], other[0])
    hi = min(domain[1], other[1])
    if lo > hi:
        return None
    values = _intersect_values(domain[2], other[2], lo, hi)
    if values is None:
        return lo, hi, None
    if not values:
        return None
    lo, hi = values[0], values[-1]
    # a contiguous set needs no member constraint
    return lo, hi, None if len(values) == hi - lo + 1 else values


def _index_set_bounds(decl: ArrayDecl, ann) -> tuple[int, int]:  # type: ignore[no-untyped-def]
    """
    Returns the (lo, hi) index-set bounds for an output_array annotation, falling back to ``1..len``.

    :param decl: the array declaration
    :type decl: ArrayDecl
    :param ann: the output_array annotation
    :type ann: Ann

    :return: the index-set bounds
    :rtype: Tuple[int, int]
    """
    if ann.args and isinstance(ann.args[0], list) and ann.args[0] and isinstance(ann.args[0][0], Range):
        rng = ann.args[0][0]
        return rng.lo, rng.hi
    return 1, len(decl.elems)


def _has_degree_selector(terms: list[Any]) -> bool:
    """
    Returns whether a search annotation, at any depth, uses one of DEGREE_SELECTORS.

    :param terms: the annotations of the solve item, or the arguments of one of them
    :type terms: list[Any]

    :return: true iff one of the terms is such a selector or contains one
    :rtype: bool
    """
    for term in terms:
        if isinstance(term, (Id, Ann)) and term.name in DEGREE_SELECTORS:
            return True
        if _has_degree_selector(term if isinstance(term, list) else term.args if isinstance(term, Ann) else []):
            return True
    return False


def build_model(statements: list[Statement], lcg: bool = False, free_search: bool = False) -> FznModel:
    """
    Builds a :class:`FznModel` from parsed statements.

    :param statements: the parsed statements
    :type statements: List[Statement]
    :param lcg: whether LcgSolver will solve the model (see FznModel), defaults to False
    :type lcg: bool
    :param free_search: whether the search will be free (see FznModel), defaults to False
    :type free_search: bool

    :return: the built model
    :rtype: FznModel
    """
    return FznModel(lcg, free_search).build(statements)
