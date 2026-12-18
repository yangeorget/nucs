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
Translates the search annotations of a FlatZinc model, and the search options of the command line, into the
searches, the restarts and the last-conflict setting of a :class:`BacktrackSolver`.
"""

import logging
from collections.abc import Sequence

from nucs.fzn.model import FznModel
from nucs.fzn.parser import Ann, Id
from nucs.heuristics.heuristics import (
    DOM_HEURISTIC_MAX_VALUE,
    DOM_HEURISTIC_MID_VALUE,
    DOM_HEURISTIC_MIN_VALUE,
    DOM_HEURISTIC_RANDOM_VALUE,
    DOM_HEURISTIC_SAVED_VALUE,
    DOM_HEURISTIC_SPLIT_HIGH,
    DOM_HEURISTIC_SPLIT_LOW,
    VAR_HEURISTIC_ACTIVITY,
    VAR_HEURISTIC_DOM_WDEG,
    VAR_HEURISTIC_FIRST_NOT_INSTANTIATED,
    VAR_HEURISTIC_GREATEST_DOMAIN,
    VAR_HEURISTIC_LARGEST_MAXIMAL_VALUE,
    VAR_HEURISTIC_MAX_DEGREE,
    VAR_HEURISTIC_MAX_REGRET,
    VAR_HEURISTIC_SMALLEST_DOMAIN,
    VAR_HEURISTIC_SMALLEST_DOMAIN_MAX_DEGREE,
    VAR_HEURISTIC_SMALLEST_MINIMAL_VALUE,
)
from nucs.solvers.neighborhoods import RandomNeighborhood
from nucs.solvers.restart_policies import (
    RESTART_CONSTANT,
    RESTART_GEOMETRIC,
    RESTART_LINEAR,
    RESTART_LUBY,
    RESTART_POLICY_NEVER,
    RestartPolicy,
)
from nucs.solvers.searches import SEARCHES_DEFAULT, Search

logger = logging.getLogger(__name__)

# FlatZinc variable-selection annotations mapped to NuCS variable heuristics; unlisted ones
# (impact, Gecode's afc_size_max, ...) fall back to the default, with a warning -- silently
# solving a different search than the model asked for reads as slowness rather than as a missing feature.
_VAR_HEURISTICS = {
    "input_order": VAR_HEURISTIC_FIRST_NOT_INSTANTIATED,
    "first_fail": VAR_HEURISTIC_SMALLEST_DOMAIN,
    "dom_w_deg": VAR_HEURISTIC_DOM_WDEG,
    "anti_first_fail": VAR_HEURISTIC_GREATEST_DOMAIN,
    "max_regret": VAR_HEURISTIC_MAX_REGRET,
    "smallest": VAR_HEURISTIC_SMALLEST_MINIMAL_VALUE,
    "largest": VAR_HEURISTIC_LARGEST_MAXIMAL_VALUE,
    "occurrence": VAR_HEURISTIC_MAX_DEGREE,
    "most_constrained": VAR_HEURISTIC_SMALLEST_DOMAIN_MAX_DEGREE,
}
# FlatZinc value-selection annotations mapped to NuCS domain heuristics; likewise for the unlisted ones
# (indomain_interval, outdomain_min, ...).
_DOM_HEURISTICS = {
    "indomain_min": DOM_HEURISTIC_MIN_VALUE,
    "indomain_max": DOM_HEURISTIC_MAX_VALUE,
    "indomain_median": DOM_HEURISTIC_MID_VALUE,
    "indomain_random": DOM_HEURISTIC_RANDOM_VALUE,
    "indomain_split": DOM_HEURISTIC_SPLIT_LOW,
    "indomain_reverse_split": DOM_HEURISTIC_SPLIT_HIGH,
}


# the MiniZinc restart annotations whose only argument is the scale
_SCALED_RESTARTS = {
    "restart_constant": RESTART_CONSTANT,
    "restart_linear": RESTART_LINEAR,
    "restart_luby": RESTART_LUBY,
}


def restart_policy_of(model: FznModel) -> RestartPolicy:
    """
    Translates the restart annotation of the solve item into a NuCS restart policy. A restart limit counts failures,
    as Gecode's do.

    :param model: the built model
    :type model: FznModel

    :return: the restart policy, for BacktrackSolver; no restart when the model asks for none, or asks for one with
             arguments NuCS cannot use, which is logged as a warning
    :rtype: RestartPolicy
    """
    for annotation in model.solve.annotations:
        args = annotation.args
        try:
            if annotation.name == "restart_none":
                return RESTART_POLICY_NEVER
            if annotation.name in _SCALED_RESTARTS and len(args) == 1 and isinstance(args[0], int):
                return RestartPolicy(_SCALED_RESTARTS[annotation.name], args[0])
            if (
                annotation.name == "restart_geometric"
                and len(args) == 2
                and isinstance(args[0], (int, float))
                and isinstance(args[1], int)
            ):
                return RestartPolicy(RESTART_GEOMETRIC, args[1], float(args[0]))
        except ValueError as e:
            logger.warning(f"{e}, searching without restarts")
            return RESTART_POLICY_NEVER
        if annotation.name.startswith("restart_"):
            logger.warning(f"Unsupported restart annotation {annotation.name}{args}, searching without restarts")
            return RESTART_POLICY_NEVER
    return RESTART_POLICY_NEVER


# The free search (-f) defaults, measured on 41 challenge instances in 60 s against the models' own searches:
# last-conflict won 9 and lost 0 against the same free search without it; Luby restarts at scale 500 won 10 and
# lost 3 (proofs that got slower) against the free search without restarts.
# The annotations that give warm start values (stdlib_ann.mzn): warm_start(x, v), and warm_start_array of them.
WARM_START_ANNOTATIONS = ("warm_start", "warm_start_array")
FREE_SEARCH_LAST_CONFLICT = True
RESTART_POLICY_FREE_SEARCH = RestartPolicy(RESTART_LUBY, 500)
# LcgSolver against BacktrackSolver, both with -f, on the 16 medium instances of the challenge in 120 s: won 11, lost 3
# (design/proposals/lcg.md, 7.0, step 26)
FREE_SEARCH_LCG = True
# The annotation of a Large Neighborhood Search (stdlib_ann.mzn): relax_and_reconstruct(x, p). A neighborhood acts at the
# restarts, so a model that asks for one and gives no restart annotation restarts as the free search does.
RELAX_AND_RECONSTRUCT = "relax_and_reconstruct"
RESTART_POLICY_NEIGHBORHOOD = RESTART_POLICY_FREE_SEARCH


def search_options(
    model: FznModel, free_search: bool, last_conflict: bool | None, restart: RestartPolicy | None, lcg: bool | None
) -> tuple[bool, RestartPolicy, bool]:
    """
    Resolves last-conflict, the restart policy and the solver from the mode and the command line. What the command
    line gives wins. Otherwise the free search takes its defaults, LcgSolver included, and ignores the model's restart
    annotation, as it ignores the rest of its search annotation; the fixed search takes BacktrackSolver, no
    last-conflict, and follows the restart annotation; when it has relax_and_reconstruct and no restart annotation, it
    restarts as the free search does, since a neighborhood acts only at the restarts.

    :param model: the built model
    :type model: FznModel
    :param free_search: whether the search is free (-f)
    :type free_search: bool
    :param last_conflict: last-conflict as the command line gives it, or None for the mode's default
    :type last_conflict: Optional[bool]
    :param restart: the restart policy as the command line gives it, or None for the mode's default
    :type restart: Optional[RestartPolicy]
    :param lcg: whether LcgSolver solves the model, as the command line gives it, or None for the mode's default
    :type lcg: Optional[bool]

    :return: whether to use last-conflict, the restart policy, and whether LcgSolver solves the model
    :rtype: Tuple[bool, RestartPolicy, bool]
    """
    if last_conflict is None:
        last_conflict = FREE_SEARCH_LAST_CONFLICT if free_search else False
    if restart is None:
        if free_search:
            restart = RESTART_POLICY_FREE_SEARCH
        elif has_annotation(model, RELAX_AND_RECONSTRUCT) and not any(
            annotation.name.startswith("restart_") for annotation in model.solve.annotations
        ):
            logger.info(f"{RELAX_AND_RECONSTRUCT} needs restarts: the search uses {RESTART_POLICY_NEIGHBORHOOD}")
            restart = RESTART_POLICY_NEIGHBORHOOD
        else:
            restart = restart_policy_of(model)
    if lcg is None:
        lcg = FREE_SEARCH_LCG if free_search else False
    return last_conflict, restart, lcg


def neighborhood_of(model: FznModel, seed: int = 0) -> RandomNeighborhood | None:
    """
    Translates the relax_and_reconstruct(x, p) annotation of the solve item into the neighborhood of a Large
    Neighborhood Search: at each restart after a solution, each variable of x is fixed to its value in the best solution
    with a probability of p percent.

    :param model: the built model
    :type model: FznModel
    :param seed: the seed of the draws of the neighborhoods
    :type seed: int

    :return: the neighborhood, or None when the model has no such annotation, or one with arguments NuCS cannot use,
             which is logged as a warning
    :rtype: Optional[RandomNeighborhood]
    """
    for annotation in model.solve.annotations:
        if annotation.name != RELAX_AND_RECONSTRUCT:
            continue
        args = annotation.args
        if len(args) == 2 and isinstance(args[1], int):
            try:
                return RandomNeighborhood(model.var_list_of(args[0]), args[1], seed)
            except ValueError as e:
                logger.warning(f"{e}, searching without a neighborhood")
                return None
        logger.warning(f"Unsupported annotation {RELAX_AND_RECONSTRUCT}{args}, searching without a neighborhood")
    return None


def has_annotation(model: FznModel, name: str) -> bool:
    """
    Tells whether the solve item has an annotation.

    :param model: the built model
    :type model: FznModel
    :param name: the name of the annotation
    :type name: str

    :return: true when the solve item has an annotation with this name
    :rtype: bool
    """
    return any(annotation.name == name for annotation in model.solve.annotations)


def search_heuristics(model: FznModel) -> Sequence[Search]:
    """
    Translates the first ``int_search``/``bool_search``/``seq_search`` annotation on the solve item into a
    NuCS sequential search: one :class:`Search` per nested search, each keeping its own variable and value
    selectors. A ``seq_search`` becomes the ordered list of its nested searches (flattened recursively, since
    MiniZinc nests a ``seq_search`` when decomposing e.g. ``set_search``); a single ``int_search`` /
    ``bool_search`` becomes a one-element list. Each variable is assigned to the first search that lists it,
    and a trailing catch-all search over the remaining variables (NuCS defaults) makes the search ground the
    whole problem. A ``warm_start`` is a search over its variables, in their order, that tries their saved values
    first (see warm_start_values). Inside a ``seq_search`` it keeps its place, so it has precedence over the searches
    that follow it. On the solve item it is a hint: the search annotation keeps its variables and its selectors, and
    the warm start takes the variables that no search annotation lists, before the catch-all. Unknown variable/value selectors fall back to the NuCS defaults, and each one is
    logged as a warning.

    :param model: the built model
    :type model: FznModel

    :return: the ordered searches, or SEARCHES_DEFAULT when there is no supported search annotation
    :rtype: Sequence[Search]
    """
    warm_phases: list[tuple[list[int], int, int]] = []
    search: list[tuple[list[int], int, int]] = []
    for annotation in model.solve.annotations:
        if annotation.name in WARM_START_ANNOTATIONS:
            warm_phases.extend(_flatten_searches(model, annotation))
        elif not search:
            search = _flatten_searches(model, annotation)
    # on the solve item, a warm start is a hint: the search annotation keeps its variables and its selectors, and the
    # warm phase takes only the variables that no search annotation lists, before the catch-all
    nested = search + warm_phases
    if nested:
        searches: list[Search] = []
        seen: set = set()
        for variables, var_heuristic, dom_heuristic in nested:
            group = [v for v in variables if v not in seen]  # a variable belongs to the first search listing it
            seen.update(group)
            if group:
                searches.append(Search(group, var_heuristic, [[]], dom_heuristic, [[]]))
        remaining = [v for v in range(model.problem.domain_nb) if v not in seen]
        if remaining:  # ground every remaining variable with the defaults
            searches.append(Search(remaining))
        return searches or SEARCHES_DEFAULT
    return SEARCHES_DEFAULT


def free_search_heuristics(model: FznModel, lcg: bool = False) -> list[Search]:
    """
    Builds the free search (``-f``): the model's search annotations only say which variables it decides, and both
    the order and the values are left to NuCS. The variables the annotations name come first, in one search, since
    they are the modeller's decisions; the remaining variables follow, in a second one, so that the search grounds the
    whole problem. A model with no search annotation gets one search over all its variables.

    Each search uses dom/wdeg and the smallest value, or, for an LcgSolver, the activities and the saved values
    (design/proposals/lcg.md, 6.3).

    The values of the ``warm_start`` annotations are the first saved values (see warm_start_values). An LcgSolver
    tries them through its value heuristic. For a BacktrackSolver, a first search over the warm start variables, in
    their order, tries them, since dom/wdeg takes the smallest value.

    :param model: the built model
    :type model: FznModel
    :param lcg: whether an LcgSolver solves the model, defaults to False
    :type lcg: bool

    :return: the ordered list of searches
    :rtype: List[Search]
    """
    annotated: list[int] = []
    seen: set = set()
    for annotation in model.solve.annotations:
        for variable in _annotated_variables(model, annotation):
            if variable not in seen:
                seen.add(variable)
                annotated.append(variable)
    remaining = [v for v in range(model.problem.domain_nb) if v not in seen]
    if not lcg:
        # dom/wdeg takes the smallest value: the warm start needs a search of its own that tries the saved values
        warm = list(warm_start_values(model))
        if warm:
            warm_set = set(warm)
            annotated = [v for v in annotated if v not in warm_set]
            remaining = [v for v in remaining if v not in warm_set]
            return [Search(warm, VAR_HEURISTIC_FIRST_NOT_INSTANTIATED, dom_heuristic=DOM_HEURISTIC_SAVED_VALUE)] + [
                Search(variables, VAR_HEURISTIC_DOM_WDEG) for variables in (annotated, remaining) if variables
            ]
    if lcg:
        return [
            Search(variables, VAR_HEURISTIC_ACTIVITY, dom_heuristic=DOM_HEURISTIC_SAVED_VALUE)
            for variables in (annotated, remaining)
            if variables
        ]
    return [Search(variables, VAR_HEURISTIC_DOM_WDEG) for variables in (annotated, remaining) if variables]


def warm_start_values(model: FznModel) -> dict[int, int]:
    """
    Returns the values of the ``warm_start`` annotations of the solve item, also inside ``seq_search`` and
    ``warm_start_array``: they become the first saved values of the solver, which DOM_HEURISTIC_SAVED_VALUE tries
    first. A Boolean value is 0 or 1. When an annotation gives a variable a value a second time, the first value
    stays, as the standard library allows ("only one of the values is taken").

    :param model: the built model
    :type model: FznModel

    :return: the warm start value of each variable that has one, in the order of the annotations
    :rtype: Dict[int, int]
    """
    values: dict[int, int] = {}
    for annotation in model.solve.annotations:
        for variables, warm in _warm_starts(model, annotation):
            for variable, value in zip(variables, warm):
                values.setdefault(variable, value)
    return values


def _warm_starts(model: FznModel, annotation: Ann) -> list[tuple[list[int], list[int]]]:
    """
    Returns the (variables, values) pairs of the ``warm_start`` annotations in an annotation, recursing into
    ``seq_search`` and ``warm_start_array``.

    :param model: the built model
    :type model: FznModel
    :param annotation: the annotation
    :type annotation: Ann

    :return: the pairs, in order
    :rtype: List[Tuple[List[int], List[int]]]
    """
    if (
        annotation.name in ("seq_search", "warm_start_array")
        and annotation.args
        and isinstance(annotation.args[0], list)
    ):
        return [pair for item in annotation.args[0] if isinstance(item, Ann) for pair in _warm_starts(model, item)]
    if annotation.name == "warm_start" and len(annotation.args) == 2:
        return [(model.var_list_of(annotation.args[0]), model.int_list_of(annotation.args[1]))]
    return []


def _annotated_variables(model: FznModel, annotation: Ann) -> list[int]:
    """
    Returns the variables a search annotation branches on, in order, recursing into ``seq_search``. Unlike
    _single_search it reads no selector, so the selectors a free search ignores raise no warning.

    :param model: the built model
    :type model: FznModel
    :param annotation: the search annotation
    :type annotation: Ann

    :return: the variables, possibly with repetitions
    :rtype: List[int]
    """
    if annotation.name == "seq_search" and annotation.args and isinstance(annotation.args[0], list):
        return [v for item in annotation.args[0] if isinstance(item, Ann) for v in _annotated_variables(model, item)]
    if annotation.name in ("int_search", "bool_search") and annotation.args:
        return model.var_list_of(annotation.args[0])
    return []


def _flatten_searches(model: FznModel, annotation: Ann) -> list[tuple[list[int], int, int]]:
    """
    Flattens a search annotation into an ordered list of (search variables, variable heuristic, domain
    heuristic) triples, recursing into nested ``seq_search`` annotations and dropping unsupported ones.

    :param model: the built model
    :type model: FznModel
    :param annotation: the search annotation
    :type annotation: Ann

    :return: the flattened list of search triples (empty when nothing is supported)
    :rtype: List[Tuple[List[int], int, int]]
    """
    if (
        annotation.name in ("seq_search", "warm_start_array")
        and annotation.args
        and isinstance(annotation.args[0], list)
    ):
        flattened: list[tuple[list[int], int, int]] = []
        for item in annotation.args[0]:
            if isinstance(item, Ann):
                flattened.extend(_flatten_searches(model, item))
        return flattened
    if annotation.name == "warm_start" and len(annotation.args) == 2:
        return [
            (model.var_list_of(annotation.args[0]), VAR_HEURISTIC_FIRST_NOT_INSTANTIATED, DOM_HEURISTIC_SAVED_VALUE)
        ]
    single = _single_search(model, annotation)
    return [single] if single is not None else []


def _single_search(model: FznModel, annotation: Ann) -> tuple[list[int], int, int] | None:
    """
    Translates a single ``int_search``/``bool_search`` annotation into a NuCS search configuration.

    :param model: the built model
    :type model: FznModel
    :param annotation: the search annotation
    :type annotation: Ann

    :return: a triple (search variables, variable heuristic, domain heuristic), or None when the annotation
             is not a supported search
    :rtype: Optional[Tuple[List[int], int, int]]
    """
    if annotation.name in ("int_search", "bool_search") and annotation.args:
        search_variables = model.var_list_of(annotation.args[0])
        var_heuristic = _var_heuristic_of(annotation.args[1] if len(annotation.args) > 1 else None)
        dom_heuristic = _dom_heuristic_of(annotation.args[2] if len(annotation.args) > 2 else None)
        return search_variables, var_heuristic, dom_heuristic
    return None


def _var_heuristic_of(term: object) -> int:
    """
    Returns the NuCS variable heuristic for a FlatZinc selector term, defaulting to first-not-instantiated.

    :param term: the selector term (an Id) or None
    :type term: object

    :return: the variable heuristic id
    :rtype: int
    """
    if isinstance(term, Id):
        if term.name not in _VAR_HEURISTICS:
            logger.warning(f"Unsupported variable selector {term.name}, branching as input_order instead")
        return _VAR_HEURISTICS.get(term.name, VAR_HEURISTIC_FIRST_NOT_INSTANTIATED)
    return VAR_HEURISTIC_FIRST_NOT_INSTANTIATED


def _dom_heuristic_of(term: object) -> int:
    """
    Returns the NuCS domain heuristic for a FlatZinc selector term, defaulting to min-value.

    :param term: the selector term (an Id) or None
    :type term: object

    :return: the domain heuristic id
    :rtype: int
    """
    if isinstance(term, Id):
        if term.name not in _DOM_HEURISTICS:
            logger.warning(f"Unsupported value selector {term.name}, branching as indomain_min instead")
        return _DOM_HEURISTICS.get(term.name, DOM_HEURISTIC_MIN_VALUE)
    return DOM_HEURISTIC_MIN_VALUE
