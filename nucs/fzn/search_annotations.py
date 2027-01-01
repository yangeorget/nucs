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
Translates the search annotations of a FlatZinc model and the search options of the command line into the searches, the
restarts and the last-conflict setting of the solver.
"""

import logging
from collections.abc import Iterable, Iterator, Sequence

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

# The variable selectors of FlatZinc. An unknown selector gives the default and a warning: a silent change of the search
# looks like slowness.
_VAR_HEURISTICS = {
    "input_order": VAR_HEURISTIC_FIRST_NOT_INSTANTIATED,
    "first_fail": VAR_HEURISTIC_SMALLEST_DOMAIN,
    "dom_w_deg": VAR_HEURISTIC_DOM_WDEG,
    "anti_first_fail": VAR_HEURISTIC_GREATEST_DOMAIN,
    # the difference between the two smallest values of the domain: 1 for each unbound variable, because the domains are
    # intervals, so the first variable wins. VAR_HEURISTIC_MAX_REGRET is another rule, on costs that no annotation gives.
    "max_regret": VAR_HEURISTIC_FIRST_NOT_INSTANTIATED,
    "smallest": VAR_HEURISTIC_SMALLEST_MINIMAL_VALUE,
    "largest": VAR_HEURISTIC_LARGEST_MAXIMAL_VALUE,
    "occurrence": VAR_HEURISTIC_MAX_DEGREE,
    "most_constrained": VAR_HEURISTIC_SMALLEST_DOMAIN_MAX_DEGREE,
}
# The value selectors of FlatZinc, with the same rule for an unknown one. The domains are intervals, so the middle value
# is also the median, and a bisection replaces the choice of the first interval.
_DOM_HEURISTICS = {
    "indomain": DOM_HEURISTIC_MIN_VALUE,
    "indomain_min": DOM_HEURISTIC_MIN_VALUE,
    "indomain_max": DOM_HEURISTIC_MAX_VALUE,
    "indomain_median": DOM_HEURISTIC_MID_VALUE,
    "indomain_middle": DOM_HEURISTIC_MID_VALUE,
    "indomain_random": DOM_HEURISTIC_RANDOM_VALUE,
    "indomain_split": DOM_HEURISTIC_SPLIT_LOW,
    "indomain_interval": DOM_HEURISTIC_SPLIT_LOW,
    "indomain_reverse_split": DOM_HEURISTIC_SPLIT_HIGH,
}

# The annotations that give a search over an array of variables, with its selectors.
SEARCH_ANNOTATIONS = ("int_search", "bool_search")
# A search over some variables: the variables, the variable heuristic, the domain heuristic.
SearchPhase = tuple[list[int], int, int]

# the start of the name of each restart annotation
RESTART_PREFIX = "restart_"
# the restart annotations whose only argument is the scale
_SCALED_RESTARTS = {
    "restart_constant": RESTART_CONSTANT,
    "restart_linear": RESTART_LINEAR,
    "restart_luby": RESTART_LUBY,
}


def restart_policy_of(model: FznModel) -> RestartPolicy:
    """
    Translates the restart annotation of the solve item, at any depth, into a NuCS restart policy. A restart limit
    counts failures, as Gecode's do.

    :param model: the built model
    :type model: FznModel

    :return: the restart policy, for BacktrackSolver; no restart when the model asks for none, or asks for one with
             arguments NuCS cannot use, which is logged as a warning
    :rtype: RestartPolicy
    """
    annotation = _first_annotation(model, RESTART_PREFIX)
    if annotation is None or annotation.name == "restart_none":
        return RESTART_POLICY_NEVER
    args = annotation.args
    try:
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
    logger.warning(f"Unsupported restart annotation {annotation.name}{args}, searching without restarts")
    return RESTART_POLICY_NEVER


# The free search (-f) defaults, measured on 41 challenge instances in 60 s: last-conflict won 9 and lost 0; Luby
# restarts at scale 500 won 10 and lost 3. The annotations that give warm start values (stdlib_ann.mzn).
WARM_START_ANNOTATIONS = ("warm_start", "warm_start_array")
FREE_SEARCH_LAST_CONFLICT = True
RESTART_POLICY_FREE_SEARCH = RestartPolicy(RESTART_LUBY, 500)
# LcgSolver against BacktrackSolver with -f, 16 medium instances in 120 s: won 11, lost 3 (design/proposals/lcg.md, 7.0,
# step 26)
FREE_SEARCH_LCG = True
# relax_and_reconstruct(x, p) (stdlib_ann.mzn). A neighborhood acts at the restarts, so with no restart annotation the
# search restarts as the free search does.
RELAX_AND_RECONSTRUCT = "relax_and_reconstruct"
RESTART_POLICY_NEIGHBORHOOD = RESTART_POLICY_FREE_SEARCH
# the annotations that NuCS reads in the solve item, in addition to the restart annotations and to the arrays of
# annotations (see _leaf_annotations)
_LEAF_ANNOTATIONS = (*SEARCH_ANNOTATIONS, "warm_start", RELAX_AND_RECONSTRUCT)
# the annotations that only give a name to an item, and those of the MiniZinc compiler (mzn_expression_name, mzn_path):
# they ask for nothing
_NAMING_PREFIXES = ("constraint_name", "expression_name", "mzn_")


def uses_lcg(free_search: bool, lcg: bool | None) -> bool:
    """
    Returns whether LcgSolver solves the model.

    :param free_search: whether the search is free (-f)
    :type free_search: bool
    :param lcg: whether LcgSolver solves the model, as the command line gives it, or None for the mode's default
    :type lcg: Optional[bool]

    :return: true iff LcgSolver solves the model
    :rtype: bool
    """
    return (FREE_SEARCH_LCG and free_search) if lcg is None else lcg


def search_options(
    model: FznModel, free_search: bool, last_conflict: bool | None, restart: RestartPolicy | None, lcg: bool | None
) -> tuple[bool, RestartPolicy, bool]:
    """
    Resolves last-conflict, the restart policy and the solver. The command line wins. Else the free search takes its
    defaults (LcgSolver included) and ignores the annotations of the model; the fixed search takes BacktrackSolver, no
    last-conflict and the restart annotation. With relax_and_reconstruct and no restart annotation, it restarts as the
    free search: a neighborhood acts only at the restarts.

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
        elif _annotations_of(model, RELAX_AND_RECONSTRUCT) and not _annotations_of(model, RESTART_PREFIX):
            logger.info(f"{RELAX_AND_RECONSTRUCT} needs restarts: the search uses {RESTART_POLICY_NEIGHBORHOOD}")
            restart = RESTART_POLICY_NEIGHBORHOOD
        else:
            restart = restart_policy_of(model)
    return last_conflict, restart, uses_lcg(free_search, lcg)


def neighborhood_of(model: FznModel, seed: int = 0) -> RandomNeighborhood | None:
    """
    Translates relax_and_reconstruct(x, p), at any depth, into the neighborhood of a Large Neighborhood Search: at each
    restart after a solution, each variable of x is fixed to its best value with a probability of p percent.

    :param model: the built model
    :type model: FznModel
    :param seed: the seed of the draws of the neighborhoods
    :type seed: int

    :return: the neighborhood, or None when the model has no such annotation, or one with arguments NuCS cannot use,
             which is logged as a warning
    :rtype: Optional[RandomNeighborhood]
    """
    annotation = _first_annotation(model, RELAX_AND_RECONSTRUCT)
    if annotation is None:
        return None
    args = annotation.args
    if len(args) == 2 and isinstance(args[1], int):
        try:
            return RandomNeighborhood(model.var_list_of(args[0]), args[1], seed)
        except ValueError as e:
            logger.warning(f"{e}, searching without a neighborhood")
            return None
    logger.warning(f"Unsupported annotation {RELAX_AND_RECONSTRUCT}{args}, searching without a neighborhood")
    return None


def warn_about_unsupported_annotations(model: FznModel) -> None:
    """
    Logs a warning for each annotation of the solve item, at any depth, that NuCS does not know: it can carry a part of
    the model, such as the objectives of goal_hierarchy. The free search warns too, because it does not read the
    variables of such an annotation.

    :param model: the built model
    :type model: FznModel
    """
    names = dict.fromkeys(annotation.name for annotation in _leaf_annotations(model.solve.annotations))
    for name in names:
        if name not in _LEAF_ANNOTATIONS and not name.startswith((RESTART_PREFIX, *_NAMING_PREFIXES)):
            logger.warning(f"Unsupported annotation {name} on the solve item, solving without it")


def search_heuristics(model: FznModel) -> Sequence[Search]:
    """
    Translates the search annotations of the solve item into NuCS searches: one :class:`Search` per search, with its own
    selectors. The searches on the solve item come in the order of the FlatZinc, which MiniZinc can change. A
    ``seq_search`` gives its nested searches in the order of the model (also nested ``seq_search``, which MiniZinc makes
    for ``set_search``). Each variable belongs to the first search that lists it, and a catch-all search over the other
    variables grounds the problem.

    A ``warm_start`` is a search over its variables that tries their saved values first. In a ``seq_search`` it keeps
    its place; on the solve item it is a hint, and takes only the variables that no search lists, before the catch-all.
    An unknown selector gives the default and a warning.

    :param model: the built model
    :type model: FznModel

    :return: the ordered searches, or SEARCHES_DEFAULT when there is no supported search annotation
    :rtype: Sequence[Search]
    """
    warm_phases: list[SearchPhase] = []
    search: list[SearchPhase] = []
    for annotation in model.solve.annotations:
        phases = warm_phases if annotation.name in WARM_START_ANNOTATIONS else search
        phases.extend(_search_phases(model, annotation))
    # a warm start is a hint: the search annotation keeps its variables, and the warm phase takes only the other
    # variables, before the catch-all
    nested = search + warm_phases
    if nested:
        searches: list[Search] = []
        seen: set = set()
        for variables, var_heuristic, dom_heuristic in nested:
            group = [v for v in variables if v not in seen]  # a variable belongs to the first search that lists it
            seen.update(group)
            if group:
                searches.append(Search(group, var_heuristic, [[]], dom_heuristic, [[]]))
        remaining = [v for v in range(model.problem.domain_nb) if v not in seen]
        if remaining:  # the remaining variables, with the defaults
            searches.append(Search(remaining))
        return searches or SEARCHES_DEFAULT
    return SEARCHES_DEFAULT


def free_search_heuristics(model: FznModel, lcg: bool = False) -> list[Search]:
    """
    Builds the free search (``-f``): the annotations give only the decision variables, and NuCS chooses the order and
    the values. The annotated variables come first, in one search, then the others, in a second one.

    The 0/1 variables of ValueClauses come last, in a search of their own: with the others, they would be the first
    choice until the first conflicts, because a tie of the activities goes to the smallest domain.

    Each search uses dom/wdeg and the smallest value, or for LcgSolver the activities and the saved values
    (design/lcg.md, 6.3).

    The ``warm_start`` values are the first saved values. LcgSolver tries them by its value heuristic; BacktrackSolver
    gets a first search over the warm start variables, because dom/wdeg takes the smallest value.

    :param model: the built model
    :type model: FznModel
    :param lcg: whether an LcgSolver solves the model, defaults to False
    :type lcg: bool

    :return: the ordered list of searches
    :rtype: List[Search]
    """
    # each variable once, in the order of the annotations; the selectors are not read, so they give no warning
    seen: dict[int, None] = {}
    for annotation in _leaf_annotations(model.solve.annotations):
        if annotation.name in SEARCH_ANNOTATIONS and annotation.args:
            seen.update(dict.fromkeys(model.var_list_of(annotation.args[0])))
    annotated = list(seen)
    value_variables = set(model.value_variables)
    remaining = [v for v in range(model.problem.domain_nb) if v not in seen and v not in value_variables]
    if not lcg:
        # dom/wdeg takes the smallest value: the warm start needs its own search that tries the saved values
        warm = list(warm_start_values(model))
        if warm:
            warm_set = set(warm)
            annotated = [v for v in annotated if v not in warm_set]
            remaining = [v for v in remaining if v not in warm_set]
            return [Search(warm, VAR_HEURISTIC_FIRST_NOT_INSTANTIATED, dom_heuristic=DOM_HEURISTIC_SAVED_VALUE)] + [
                Search(variables, VAR_HEURISTIC_DOM_WDEG) for variables in (annotated, remaining) if variables
            ]
    if lcg:
        searches = [
            Search(variables, VAR_HEURISTIC_ACTIVITY, dom_heuristic=DOM_HEURISTIC_SAVED_VALUE)
            for variables in (annotated, remaining, model.value_variables)
            if variables
        ]
    else:
        searches = [Search(variables, VAR_HEURISTIC_DOM_WDEG) for variables in (annotated, remaining) if variables]
    # A model with no variables gives no search. Keep the default search, as ``search_heuristics`` does.
    return searches or list(SEARCHES_DEFAULT)


def warm_start_values(model: FznModel) -> dict[int, int]:
    """
    Returns the values of the ``warm_start`` annotations of the solve item, also in ``seq_search`` and
    ``warm_start_array``: they become the first saved values. A Boolean is 0 or 1. For a variable with two values, the
    first stays, as the standard library allows.

    :param model: the built model
    :type model: FznModel

    :return: the warm start value of each variable that has one, in the order of the annotations
    :rtype: Dict[int, int]
    """
    values: dict[int, int] = {}
    for annotation in _leaf_annotations(model.solve.annotations):
        if annotation.name == "warm_start" and len(annotation.args) == 2:
            for variable, value in zip(model.var_list_of(annotation.args[0]), model.int_list_of(annotation.args[1])):
                values.setdefault(variable, value)
    return values


def _annotations_of(model: FznModel, prefix: str) -> list[Ann]:
    """
    Returns the annotations of the solve item, at any depth, whose name starts with a prefix.

    :param model: the built model
    :type model: FznModel
    :param prefix: the start of the name, or the full name
    :type prefix: str

    :return: the annotations, in order
    :rtype: List[Ann]
    """
    return [
        annotation for annotation in _leaf_annotations(model.solve.annotations) if annotation.name.startswith(prefix)
    ]


def _first_annotation(model: FznModel, prefix: str) -> Ann | None:
    """
    Returns the first annotation of the solve item, at any depth, whose name starts with a prefix. The search can use
    only one, so the others give a warning.

    :param model: the built model
    :type model: FznModel
    :param prefix: the start of the name, or the full name
    :type prefix: str

    :return: the annotation, or None when there is none
    :rtype: Optional[Ann]
    """
    annotations = _annotations_of(model, prefix)
    for annotation in annotations[1:]:
        logger.warning(f"Unused annotation {annotation.name}: the search uses the first one, {annotations[0].name}")
    return annotations[0] if annotations else None


def _leaf_annotations(annotations: Iterable[Ann]) -> Iterator[Ann]:
    """
    Iterates over annotations, with the content of each ``seq_search`` and ``warm_start_array`` in its place, at any
    depth. In such an array, the parser gives an identifier for an annotation with no argument (``restart_none``).

    :param annotations: the annotations
    :type annotations: Iterable[Ann]

    :return: an iterator over the annotations that contain no other one
    :rtype: Iterator[Ann]
    """
    for annotation in annotations:
        args = annotation.args
        if annotation.name in ("seq_search", "warm_start_array") and args and isinstance(args[0], list):
            yield from _leaf_annotations(
                Ann(item.name) if isinstance(item, Id) else item for item in args[0] if isinstance(item, (Ann, Id))
            )
        else:
            yield annotation


def _search_phases(model: FznModel, annotation: Ann) -> list[SearchPhase]:
    """
    Translates a search annotation of the solve item, and drops what is not supported.

    :param model: the built model
    :type model: FznModel
    :param annotation: the search annotation
    :type annotation: Ann

    :return: one phase for each nested ``int_search``, ``bool_search`` and ``warm_start``, in order
    :rtype: List[SearchPhase]
    """
    phases: list[SearchPhase] = []
    for leaf in _leaf_annotations([annotation]):
        if leaf.name == "warm_start" and len(leaf.args) == 2:
            phases.append(
                (model.var_list_of(leaf.args[0]), VAR_HEURISTIC_FIRST_NOT_INSTANTIATED, DOM_HEURISTIC_SAVED_VALUE)
            )
        elif leaf.name in SEARCH_ANNOTATIONS and leaf.args:
            variables = model.var_list_of(leaf.args[0])
            var_heuristic = _heuristic_of(leaf, 1, _VAR_HEURISTICS, "input_order", "variable")
            dom_heuristic = _heuristic_of(leaf, 2, _DOM_HEURISTICS, "indomain_min", "value")
            phases.append((variables, var_heuristic, dom_heuristic))
    return phases


def _heuristic_of(annotation: Ann, position: int, heuristics: dict[str, int], default: str, kind: str) -> int:
    """
    Returns the NuCS heuristic for a selector of a search annotation. An unknown selector gives the default and a
    warning.

    :param annotation: the search annotation
    :type annotation: Ann
    :param position: the position of the selector in the arguments, which can lack it
    :type position: int
    :param heuristics: the heuristic id for each selector
    :type heuristics: Dict[str, int]
    :param default: the selector to use when there is none, or an unknown one
    :type default: str
    :param kind: what the selector selects, for the warning
    :type kind: str

    :return: the heuristic id
    :rtype: int
    """
    selector = annotation.args[position] if len(annotation.args) > position else None
    name = selector.name if isinstance(selector, Id) else default
    if name not in heuristics:
        logger.warning(f"Unsupported {kind} selector {name}, branching as {default} instead")
        name = default
    return heuristics[name]
