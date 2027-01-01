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
Differential tests: NuCS, with and without lazy clause generation, against Gecode and Chuffed on small random MiniZinc
models.

A wrong learned clause silently removes solutions. Each random model mixes linear, reified, arithmetic and global
constraints over a few small variables; the solutions (or the optima) must be equal. The debug mode of LcgSolver also
checks the explanations and the trail at each node.

Skipped unless ``minizinc`` is on PATH and lists Gecode or Chuffed; ``MZN_SOLVER_PATH`` adds other solvers
(``shell.nix`` adds Chuffed).
"""

import itertools
import json
import os
import random
import re
import subprocess
import tempfile
from collections.abc import Callable

import pytest

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN
from nucs.fzn.model import build_model
from nucs.fzn.parser import parse
from nucs.fzn.search_annotations import search_heuristics, search_options
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver
from nucs.solvers.lcg.lcg_solver import LcgSolver
from nucs.solvers.solver import OPTIM_PRUNE
from nucs.solvers.tree_search_solver import TreeSearchSolver
from nucs.statistics import STATS_IDX_SOLUTION_NB
from tests.fzn.fzn_test import MINIZINC, compile_to_fzn, solve_fzn
from tests.marks import SLOW_WITHOUT_JIT

pytestmark = pytest.mark.skipif(MINIZINC is None, reason="minizinc is not installed")

CHUFFED = "org.chuffed.chuffed"
REFERENCE_SOLVERS = ("org.gecode.gecode", CHUFFED)
# a search that does not end fails the seed, and does not stop the suite
NUCS_TIME_LIMIT_MS = 60_000
# a seed whose model has more solutions is skipped: NuCS enumerates them 4 times, and under the load of a sweep a run
# can reach NUCS_TIME_LIMIT_MS (seed 1380 with offset index sets: 171,072 solutions, 54 s alone)
MAX_SOLUTION_NB = 10_000

# A solution: the value of each output variable, by name. An answer: the solutions of a satisfaction model, or the
# optimum of an optimization model (None when there is no solution).
Solution = tuple[tuple[str, int], ...]
Answer = frozenset[Solution] | int | None

# Gecode does not end an enumeration that restarts, so the reference solvers get the model without the annotation.
RESTART_ANNOTATION = " :: restart_luby(2)"
# the first index of an offset index set (1 is the FlatZinc default). Gecode rejects arg_max, arg_min and inverse on a
# negative one, and Chuffed alone is not a reference.
OFFSET_BASES = (-1, 0, 2)
NONNEGATIVE_OFFSET_BASES = (0, 2)
SEARCH_ANNOTATIONS = (
    "",
    " :: int_search(XS, input_order, indomain_min, complete)",
    " :: int_search(XS, first_fail, indomain_max, complete)",
    " :: int_search(XS, dom_w_deg, indomain_split, complete)",
    " :: int_search(XS, input_order, indomain_reverse_split, complete)",
    " :: int_search(XS, smallest, indomain_median, complete)",
    " :: int_search(XS, first_fail, indomain_min, complete)" + RESTART_ANNOTATION,
)


class ReferenceSolverError(Exception):
    """
    A reference solver stopped with an error, or did not complete its search: the seed shows nothing about NuCS.
    """


class IncompleteSearchError(Exception):
    """
    A search stopped at its time limit: the answer is not complete, but it is not wrong. Not an AssertionError, so that a
    sweep reports it as an error and not as a failure; the test still fails.
    """


class TestDifferential:
    # without the JIT, the first seeds run the same code at a fraction of the cost
    @pytest.mark.parametrize(
        "seed", [seed if seed < 8 else pytest.param(seed, marks=SLOW_WITHOUT_JIT) for seed in range(40)]
    )
    def test_solve_random_model(self, seed: int, reference_solvers: list[str]) -> None:
        assert_agrees_with_the_references(seed, reference_solvers, False)

    # MiniZinc gives each FlatZinc array the index set 1..n: a library file that reads index_set must pass the offset
    # (bin_packing_load and diffn returned UNSAT on 0-based arrays)
    @pytest.mark.parametrize(
        "seed", [seed if seed < 4 else pytest.param(seed, marks=SLOW_WITHOUT_JIT) for seed in range(20)]
    )
    def test_solve_random_model_on_offset_index_sets(self, seed: int, reference_solvers: list[str]) -> None:
        assert_agrees_with_the_references(seed, reference_solvers, True)

    @pytest.mark.parametrize(
        "stream, objective, expected",
        [
            ("x = 1;\n----------\nx = 2;\n----------\n==========\n", None, {(("x", 1),), (("x", 2),)}),
            ("=====UNSATISFIABLE=====\n", None, set()),
            # the last solution of a complete optimization: 3 * 2
            ("x = 4;\n----------\nx = 2;\n----------\n==========\n", {"x": 3}, 6),
            ("=====UNSATISFIABLE=====\n", {"x": 3}, None),
            # stopped at the time limit: the solutions found before it, with no "=========="
            ("x = 1;\n----------\n", None, IncompleteSearchError),
            ("x = 4;\n----------\n", {"x": 3}, IncompleteSearchError),
            # stopped at the time limit before the first solution
            ("=====UNKNOWN=====\n", None, IncompleteSearchError),
        ],
    )
    def test_answer(self, stream: str, objective: dict[str, int] | None, expected: object) -> None:
        # an incomplete search is not an AssertionError: a sweep reports it as an error, and a failure stays a wrong
        # answer
        if expected is IncompleteSearchError:
            with pytest.raises(IncompleteSearchError):
                _answer(stream, objective)
        else:
            assert _answer(stream, objective) == expected


@pytest.fixture(scope="module")
def reference_solvers() -> list[str]:
    """
    Returns the reference solvers that ``minizinc`` lists, and skips the tests when there is none.

    :return: the ids of the reference solvers
    :rtype: list[str]
    """
    solvers = listed_reference_solvers()
    if not solvers:
        pytest.skip("minizinc lists neither Gecode nor Chuffed")
    return solvers


def listed_reference_solvers() -> list[str]:
    """
    Returns the reference solvers that ``minizinc`` lists.

    :return: the ids of the reference solvers, maybe none
    :rtype: list[str]
    """
    assert MINIZINC is not None
    result = subprocess.run(
        [MINIZINC, "--solvers-json"], capture_output=True, text=True, timeout=60, check=True, env=os.environ
    )
    listed = {solver["id"] for solver in json.loads(result.stdout)}
    return [solver for solver in REFERENCE_SOLVERS if solver in listed]


def assert_agrees_with_the_references(seed: int, reference_solvers: list[str], offset_index_sets: bool) -> None:
    """
    Solves the random model of a seed with NuCS (with and without LCG) and with each reference solver, and checks that
    the answers are equal. Skips when the reference answer cannot be trusted; raises ReferenceSolverError when a
    reference solver fails or does not complete.

    :param seed: the seed of the model
    :type seed: int
    :param reference_solvers: the ids of the reference solvers
    :type reference_solvers: list[str]
    :param offset_index_sets: whether the model puts its globals on arrays whose index sets do not start at 1
    :type offset_index_sets: bool
    """
    model, objective = _random_model(seed, offset_index_sets)
    # the references first: with no answer to trust, the seed shows nothing, and NuCS must not fail it
    try:
        runs = {solver: _reference_run(model, solver, objective is None) for solver in reference_solvers}
        rejected = {
            solver: run.stderr.strip() for solver, run in runs.items() if run.stdout.strip() == "=====ERROR====="
        }
        reference_answers = {
            solver: _answer(run.stdout, objective) for solver, run in runs.items() if solver not in rejected
        }
    except (AssertionError, IncompleteSearchError) as error:
        # not an AssertionError: a sweep reports it as an error of the references, not as a failure of NuCS
        raise ReferenceSolverError(f"a reference solver failed on seed {seed}: {error}") from error
    if set(reference_answers) <= {CHUFFED}:
        # Chuffed (0.13.2 and 0.14.0) rejects a div or a mod on a variable whose sign is not fixed, and is wrong on some
        # models; the Gecode of the CI bundle rejected two seeds
        pytest.skip(f"no reference answer to trust on seed {seed}: {rejected}")
    if len(set(reference_answers.values())) > 1:
        pytest.skip(f"the reference solvers disagree on seed {seed}")
    reference, expected = next(iter(reference_answers.items()))
    if isinstance(expected, frozenset) and len(expected) > MAX_SOLUTION_NB:
        pytest.skip(f"{len(expected)} solutions on seed {seed}, more than {MAX_SOLUTION_NB}")
    with tempfile.TemporaryDirectory() as tmp:
        ozn_path = os.path.join(tmp, "model.ozn")
        fzn = compile_to_fzn(model, ozn_path)
        try:
            nucs_answers = {
                name: _nucs_answer(fzn, ozn_path, objective, lcg)
                for name, lcg in (("nucs", False), ("nucs --lcg", True))
            }
        except IncompleteSearchError as error:
            raise IncompleteSearchError(f"NuCS on seed {seed}: {error}") from error
    for name, answer in nucs_answers.items():
        assert answer == expected, f"{name} differs from {reference} on seed {seed}:\n{model}"
    _assert_debug_lcg_agrees_with_backtrack(fzn, seed, model)


def _assert_debug_lcg_agrees_with_backtrack(fzn: str, seed: int, model: str) -> None:
    """
    Solves the FlatZinc with BacktrackSolver and with LcgSolver in debug mode, and checks the same number of solutions,
    or the same optimum. The count covers all the variables, so a solution found twice is an error.

    :param fzn: the FlatZinc text
    :type fzn: str
    :param seed: the seed of the model, for the message
    :type seed: int
    :param model: the MiniZinc text, for the message
    :type model: str
    """
    try:
        results = [_solve_directly(fzn, lcg) for lcg in (False, True)]
    except IncompleteSearchError as error:
        raise IncompleteSearchError(f"NuCS on seed {seed}: {error}") from error
    assert results[0] == results[1], f"LcgSolver(debug=True) differs from BacktrackSolver on seed {seed}:\n{model}"


def _solve_directly(fzn: str, lcg: bool) -> int | None:
    """
    Solves a FlatZinc model with the search of the runner, but not the runner, with BacktrackSolver or with LcgSolver in
    debug mode.

    :param fzn: the FlatZinc text
    :type fzn: str
    :param lcg: whether LcgSolver in debug mode solves the model
    :type lcg: bool

    :return: the optimum (None when there is no solution), or the number of solutions of a satisfaction model
    :rtype: Optional[int]
    """
    model = build_model(parse(fzn), lcg)
    last_conflict, restart_policy, _ = search_options(model, False, None, None, lcg)
    searches = search_heuristics(model)
    solver: TreeSearchSolver = (
        LcgSolver(
            model.problem,
            searches=searches,
            log_level="ERROR",
            restart_policy=restart_policy,
            last_conflict=last_conflict,
            debug=True,
            clauses=model.clauses,
        )
        if lcg
        else BacktrackSolver(
            model.problem,
            searches=searches,
            log_level="ERROR",
            restart_policy=restart_policy,
            last_conflict=last_conflict,
        )
    )
    # the kind of the FlatZinc: when the compilation proves that there is no solution, it writes "solve satisfy"
    if model.solve.kind != "satisfy":
        assert model.solve.objective is not None
        variable = model.var_index_of(model.solve.objective)
        bound = DOMAIN_MIN if model.solve.kind == "minimize" else DOMAIN_MAX
        best = solver.find_best(variable, bound, OPTIM_PRUNE, timeout=NUCS_TIME_LIMIT_MS / 1000)
        _check_complete(solver)
        return None if best is None else int(best[variable])
    solver.solve_all(timeout=NUCS_TIME_LIMIT_MS / 1000)
    _check_complete(solver)
    return int(solver.statistics[STATS_IDX_SOLUTION_NB])


def _check_complete(solver: TreeSearchSolver) -> None:
    """
    Raises IncompleteSearchError when the search of a solver stopped at its time limit.

    :param solver: the solver, after its search
    :type solver: TreeSearchSolver
    """
    if solver.interrupted:
        raise IncompleteSearchError(f"{type(solver).__name__} did not end its search in {NUCS_TIME_LIMIT_MS} ms")


def _nucs_answer(fzn: str, ozn_path: str, objective: dict[str, int] | None, lcg: bool) -> Answer:
    """
    Solves a FlatZinc model with the runner, and prints its solutions with the output model, as MiniZinc does: the
    runner prints only the FlatZinc variables.

    :param fzn: the FlatZinc text
    :type fzn: str
    :param ozn_path: the output model
    :type ozn_path: str
    :param objective: the coefficient of each variable in the objective to minimize, or None for a satisfaction model
    :type objective: Optional[dict[str, int]]
    :param lcg: whether an LcgSolver solves the model
    :type lcg: bool

    :return: the answer
    :rtype: Answer
    """
    assert MINIZINC is not None
    stream = solve_fzn(fzn, all_solutions=objective is None, time_limit_ms=NUCS_TIME_LIMIT_MS, lcg=lcg)
    result = subprocess.run(
        [MINIZINC, "--ozn-file", ozn_path], input=stream, capture_output=True, text=True, timeout=60, check=True
    )
    return _answer(result.stdout, objective)


def _reference_run(model: str, solver: str, all_solutions: bool) -> subprocess.CompletedProcess[str]:
    """
    Solves a MiniZinc model, without its restart annotation, with a reference solver.

    :param model: the MiniZinc text
    :type model: str
    :param solver: the id of the solver
    :type solver: str
    :param all_solutions: whether to print all the solutions
    :type all_solutions: bool

    :return: the run, whose stdout is the solution stream, or "=====ERROR=====" when the solver does not accept the
        model
    :rtype: subprocess.CompletedProcess[str]
    """
    assert MINIZINC is not None
    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "model.mzn")
        with open(model_path, "w") as f:
            f.write(model.replace(RESTART_ANNOTATION, ""))
        result = subprocess.run(
            [MINIZINC, "--solver", solver] + (["-a"] if all_solutions else []) + [model_path],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
            env=os.environ,
        )
    assert result.returncode == 0 or result.stdout.strip() == "=====ERROR=====", result.stderr
    return result


def _answer(stream: str, objective: dict[str, int] | None) -> Answer:
    """
    Reads the answer of a complete search from a solution stream. Raises IncompleteSearchError when the search stopped
    at its time limit.

    :param stream: the solution stream of MiniZinc, with one "name = value;" line for each variable of the model
    :type stream: str
    :param objective: the coefficient of each variable in the objective to minimize, or None for a satisfaction model
    :type objective: Optional[dict[str, int]]

    :return: the answer
    :rtype: Answer
    """
    blocks = stream.split("----------")[:-1]
    if "=====UNKNOWN=====" in stream or (blocks and "==========" not in stream):
        # no line of the stream: it can have all the solutions found before the time limit
        raise IncompleteSearchError(f"the search did not end, after {len(blocks)} solutions")
    assert blocks or "=====UNSATISFIABLE=====" in stream, stream
    solutions = [
        tuple(sorted((name, int(value)) for name, value in re.findall(r"^(\w+) = (-?\d+);$", block, re.MULTILINE)))
        for block in blocks
    ]
    if objective is None:
        return frozenset(solutions)
    if not solutions:
        return None
    values = dict(solutions[-1])
    return sum(coefficient * values[name] for name, coefficient in objective.items())


def _random_model(seed: int, offset_index_sets: bool) -> tuple[str, dict[str, int] | None]:
    """
    Makes a small random MiniZinc model: a few scalar integer variables with the same domain, random constraints, a
    random search annotation, and in one case of three a linear objective. Scalars, so that all the solvers print the
    same form. To sweep more seeds, run scripts/differential_sweep.py.

    :param seed: the seed
    :type seed: int
    :param offset_index_sets: whether the constraints are globals on arrays whose index sets do not start at 1
    :type offset_index_sets: bool

    :return: the MiniZinc text, and the coefficient of each variable in the objective, or None for a satisfaction model
    :rtype: tuple[str, Optional[dict[str, int]]]
    """
    rng = random.Random(seed)
    lo = rng.randint(-3, 1)
    hi = lo + rng.randint(3, 5)
    xs = [f"x{i}" for i in range(1, rng.randint(4, 5) + 1)]
    lines = ['include "globals.mzn";'] + [f"var {lo}..{hi}: {x};" for x in xs]
    fresh: list[str] = []  # the variables that a constraint declares for itself
    makers = list(OFFSET_INDEX_SET_MAKERS if offset_index_sets else CONSTRAINT_MAKERS)
    for _ in range(rng.randint(2, 4)):
        maker = rng.choice(makers)
        if maker in FRESH_VARIABLE_MAKERS:
            # each one declares its own variables: two of them can give a million solutions
            makers = [other for other in makers if other not in FRESH_VARIABLE_MAKERS]
        lines += maker(rng, xs, lo, hi, fresh)
    annotation = rng.choice(SEARCH_ANNOTATIONS).replace("XS", f"[{', '.join(xs + fresh)}]")
    if rng.randrange(3) == 0:
        # a warm start orders the search and must not change the answers; a value can be out of the domain
        values = ", ".join(str(rng.randint(lo - 1, hi + 1)) for _ in xs)
        annotation = f" :: warm_start([{', '.join(xs)}], [{values}])" + annotation
    if rng.randrange(3) == 0:
        objective = {x: rng.choice([-3, -2, -1, 1, 2, 3]) for x in xs}
        terms = " + ".join(f"{coefficient} * {x}" for x, coefficient in objective.items())
        lines.append(f"solve{annotation} minimize {terms};")
        return "\n".join(lines) + "\n", objective
    lines.append(f"solve{annotation} satisfy;")
    return "\n".join(lines) + "\n", None


def _linear(rng: random.Random, xs: list[str], lo: int, hi: int, fresh: list[str]) -> list[str]:
    terms = rng.sample(xs, rng.randint(2, 3))
    expression = " + ".join(f"{rng.choice([-3, -2, -1, 1, 2, 3])} * {x}" for x in terms)
    return [f"constraint {expression} {rng.choice(['<=', '>=', '=', '!='])} {rng.randint(-4, 4)};"]


def _logic(rng: random.Random, xs: list[str], lo: int, hi: int, fresh: list[str]) -> list[str]:
    a, b, c = rng.sample(xs, 3)
    v = rng.randint(lo, hi)
    return [
        rng.choice(
            [
                f"constraint ({a} <= {b}) \\/ ({c} = {v});",
                f"constraint ({a} != {v}) -> ({b} < {c});",
                f"constraint ({a} = {b}) <-> ({c} >= {v});",
                f"constraint bool2int({a} > {v}) + bool2int({b} = {c}) + bool2int({c} <= {v}) >= 2;",
                # an odd number of true comparisons: array_bool_xor is a sum equal to 2 * k + 1
                f"constraint xorall([{a} > {v}, {b} = {c}, {c} <= {v}]);",
            ]
        )
    ]


def _arithmetic(rng: random.Random, xs: list[str], lo: int, hi: int, fresh: list[str]) -> list[str]:
    a, b, c = rng.sample(xs, 3)
    d = rng.choice([-3, -2, 2, 3])
    return [
        rng.choice(
            [
                f"constraint {a} * {b} = {c};",
                f"constraint abs({a}) = {b};",
                f"constraint min({a}, {b}) = {c};",
                f"constraint max({a}, {b}) = {c};",
                f"constraint {a} div {d} = {b};",
                f"constraint {a} mod {d} = {b};",
                # a variable divisor: Chuffed rejects it when the signs are not fixed, so Gecode is the reference
                f"constraint {a} div {b} = {c};",
                f"constraint {a} mod {b} = {c};",
                # a variable exponent, also negative: int_pow is an element over the powers of the values of b
                f"constraint pow({a}, {b}) = {c};",
                f"constraint {a} - {b} = {c};",
            ]
        )
    ]


def _all_different(rng: random.Random, xs: list[str], lo: int, hi: int, fresh: list[str]) -> list[str]:
    ys = rng.sample(xs, rng.randint(3, len(xs)))
    annotation, lines = _domain_consistency(rng, ys, range(lo, hi + 1), xs)
    return lines + [f"constraint all_different([{', '.join(ys)}]){annotation};"]


def _domain_consistency(rng: random.Random, ys: list[str], values: range, xs: list[str]) -> tuple[str, list[str]]:
    # with this annotation on an all_different or an inverse, NuCS also filters the values inside the domains, and uses
    # them in an element whose index is a variable of the constraint
    if rng.randrange(2) == 0:
        return "", []
    elements = [rng.choice([*xs, str(rng.choice(values))]) for _ in values]
    return " :: domain_propagation", [
        f"constraint {_array1d(values.start, elements)}[{rng.choice(ys)}] = {rng.choice(xs)};"
    ]


def _element(rng: random.Random, xs: list[str], lo: int, hi: int, fresh: list[str]) -> list[str]:
    index, value = rng.sample(xs, 2)
    if rng.randrange(2) == 0:
        array = [str(rng.randint(lo, hi)) for _ in range(rng.randint(3, 4))]
    else:
        array = [rng.choice(xs) for _ in range(3)]
    return [f"constraint [{', '.join(array)}][{index}] = {value};"]


def _count(rng: random.Random, xs: list[str], lo: int, hi: int, fresh: list[str]) -> list[str]:
    array = ", ".join(rng.sample(xs, 3))
    a, b = rng.sample(xs, 2)
    v, w = rng.sample(range(lo, hi + 1), 2)
    k = rng.randint(0, 3)
    return [
        rng.choice(
            [
                f"constraint count([{array}], {v}) = {a};",
                # a constant count: MiniZinc posts count_geq for <= and count_leq for >=
                f"constraint count([{array}], {v}) <= {k};",
                f"constraint count([{array}], {v}) >= {k};",
                f"constraint at_most({k}, [{array}], {v});",
                f"constraint at_least({k}, [{array}], {v});",
                # a variable count, a variable value, or both
                f"constraint count([{array}], {v}) <= {a};",
                f"constraint count([{array}], {v}) >= {a};",
                f"constraint count([{array}], {b}) = {k};",
                f"constraint count([{array}], {b}) <= {a};",
                f"constraint among({a}, [{array}], {{{v}, {w}}});",
                f"constraint global_cardinality([{array}], [{v}, {w}], [{a}, {b}]);",
                f"constraint nvalue({a}, [{array}]);",
            ]
        )
    ]


def _table(rng: random.Random, xs: list[str], lo: int, hi: int, fresh: list[str]) -> list[str]:
    columns = rng.sample(xs, rng.randint(2, 3))
    rows = [" , ".join(str(rng.randint(lo, hi)) for _ in columns) for _ in range(rng.randint(4, 8))]
    return [f"constraint table([{', '.join(columns)}], [| {' | '.join(rows)} |]);"]


def _shared_table(rng: random.Random, xs: list[str], lo: int, hi: int, fresh: list[str]) -> list[str]:
    # two constraints on the same array, whose impossible rows the adapter removes: the first one has a variable whose
    # domain has holes, the second one a constant, and some values are outside the domains
    x, y, z = rng.sample(xs, 3)
    keys = [rng.randint(lo, hi) for _ in range(rng.randint(8, 12))]
    rows = " | ".join(f"{key}, {rng.randint(lo - 1, hi + 1)}" for key in keys)
    values = ", ".join(str(value) for value in sorted(rng.sample(range(lo, hi + 1), 3)))
    return [
        f"constraint {x} in {{{values}}};",
        f"constraint table([{x}, {y}], [| {rows} |]);",
        f"constraint table([{rng.choice(keys)}, {z}], [| {rows} |]);",
    ]


def _table_of_functions(rng: random.Random, xs: list[str], lo: int, hi: int, fresh: list[str]) -> list[str]:
    # a table on a variable, and on the quotient and the remainder of another one: LcgSolver joins these two columns
    x, y = rng.sample(xs, 2)
    size = rng.randint(2, 3)
    rows = [
        f"{rng.randint(lo, hi)}, {rng.randint(0, (hi - lo) // size)}, {rng.randrange(size)}"
        for _ in range(rng.randint(6, 14))
    ]
    columns = f"[{x}, ({y} - {lo}) div {size}, ({y} - {lo}) mod {size}]"
    return [f"constraint table({columns}, [| {' | '.join(rows)} |]);"]


def _order(rng: random.Random, xs: list[str], lo: int, hi: int, fresh: list[str]) -> list[str]:
    a, b, c, d = rng.sample(xs, 4)
    # two values: with s = t, Gecode accepts t, and the decomposition of MiniZinc forbids it
    v, w = rng.sample(range(lo, hi + 1), 2)
    return [
        rng.choice(
            [
                f"constraint lex_lesseq([{a}, {b}], [{c}, {d}]);",
                f"constraint increasing([{a}, {b}, {c}]);",
                f"constraint value_precede({v}, {w}, [{a}, {b}, {c}, {d}]);",
            ]
        )
    ]


def _scheduling(rng: random.Random, xs: list[str], lo: int, hi: int, fresh: list[str]) -> list[str]:
    starts = rng.sample(xs, 3)
    durations = ", ".join(str(rng.randint(1, 3)) for _ in starts)
    if rng.randrange(2) == 0:
        return [f"constraint disjunctive([{', '.join(starts)}], [{durations}]);"]
    resources = ", ".join(str(rng.randint(1, 2)) for _ in starts)
    return [f"constraint cumulative([{', '.join(starts)}], [{durations}], [{resources}], {rng.randint(2, 3)});"]


def _regular(rng: random.Random, xs: list[str], lo: int, hi: int, fresh: list[str]) -> list[str]:
    # the symbols are 1..S, so the values of the domain that are not symbols are not accepted
    symbol_nb = max(1, hi)
    rows = [", ".join(str(rng.randint(0, 3)) for _ in range(symbol_nb)) for _ in range(3)]
    finals = ", ".join(str(q) for q in sorted(rng.sample(range(1, 4), rng.randint(1, 2))))
    sequence = ", ".join(rng.choice(xs) for _ in range(rng.randint(3, 4)))
    return [f"constraint regular([{sequence}], 3, {symbol_nb}, [| {' | '.join(rows)} |], 1, {{{finals}}});"]


def _permutation(rng: random.Random, xs: list[str], lo: int, hi: int, fresh: list[str]) -> list[str]:
    # circuit, subcircuit and inverse need values in 1..m, so they get their own variables, linked to the others
    m = rng.randint(3, 4)
    ys = [f"y{len(fresh) + i}" for i in range(1, m + 1)]
    fresh += ys
    lines = [f"var 1..{m}: {y};" for y in ys] + [f"constraint {ys[0]} != {rng.choice(xs)};"]
    lines += _table_on_permutation(rng, ys, range(1, m + 1), xs, lo, hi)
    kind = rng.choice(["circuit", "subcircuit", "inverse"])
    if kind != "inverse":
        return lines + [f"constraint {kind}([{', '.join(ys)}]);"]
    annotation, element = _domain_consistency(rng, ys, range(1, m + 1), xs)
    lines += element
    if rng.random() < 0.3:  # its own inverse: the pairs of a round
        return lines + [f"constraint inverse([{', '.join(ys)}], [{', '.join(ys)}]){annotation};"]
    zs = [f"y{len(fresh) + i}" for i in range(1, m + 1)]
    fresh += zs
    return (
        lines
        + [f"var 1..{m}: {z};" for z in zs]
        + [f"constraint inverse([{', '.join(ys)}], [{', '.join(zs)}]){annotation};"]
    )


def _table_on_permutation(
    rng: random.Random, ys: list[str], values: range, xs: list[str], lo: int, hi: int
) -> list[str]:
    # LcgSolver gets clauses for a table with two columns on a variable of an inverse
    if rng.randrange(2) == 0:
        return []
    rows = [f"{rng.choice(values)}, {rng.randint(lo, hi)}" for _ in range(rng.randint(5, 12))]
    return [f"constraint table([{rng.choice(ys)}, {rng.choice(xs)}], [| {' | '.join(rows)} |]);"]


def _subgraph(rng: random.Random, xs: list[str], lo: int, hi: int, fresh: list[str]) -> list[str]:
    return _subgraph_from(rng, xs, fresh, 1)


def _subgraph_from(rng: random.Random, xs: list[str], fresh: list[str], base: int) -> list[str]:
    # a graph of 4 nodes with 4 or 5 edges, whose first node is base: the nodes are comparisons of the variables, and the
    # edges have their own variables. Chuffed 0.14.0 is wrong on connected in two cases, so the graph has no parallel
    # edges, and connected has a selected node: test_subgraphs.py and test_minizinc.py have these cases
    edge_nb = rng.randint(4, 5)
    edges = [f"y{len(fresh) + i}" for i in range(1, edge_nb + 1)]
    fresh += edges
    lines = [f"var 0..1: {y};" for y in edges]
    nodes = _array1d(base, [f"({x} {rng.choice(['<', '<=', '!='])} {rng.choice(xs)})" for x in rng.sample(xs, 4)])
    ends = rng.sample(list(itertools.combinations(range(base, base + 4), 2)), edge_nb)
    graph = f"{[x for x, _ in ends]}, {[y for _, y in ends]}"
    selected = f"{nodes}, [{', '.join(f'{y} = 1' for y in edges)}]"
    kind = rng.choice(["connected", "reachable", "tree"])
    if kind == "connected":
        return lines + [f"constraint connected({graph}, {selected});", f"constraint exists({nodes});"]
    root = f"y{len(fresh) + 1}"
    fresh.append(root)
    size = f"4, {edge_nb}, " if base == 1 and rng.randrange(2) == 0 else ""  # the two forms of the library
    return lines + [f"var {base}..{base + 3}: {root};", f"constraint {kind}({size}{graph}, {root}, {selected});"]


def _array1d(base: int, items: list[str]) -> str:
    return f"array1d({base}..{base + len(items) - 1}, [{', '.join(items)}])"


def _offset_base(rng: random.Random, negative: bool = True) -> int:
    return rng.choice(OFFSET_BASES if negative else NONNEGATIVE_OFFSET_BASES)


def _offset_element(rng: random.Random, xs: list[str], lo: int, hi: int, fresh: list[str]) -> list[str]:
    index, value = rng.sample(xs, 2)
    size = rng.randint(3, 4)
    if rng.randrange(2) == 0:
        array = [str(rng.randint(lo, hi)) for _ in range(size)]
    else:
        array = [rng.choice(xs) for _ in range(size)]
    return [f"constraint {_array1d(_offset_base(rng), array)}[{index}] = {value};"]


def _offset_arg(rng: random.Random, xs: list[str], lo: int, hi: int, fresh: list[str]) -> list[str]:
    *array, result = rng.sample(xs, 4)
    if rng.randrange(2) == 0:
        # an array of booleans, for the Boolean forms of the library
        array = [f"({x} {rng.choice(['<', '<=', '='])} {rng.choice(xs)})" for x in array]
    return [f"constraint {rng.choice(['arg_max', 'arg_min'])}({_array1d(_offset_base(rng, False), array)}) = {result};"]


def _offset_member(rng: random.Random, xs: list[str], lo: int, hi: int, fresh: list[str]) -> list[str]:
    *array, value = rng.sample(xs, 4)
    if rng.randrange(2) == 0:
        array = [str(v) for v in rng.sample(range(lo, hi + 1), 3)]
    return [f"constraint member({_array1d(_offset_base(rng), array)}, {value});"]


def _offset_lex(rng: random.Random, xs: list[str], lo: int, hi: int, fresh: list[str]) -> list[str]:
    # the arrays can have different lengths: the shorter one is compared with a prefix of the other
    x = [rng.choice(xs) for _ in range(rng.randint(1, 3))]
    y = [rng.choice(xs) for _ in range(rng.randint(1, 3))]
    if rng.randrange(2) == 0:
        # arrays of booleans, for the Boolean forms of the library
        x, y = ([f"({v} {rng.choice(['<', '<=', '='])} {rng.choice(xs)})" for v in array] for array in (x, y))
    # the two arrays get different index sets: the constraint compares them by position
    arrays = f"{_array1d(_offset_base(rng), x)}, {_array1d(_offset_base(rng), y)}"
    return [f"constraint {rng.choice(['lex_lesseq', 'lex_less'])}({arrays});"]


def _offset_cardinality(rng: random.Random, xs: list[str], lo: int, hi: int, fresh: list[str]) -> list[str]:
    array = rng.sample(xs, 3)
    a, b = rng.sample(xs, 2)
    v, w = rng.sample(range(lo, hi + 1), 2)
    base = _offset_base(rng)
    arrays = f"{_array1d(_offset_base(rng), array)}, {_array1d(base, [str(v), str(w)])}, {_array1d(base, [a, b])}"
    return [f"constraint global_cardinality({arrays});"]


def _offset_scheduling(rng: random.Random, xs: list[str], lo: int, hi: int, fresh: list[str]) -> list[str]:
    base = _offset_base(rng)
    starts = rng.sample(xs, 3)
    durations = [str(rng.randint(1, 3)) for _ in starts]
    kind = rng.choice(["disjunctive", "disjunctive_strict", "cumulative"])
    if kind != "cumulative":
        return [f"constraint {kind}({_array1d(base, starts)}, {_array1d(base, durations)});"]
    resources = [str(rng.randint(1, 2)) for _ in starts]
    arrays = f"{_array1d(base, starts)}, {_array1d(base, durations)}, {_array1d(base, resources)}"
    return [f"constraint cumulative({arrays}, {rng.randint(2, 3)});"]


def _offset_variable_scheduling(rng: random.Random, xs: list[str], lo: int, hi: int, fresh: list[str]) -> list[str]:
    # some durations, some demands and the capacity are variables: each subset has its own path in the library
    starts = rng.sample(xs, 3)
    lines = []

    def term(low: int, high: int) -> str:
        if rng.randrange(2) == 0:
            return str(rng.randint(low, high))
        name = f"c{len(fresh)}"
        fresh.append(name)
        lines.append(f"var {low}..{high}: {name};")
        return name

    durations = [term(0, 2) for _ in starts]
    demands = [term(0, 2) for _ in starts]
    base = _offset_base(rng)
    arrays = ", ".join(_array1d(base, array) for array in (starts, durations, demands))
    capacity = term(1, 3)
    return [*lines, f"constraint cumulative({arrays}, {capacity});"]


def _offset_diffn(rng: random.Random, xs: list[str], lo: int, hi: int, fresh: list[str]) -> list[str]:
    base = _offset_base(rng)
    x1, x2, y1, y2 = rng.sample(xs, 4)
    widths = [str(rng.randint(1, 2)) for _ in range(2)]
    heights = [str(rng.randint(1, 2)) for _ in range(2)]
    origins = f"{_array1d(base, [x1, x2])}, {_array1d(base, [y1, y2])}"
    return [f"constraint diffn({origins}, {_array1d(base, widths)}, {_array1d(base, heights)});"]


def _offset_permutation(rng: random.Random, xs: list[str], lo: int, hi: int, fresh: list[str]) -> list[str]:
    # the values of the variables are positions in the index set of the other array, or of the same array
    m = rng.randint(3, 4)
    kind = rng.choice(["circuit", "subcircuit", "inverse"])
    base, other_base = _offset_base(rng, kind != "inverse"), _offset_base(rng, kind != "inverse")
    ys = [f"y{len(fresh) + i}" for i in range(1, m + 1)]
    fresh += ys
    value_base = other_base if kind == "inverse" else base
    lines = [f"var {value_base}..{value_base + m - 1}: {y};" for y in ys] + [f"constraint {ys[0]} != {rng.choice(xs)};"]
    lines += _table_on_permutation(rng, ys, range(value_base, value_base + m), xs, lo, hi)
    if kind != "inverse":
        return lines + [f"constraint {kind}({_array1d(base, ys)});"]
    annotation, element = _domain_consistency(rng, ys, range(value_base, value_base + m), xs)
    zs = [f"y{len(fresh) + i}" for i in range(1, m + 1)]
    fresh += zs
    return (
        lines
        + element
        + [f"var {base}..{base + m - 1}: {z};" for z in zs]
        + [f"constraint inverse({_array1d(base, ys)}, {_array1d(other_base, zs)}){annotation};"]
    )


def _offset_subgraph(rng: random.Random, xs: list[str], lo: int, hi: int, fresh: list[str]) -> list[str]:
    return _subgraph_from(rng, xs, fresh, _offset_base(rng))


def _offset_bin_packing(rng: random.Random, xs: list[str], lo: int, hi: int, fresh: list[str]) -> list[str]:
    # the bins are positions in the index set of the loads or of the capacities, and one value is not a bin
    bin_nb = rng.randint(2, 3)
    base, item_base = _offset_base(rng), _offset_base(rng)
    bins = [f"y{len(fresh) + i}" for i in range(1, 4)]
    fresh += bins
    weights = [str(rng.randint(1, 2)) for _ in bins]
    lines = [f"var {base - 1}..{base + bin_nb - 1}: {b};" for b in bins] + [
        f"constraint {bins[0]} != {rng.choice(xs)};"
    ]
    kind = rng.choice(["bin_packing_load", "bin_packing_capa", "bin_packing"])
    if kind == "bin_packing_load":
        loads = rng.sample(xs, bin_nb)
        constraint = f"bin_packing_load({_array1d(base, loads)}, {_array1d(item_base, bins)}, "
    elif kind == "bin_packing_capa":
        capacities = [str(rng.randint(1, 3)) for _ in range(bin_nb)]
        constraint = f"bin_packing_capa({_array1d(base, capacities)}, {_array1d(item_base, bins)}, "
    else:
        constraint = f"bin_packing({rng.randint(2, 3)}, {_array1d(item_base, bins)}, "
    return lines + [f"constraint {constraint}{_array1d(item_base, weights)});"]


def _set_union(rng: random.Random, xs: list[str], lo: int, hi: int, fresh: list[str]) -> list[str]:
    # array2set, which NuCS compiles with nosets.mzn and its own fzn_array_int_union; Gecode has set variables
    array = rng.sample(xs, 3)
    a, b = rng.sample(xs, 2)
    v = rng.randint(lo, hi)
    lines = []
    if rng.randrange(2) == 0:
        # optional elements, as a set comprehension with a condition on variables makes: fzn_array_opt_int_union. The
        # condition is on a variable of its own: when the compilation fixes it, the element is the constant <>, whose
        # domain is infinite, and Gecode and Chuffed reject the model (another constraint can narrow a variable of xs)
        y = f"y{len(fresh) + 1}"
        fresh.append(y)
        lines.append(f"var 0..1: {y};")
        set_ = f"array2set([if {y} > 0 then {array[0]} else <> endif, {array[1]}, {array[2]}])"
    else:
        set_ = f"array2set([{', '.join(array)}])"
    return lines + [
        rng.choice(
            [
                f"constraint card({set_}) = {a};",
                f"constraint {v} in {set_};",
                f"constraint not ({a} in {set_});",
                f"constraint {set_} = array2set([{a}, {b}]);",
                f"constraint {set_} subset array2set([{a}, {b}, {v}]);",
            ]
        )
    ]


CONSTRAINT_MAKERS: tuple[Callable[[random.Random, list[str], int, int, list[str]], list[str]], ...] = (
    _linear,
    _logic,
    _arithmetic,
    _all_different,
    _element,
    _count,
    _table,
    _shared_table,
    _table_of_functions,
    _order,
    _scheduling,
    _regular,
    _set_union,
    _permutation,
    _subgraph,
)
# the globals whose meaning, or whose library file in NuCS, depends on the index sets of their arrays
OFFSET_INDEX_SET_MAKERS: tuple[Callable[[random.Random, list[str], int, int, list[str]], list[str]], ...] = (
    _offset_element,
    _offset_arg,
    _offset_member,
    _offset_lex,
    _offset_cardinality,
    _offset_scheduling,
    _offset_variable_scheduling,
    _offset_diffn,
    _offset_permutation,
    _offset_bin_packing,
    _offset_subgraph,
)
# the makers that declare their own variables: a model gets at most one of them
FRESH_VARIABLE_MAKERS = (
    _permutation,
    _subgraph,
    _offset_variable_scheduling,
    _offset_permutation,
    _offset_bin_packing,
    _offset_subgraph,
)
