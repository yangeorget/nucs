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
End-to-end tests driving the real ``minizinc`` binary with the NuCS solver.

These are skipped unless ``minizinc`` is on PATH (or pointed to by the ``MINIZINC`` env var); they are the
first-milestone gate and are meant to be run on a machine with MiniZinc installed.
"""

import itertools
import json
import os
import re
import shutil
import subprocess

import pytest

from nucs.fzn.builtins import BUILTINS
from nucs.fzn.model import build_model
from nucs.fzn.parser import parse
from nucs.propagators.propagators import ALG_ADD_C_EQ

SHARE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "nucs", "fzn", "share")
GLOBALS_LIB = os.path.join(SHARE_DIR, "minizinc", "nucs")

MINIZINC = os.environ.get("MINIZINC") or shutil.which("minizinc")

# global name as used in a model -> (model snippet, predicate that must survive in the FlatZinc,
#                                    redefinition file that keeps it native)
KEPT_GLOBALS = {
    "all_different": (
        "array[1..4] of var 1..4: q; constraint all_different(q);",
        "fzn_all_different_int",
        "fzn_all_different_int.mzn",
    ),
    "arg_max": (
        "array[1..4] of var 0..9: x; var 1..4: i; constraint i = arg_max(x);",
        "nucs_maximum_arg_int",
        "fzn_arg_max_int.mzn",
    ),
    "arg_max_bool": (
        "array[1..4] of var bool: x; var 1..4: i; constraint i = arg_max(x);",
        "nucs_maximum_arg_int",
        "fzn_arg_max_bool.mzn",
    ),
    "arg_min": (
        "array[1..4] of var 0..9: x; var 1..4: i; constraint i = arg_min(x);",
        "nucs_minimum_arg_int",
        "fzn_arg_min_int.mzn",
    ),
    "arg_min_bool": (
        "array[1..4] of var bool: x; var 1..4: i; constraint i = arg_min(x);",
        "nucs_minimum_arg_int",
        "fzn_arg_min_bool.mzn",
    ),
    "at_least": (
        "array[1..4] of var 1..4: x; constraint at_least(2, x, 3);",
        "fzn_count_leq",
        "fzn_at_least_int.mzn",
    ),
    "at_most": (
        "array[1..4] of var 1..4: x; constraint at_most(2, x, 3);",
        "fzn_count_geq",
        "fzn_at_most_int.mzn",
    ),
    "bin_packing": (
        "array[1..3] of var 1..2: bin; constraint bin_packing(4, bin, [2, 3, 1]);",
        "nucs_bin_packing_load",
        "fzn_bin_packing.mzn",
    ),
    "bin_packing_capa": (
        "array[1..3] of var 1..2: bin; constraint bin_packing_capa([4, 4], bin, [2, 3, 1]);",
        "nucs_bin_packing_load",
        "fzn_bin_packing_capa.mzn",
    ),
    "bin_packing_load": (
        "array[1..2] of var 0..9: load; array[1..3] of var 1..2: bin; "
        + "constraint bin_packing_load(load, bin, [2, 3, 1]);",
        "nucs_bin_packing_load",
        "fzn_bin_packing_load.mzn",
    ),
    "circuit": (
        "array[1..4] of var 1..4: s; constraint circuit(s);",
        "nucs_circuit",
        "fzn_circuit.mzn",
    ),
    "count_eq": (
        "array[1..4] of var 1..4: x; constraint count_eq(x, 2, 2);",
        "fzn_count_eq",
        "fzn_count_eq.mzn",
    ),
    "count_geq": (
        "array[1..4] of var 1..4: x; constraint count_geq(x, 2, 2);",
        "fzn_count_geq",
        "fzn_count_geq.mzn",
    ),
    "count_leq": (
        "array[1..4] of var 1..4: x; constraint count_leq(x, 2, 2);",
        "fzn_count_leq",
        "fzn_count_leq.mzn",
    ),
    "cumulative": (
        "array[1..3] of var 0..9: s; constraint cumulative(s, [2, 3, 1], [1, 2, 1], 3);",
        "nucs_cumulative",
        "fzn_cumulative.mzn",
    ),
    "cumulative_var": (
        "array[1..2] of var 0..9: s; array[1..2] of var 0..1: d; constraint cumulative(s, d, [1, 1], 2);",
        "nucs_cumulative_var",
        "fzn_cumulative.mzn",
    ),
    "diffn": (
        "array[1..3] of var 0..9: x; array[1..3] of var 0..9: y; constraint diffn(x, y, [2, 3, 1], [2, 1, 2]);",
        "nucs_diffn",
        "fzn_diffn.mzn",
    ),
    "disjunctive": (
        "array[1..3] of var 0..9: s; constraint disjunctive(s, [2, 3, 1]);",
        "nucs_disjunctive",
        "fzn_disjunctive_strict.mzn",
    ),
    # a zero duration routes disjunctive to the non-strict fzn_disjunctive, which drops the zero-duration
    # tasks (they may sit anywhere) and keeps the rest on the native propagator
    "disjunctive_non_strict": (
        "array[1..3] of var 0..9: s; constraint disjunctive(s, [2, 0, 1]);",
        "nucs_disjunctive",
        "fzn_disjunctive.mzn",
    ),
    "exactly": (
        "array[1..4] of var 1..4: x; constraint exactly(2, x, 3);",
        "fzn_count_eq",
        "fzn_exactly_int.mzn",
    ),
    # global_cardinality_low_up is deprecated; the modern global_cardinality(x, cover, lb, ub) lowers to
    # the same fzn_global_cardinality_low_up predicate that NuCS keeps native.
    "global_cardinality": (
        "array[1..4] of var 1..4: x; constraint global_cardinality(x,[1,2,3,4],[0,0,0,0],[2,2,2,2]);",
        "fzn_global_cardinality_low_up",
        "fzn_global_cardinality_low_up.mzn",
    ),
    "if_then_else": (
        "array[1..3] of var bool: c; array[1..3] of var bool: x; var bool: y; "
        + "constraint y = if c[1] then x[1] elseif c[2] then x[2] else x[3] endif;",
        "nucs_if_then_else_var_bool",
        "fzn_if_then_else_var_bool.mzn",
    ),
    "if_then_else_int": (
        "var bool: a; var bool: b; var 0..9: y; constraint y = if a then 3 elseif b then 7 else 5 endif;",
        "nucs_if_then_else_int",
        "fzn_if_then_else_int.mzn",
    ),
    "if_then_else_bool": (
        "var bool: a; var bool: b; var bool: z; constraint z = if a then true elseif b then false else true endif;",
        "nucs_if_then_else_bool",
        "fzn_if_then_else_bool.mzn",
    ),
    "if_then_else_var_int": (
        "var bool: c; var 0..5: x; var 0..5: y; constraint y = if c then x else 0 endif;",
        "nucs_if_then_else_var_int",
        "fzn_if_then_else_var_int.mzn",
    ),
    "increasing": (
        "array[1..4] of var 0..9: x; constraint increasing(x);",
        "fzn_increasing_int",
        "fzn_increasing_int.mzn",
    ),
    "inverse": (
        "array[1..3] of var 1..3: f; array[1..3] of var 1..3: g; constraint inverse(f,g);",
        "nucs_inverse",
        "fzn_inverse.mzn",
    ),
    "lex_less": (
        "array[1..3] of var 0..2: a; array[1..3] of var 0..2: b; constraint lex_less(a,b);",
        "fzn_lex_less_int",
        "fzn_lex_less_int.mzn",
    ),
    "lex_lesseq": (
        "array[1..3] of var 0..2: a; array[1..3] of var 0..2: b; constraint lex_lesseq(a,b);",
        "fzn_lex_lesseq_int",
        "fzn_lex_lesseq_int.mzn",
    ),
    "member_int": (
        'include "member.mzn"; var 0..600: x; constraint member([3, 5, 7, 23, 507], x);',
        "nucs_member_int",
        "fzn_member_int.mzn",
    ),
    "member_int_imp": (
        'include "member.mzn"; var 0..600: x; var bool: b; constraint member([3, 5, 7, 23, 507], x) \\/ b;',
        "nucs_member_int_imp",
        "fzn_member_int_imp.mzn",
    ),
    "member_int_reif": (
        'include "member.mzn"; var 0..600: x; var bool: b; constraint b <-> member([3, 5, 7, 23, 507], x);',
        "nucs_member_int_reif",
        "fzn_member_int_reif.mzn",
    ),
    "nvalue": (
        "var 0..4: n; array[1..4] of var 0..3: x; constraint nvalue(n, x);",
        "fzn_nvalue",
        "fzn_nvalue.mzn",
    ),
    "regular": (
        "array[1..3] of var 1..2: x; constraint regular(x, 2, 2, [| 1, 2 | 2, 2 |], 1, {2});",
        "nucs_regular",
        "fzn_regular.mzn",
    ),
    "strictly_increasing": (
        "array[1..4] of var 0..9: x; constraint strictly_increasing(x);",
        "fzn_strictly_increasing_int",
        "fzn_strictly_increasing_int.mzn",
    ),
    "global_cardinality_fixed_counts": (
        "array[1..4] of var 0..9: x; constraint global_cardinality(x, [0, 9], [1, 2]);",
        "fzn_global_cardinality_low_up",
        "fzn_global_cardinality.mzn",
    ),
    "seq_precede_chain": (
        "array[1..5] of var -1..4: x; constraint seq_precede_chain(x);",
        "fzn_value_precede_chain_int",
        "fzn_seq_precede_chain_int.mzn",
    ),
    "subcircuit": (
        "array[1..4] of var 1..4: x; constraint subcircuit(x);",
        "nucs_subcircuit",
        "fzn_subcircuit.mzn",
    ),
    "table": (
        "array[1..2] of var 0..2: t; constraint table(t, [| 0,1 | 1,2 |]);",
        "nucs_table_int",
        "fzn_table_int.mzn",
    ),
    "table_bool": (
        "array[1..2] of var bool: t; constraint table(t, [| true,false | false,true |]);",
        "nucs_table_int",
        "fzn_table_bool.mzn",
    ),
    "value_precede": (
        "array[1..4] of var 0..3: x; constraint value_precede(1, 2, x);",
        "fzn_value_precede_int",
        "fzn_value_precede_int.mzn",
    ),
    "value_precede_chain": (
        "array[1..4] of var 0..3: x; constraint value_precede_chain([1, 2, 3], x);",
        "fzn_value_precede_chain_int",
        "fzn_value_precede_chain_int.mzn",
    ),
}


def _compile_to_fzn(model: str, tmp_path) -> str:  # type: ignore[no-untyped-def]
    """Compiles a MiniZinc model to FlatZinc with the NuCS solver, returning the FlatZinc text."""
    return _compile(model, tmp_path).stdout


def _compile(model: str, tmp_path) -> subprocess.CompletedProcess[str]:  # type: ignore[no-untyped-def]
    """
    Compiles a MiniZinc model to FlatZinc with the NuCS solver of this checkout (MZN_SOLVER_PATH: the CI does not
    register it), and returns the process, with the FlatZinc on stdout and the messages of MiniZinc on stderr.
    """
    assert MINIZINC is not None
    model_path = tmp_path / "model.mzn"
    model_path.write_text(f'include "globals.mzn";\n{model}\nsolve satisfy;\n')
    env = dict(os.environ, MZN_SOLVER_PATH=SHARE_DIR)
    result = subprocess.run(
        [MINIZINC, "-c", "--solver", "nucs", str(model_path), "--output-fzn-to-stdout"],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result


def _solve(model: str, tmp_path) -> str:  # type: ignore[no-untyped-def]
    """Solves a MiniZinc model with the NuCS solver, returning the solution stream text."""
    assert MINIZINC is not None
    model_path = tmp_path / "model.mzn"
    model_path.write_text(f'include "globals.mzn";\n{model}\n')
    env = dict(os.environ, MZN_SOLVER_PATH=SHARE_DIR)
    result = subprocess.run(
        [MINIZINC, "--solver", "nucs", str(model_path)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def _count_solutions(model: str, tmp_path) -> int:  # type: ignore[no-untyped-def]
    """Counts every solution of a MiniZinc model with the NuCS solver."""
    assert MINIZINC is not None
    model_path = tmp_path / "model.mzn"
    model_path.write_text(f'include "globals.mzn";\n{model}\nsolve satisfy;\n')
    env = dict(os.environ, MZN_SOLVER_PATH=SHARE_DIR)
    result = subprocess.run(
        [MINIZINC, "--solver", "nucs", "-a", str(model_path)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.count("----------")


def _stdlib_dir() -> str:
    """The directory of the standard library of the installed minizinc."""
    assert MINIZINC is not None
    out = subprocess.run([MINIZINC, "--config-dirs"], capture_output=True, text=True, check=True).stdout
    return str(json.loads(out)["mznStdlibDir"])


def _predicates(path: str) -> list[tuple[str, str, bool]]:
    """
    Returns the name, the parameters and whether there is a body, for each predicate of a MiniZinc file.

    The parameters end at the parenthesis that closes the first one, and annotations can come before the ";" of a
    declaration or the "=" of a body.
    """
    with open(path) as file:
        text = re.sub(r"%[^\n]*", "", file.read())
    predicates = []
    for match in re.finditer(r"\bpredicate\s+(\w+)\s*\(", text):
        depth, end = 1, match.end()
        while depth:
            depth += {"(": 1, ")": -1}.get(text[end], 0)
            end += 1
        tail = re.match(r"\s*(?:::\s*\w+(?:\([^)]*\))?\s*)*([;=])", text[end:])
        predicates.append((match.group(1), text[match.end() : end - 1], tail is not None and tail.group(1) == "="))
    return predicates


def _seq_precede_chain(x: tuple[int, ...]) -> bool:
    """Each value v >= 2 first occurs after v - 1 does."""
    seen = 0
    for value in x:
        if value > seen + 1:
            return False
        seen = max(seen, value)
    return True


@pytest.mark.parametrize(
    "model, count",
    [
        # values below 1 are free, so -1 and 0 may appear anywhere
        (
            "array[1..5] of var -1..4: x; constraint seq_precede_chain(x);",
            sum(1 for x in itertools.product(range(-1, 5), repeat=5) if _seq_precede_chain(x)),
        ),
        # a non-contiguous cover with fixed counts: 0 once, 9 twice, anything else in the remaining place
        (
            "array[1..4] of var 0..9: x; constraint global_cardinality(x, [0, 9], [1, 2]);",
            sum(1 for x in itertools.product(range(10), repeat=4) if x.count(0) == 1 and x.count(9) == 2),
        ),
        # closed: every variable takes a covered value
        (
            "array[1..4] of var 0..9: x; constraint global_cardinality_closed(x, [0, 5, 9], [1, 2, 1]);",
            sum(
                1
                for x in itertools.product((0, 5, 9), repeat=4)
                if x.count(0) == 1 and x.count(5) == 2 and x.count(9) == 1
            ),
        ),
        # each item is in a bin: 0 and 3 are not bins, and on 0-based loads, -1 and 2 are not
        (
            "array[1..2] of var 0..5: load; array[1..3] of var 0..3: bin; constraint bin_packing_load(load, bin, [2, 1, 1]);",
            2**3,
        ),
        (
            "array[0..1] of var 0..5: load; array[1..3] of var -1..2: bin; constraint bin_packing_load(load, bin, [2, 1, 1]);",
            2**3,
        ),
        # MiniZinc: count_leq(x, y, c) is c <= count, and it posts count(x, y) <= c as count_geq(x, y, c)
        ("array[1..3] of var 0..1: x; constraint count_leq(x, 1, 2);", 4),
        ("array[1..3] of var 0..1: x; constraint count_geq(x, 1, 2);", 7),
        ("array[1..3] of var 0..1: x; constraint count(x, 1) <= 1;", 4),
        ("array[1..3] of var 0..1: x; constraint count(x, 1) >= 2;", 4),
        ("array[1..3] of var 0..1: x; constraint at_most(1, x, 1);", 4),
        ("array[1..3] of var 0..1: x; constraint at_least(2, x, 1);", 4),
        # a variable count, a variable value, or both; n in 0..2 gives 12 solutions for <= and 19 for >=, so a
        # reversed comparison fails
        (
            "array[1..3] of var 0..1: x; var 0..2: n; constraint count(x, 1) <= n;",
            sum(1 for x in itertools.product(range(2), repeat=3) for n in range(3) if x.count(1) <= n),
        ),
        (
            "array[1..3] of var 0..1: x; var 0..2: n; constraint count(x, 1) >= n;",
            sum(1 for x in itertools.product(range(2), repeat=3) for n in range(3) if x.count(1) >= n),
        ),
        (
            "array[1..3] of var 0..1: x; var 0..1: v; constraint count(x, v) = 2;",
            sum(1 for x in itertools.product(range(2), repeat=3) for v in range(2) if x.count(v) == 2),
        ),
        (
            "array[1..3] of var 0..1: x; var -1..2: v; var -2..5: n; constraint count(x ++ [v, 1], v) >= n;",
            sum(
                1
                for x in itertools.product(range(2), repeat=3)
                for v in range(-1, 3)
                for n in range(-2, 6)
                if (*x, v, 1).count(v) >= n
            ),
        ),
        # a fixed count outside 0..n: no solution
        ("array[1..3] of var 0..3: x; constraint count(x, 2) = -1;", 0),
        ("array[1..3] of var 0..3: x; constraint count(x, 2) = 4;", 0),
        ("array[1..3] of var 0..3: x; constraint at_most(-1, x, 2);", 0),
        ("array[1..3] of var 0..3: x; constraint at_least(4, x, 2);", 0),
        # variable counts keep the standard decomposition
        (
            "array[1..3] of var 0..3: x; array[1..2] of var 0..3: c; constraint global_cardinality(x, [1, 2], c);",
            4**3,
        ),
    ],
)
def test_redirected_global_counts_solutions(model, count, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """A global the library redirects onto a native propagator keeps exactly its solutions."""
    assert _count_solutions(model, tmp_path) == count


def _truncated_div(x: int, y: int) -> int:
    """The quotient of MiniZinc's div: it rounds toward zero."""
    return abs(x) // abs(y) * (1 if (x >= 0) == (y > 0) else -1)


@pytest.mark.parametrize(
    "model, count",
    [
        # a divisor with 0 in its domain, and each sign on each side
        (
            "var -7..7: x; var -3..3: y; var -9..9: q; constraint q = x div y;",
            sum(1 for x in range(-7, 8) for y in range(-3, 4) if y != 0 and -9 <= _truncated_div(x, y) <= 9),
        ),
        # a narrow quotient prunes the dividend and the divisor
        (
            "var -20..20: x; var -6..6: y; var -3..3: q; constraint q = x div y;",
            sum(1 for x in range(-20, 21) for y in range(-6, 7) if y != 0 and -3 <= _truncated_div(x, y) <= 3),
        ),
        # the divisor is the dividend
        ("var -5..5: x; constraint 1 = x div x;", 10),
    ],
)
def test_int_div_by_a_variable_counts_solutions(model, count, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """int_div with a variable divisor is a decomposition: it keeps exactly the solutions of MiniZinc's div."""
    assert _count_solutions(model, tmp_path) == count


def _pow(x: int, y: int) -> int | None:
    """The power of MiniZinc's int_pow: 1 div x^-y when y < 0, and no value for x = 0 with y < 0."""
    if y >= 0:
        return x**y
    return None if x == 0 else _truncated_div(1, x**-y)


@pytest.mark.parametrize(
    "model, count",
    [
        # x with 0 and both signs, and negative exponents: 1 div x^-y is 0 for |x| >= 2 and +-1 for x = +-1
        (
            "var -3..3: x; var -3..3: y; var -30..30: z; constraint z = pow(x, y);",
            sum(
                1
                for x in range(-3, 4)
                for y in range(-3, 4)
                if (power := _pow(x, y)) is not None and -30 <= power <= 30
            ),
        ),
        # an exponent domain with holes: the entries of the values out of the domain are never chosen
        (
            "var -3..3: x; var {-2, 0, 3}: y; var -30..30: z; constraint z = pow(x, y);",
            sum(1 for x in range(-3, 4) for y in (-2, 0, 3) if _pow(x, y) is not None),
        ),
        # a reified comparison holds only where the power has a value that equals z
        (
            (
                "var -2..2: x; var -2..3: y; var -10..10: z; var bool: r;\n"
                "constraint r <-> (pow(x, y) = z); constraint r;"
            ),
            sum(1 for x in range(-2, 3) for y in range(-2, 4) for z in range(-10, 11) if _pow(x, y) == z),
        ),
        # and it is false everywhere else, also where the power has no value (x = 0 with y < 0)
        (
            (
                "var -2..2: x; var -2..3: y; var -10..10: z; var bool: r;\n"
                "constraint r <-> (pow(x, y) = z); constraint not r;"
            ),
            sum(1 for x in range(-2, 3) for y in range(-2, 4) for z in range(-10, 11) if _pow(x, y) != z),
        ),
        # a direct call: 1 div 0 has no value, so no z goes with x = 0 and y = -1 (it gave z = -10)
        ("var 0..0: x; var -1..-1: y; var -10..10: z; constraint int_pow(x, y, z);", 0),
        # a direct call with no bounds on z: a value of the entries of no exponent made the parser stop
        (
            "var 0..2: x; var -2..2: y; var int: z; constraint int_pow(x, y, z);",
            sum(1 for x in range(3) for y in range(-2, 3) if _pow(x, y) is not None),
        ),
        # 2^40 is out of int32, also when y is never 40: the entries make no product larger than the bounds of z
        (
            "var 0..2: x; var 0..40: y; var 0..100: z; constraint z = pow(x, y);",
            sum(1 for x in range(3) for y in range(41) if 0 <= x**y <= 100),
        ),
        # with no bounds on z, the powers up to the largest int32 (and (-4)^15 is less than -2^30)
        (
            "var -4..-1: x; var 2..16: y; var int: z; constraint int_pow(x, y, z);",
            sum(1 for x in range(-4, 0) for y in range(2, 17) if abs(x**y) < 2**31 - 1),
        ),
        # all the solutions, each one time: a free half-reified Boolean for each exponent gave each one 2^26 times
        (
            "var 0..4: x; var -5..28: y; var -185..171: z; constraint int_pow(x, y, z);",
            sum(
                1 for x in range(5) for y in range(-5, 29) if (power := _pow(x, y)) is not None and -185 <= power <= 171
            ),
        ),
    ],
)
def test_int_pow_with_a_variable_exponent_counts_solutions(model, count, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """int_pow is an element over the powers of the values of the exponent: it keeps exactly the solutions of pow."""
    assert _count_solutions(model, tmp_path) == count


@pytest.mark.parametrize(
    "model, count",
    [
        # an odd number of 4 Booleans: half of the 16 assignments
        ("array[1..4] of var bool: b; constraint xorall(b);", 8),
        # under an implication: the 8 assignments of b with r false, and the 4 odd ones with r true
        ("var bool: r; array[1..3] of var bool: b; constraint r -> xorall(b);", 12),
        # the xor of no Boolean is false, so r must be true
        ("array[1..0] of var bool: b; var bool: r; constraint xorall(b) \\/ r;", 1),
    ],
)
def test_array_bool_xor_counts_solutions(model, count, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """array_bool_xor is a sum of the Booleans equal to 2 * k + 1: it keeps exactly the assignments with an odd sum."""
    assert _count_solutions(model, tmp_path) == count


@pytest.mark.parametrize("name", sorted(KEPT_GLOBALS))
def test_global_stays_native(name, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """The NuCS globals library keeps each kept global native instead of decomposing it."""
    model, predicate, _ = KEPT_GLOBALS[name]
    fzn = _compile_to_fzn(model, tmp_path)
    assert f"constraint {predicate}(" in fzn, f"{name} was decomposed instead of kept native:\n{fzn}"


def test_circuit_non_one_based_index_with_wide_domain(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """circuit over an index set 2..5 whose declared domain (-100..100) is wider than the node set: the
    fzn_circuit library rebases successor values to the index set, so the solution is a circuit on 2..5
    (not the garbage negative values produced when the offset was guessed from the variable domain)."""
    out = _solve(
        "array[2..5] of var -100..100: c;\nconstraint circuit(c);\n"
        "solve :: int_search(c, input_order, indomain_min, complete) satisfy;",
        tmp_path,
    )
    # the lexicographically first circuit on nodes 2..5 explored with indomain_min
    assert "c = [2: 3, 3: 4, 4: 5, 5: 2];" in out


def test_subcircuit_non_one_based_index_with_wide_domain(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """subcircuit over an index set 2..5 with a wide declared domain: like circuit, successor values are
    rebased to the node set, so self-loops and the sub-circuit stay within 2..5."""
    out = _solve(
        "array[2..5] of var -100..100: c;\nconstraint subcircuit(c);\n"
        "solve :: int_search(c, input_order, indomain_min, complete) satisfy;",
        tmp_path,
    )
    # indomain_min first grounds every node to a self-loop (the empty sub-circuit)
    assert "c = [2: 2, 3: 3, 4: 4, 5: 5];" in out


def test_inverse_non_one_based_index_with_wide_domain(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """inverse over index sets 2..4 whose declared domains (-100..100) are wider than the node sets: the
    fzn_inverse library rebases each array's values to the other's index set, so g is the genuine inverse of
    f on nodes 2..4 (not garbage from an offset guessed off the variable domain)."""
    out = _solve(
        "array[2..4] of var -100..100: f;\narray[2..4] of var -100..100: g;\n"
        "constraint inverse(f, g);\nconstraint f[2] = 3;\nconstraint f[3] = 4;\nconstraint f[4] = 2;\n"
        "solve satisfy;",
        tmp_path,
    )
    assert "f = [2: 3, 3: 4, 4: 2];" in out
    assert "g = [2: 4, 3: 2, 4: 3];" in out  # the inverse permutation, on nodes 2..4


def test_positive_context_is_half_reified(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Comparisons and memberships used only positively -- here as disjuncts -- flatten to the half-reified
    builtins, not to the fully-reified ones."""
    fzn = _compile_to_fzn(
        "var 0..9: x; var 0..9: y;\n"
        "constraint (x < y) \\/ (x != 3) \\/ (x + 2 * y != 7) \\/ (x in {1, 3, 5}) \\/ (y in 2..6);",
        tmp_path,
    )
    for builtin in ("int_lin_le_imp", "int_ne_imp", "int_lin_ne_imp", "set_in_imp"):
        assert f"constraint {builtin}(" in fzn, f"{builtin} missing:\n{fzn}"
    assert "_reif(" not in fzn, fzn


def test_every_redefinition_file_is_covered() -> None:
    """Fails when a kept-global redefinition exists in the library but no test exercises it.

    Only the per-global ``fzn_*.mzn`` native-predicate files are kept-globals; ``redefinitions.mzn`` is a
    catch-all auto-included file (it supplies overloads, e.g. the non-optional strictly_decreasing), not a
    kept global, so it is excluded.
    """
    on_disk = {f for f in os.listdir(GLOBALS_LIB) if f.startswith("fzn_") and f.endswith(".mzn")}
    covered = {entry[2] for entry in KEPT_GLOBALS.values()}
    assert on_disk == covered, f"uncovered: {sorted(on_disk - covered)}; stale: {sorted(covered - on_disk)}"


@pytest.mark.skipif(MINIZINC is None, reason="needs the standard library of an installed minizinc")
def test_every_int_and_bool_builtin_of_minizinc_is_supported() -> None:
    """
    Fails when MiniZinc can emit an integer or Boolean FlatZinc builtin that NuCS can not solve.

    The builtins are the predicates that std/flatzinc_builtins.mzn declares with no body: MiniZinc never decomposes them.
    NuCS supports one when BUILTINS has a handler for it, or when the NuCS library or a redefinition file of MiniZinc
    that the NuCS library does not hide defines it with a body. Without the definitions of int_pow and array_bool_xor,
    this test names them: both stopped fzn-nucs with =====ERROR=====. A handler can still refuse some forms of its
    builtin, as int_div did with a variable divisor: the count tests of the builtins cover that.
    """
    std = os.path.join(_stdlib_dir(), "std")
    builtins = sorted(
        name
        for name, parameters, has_body in _predicates(os.path.join(std, "flatzinc_builtins.mzn"))
        # NuCS has no float variables, and nosets.mzn rewrites the set variables
        if not has_body and not re.search(r"\bfloat\b|\bset\b|float_|set_", f"{name} {parameters}")
    )
    defined = {
        name
        for directory, files in (
            (GLOBALS_LIB, os.listdir(GLOBALS_LIB)),
            # a redefinition file of the NuCS library hides the file of MiniZinc with the same name
            (std, [f for f in os.listdir(std) if f.startswith("redefinitions") and f not in os.listdir(GLOBALS_LIB)]),
        )
        for file in files
        if file.endswith(".mzn")
        for name, _, has_body in _predicates(os.path.join(directory, file))
        if has_body
    }
    # a parse that finds nothing would pass the last assertion: three builtins that NuCS supports must be there
    assert {"int_div", "int_pow", "array_bool_xor"} <= set(builtins)
    assert [name for name in builtins if name not in BUILTINS and name not in defined] == []


def test_every_native_predicate_of_the_library_has_a_handler() -> None:
    """
    Each predicate that the NuCS library declares with no body, so that MiniZinc keeps it in the FlatZinc, has a
    handler in BUILTINS: the kept globals of the fzn_*.mzn files, and the half-reified builtins of redefinitions.mzn.
    """
    declared = {
        name
        for file in os.listdir(GLOBALS_LIB)
        if file.endswith(".mzn")
        for name, _, has_body in _predicates(os.path.join(GLOBALS_LIB, file))
        if not has_body
    }
    assert sorted(declared - set(BUILTINS)) == []


@pytest.mark.parametrize("name", sorted(KEPT_GLOBALS))
def test_native_predicate_is_dispatched(name) -> None:  # type: ignore[no-untyped-def]
    """Each native predicate the globals library emits has a handler in the BUILTINS dispatch table."""
    _, predicate, _ = KEPT_GLOBALS[name]
    assert predicate in BUILTINS


def test_compiling_with_the_globals_prints_no_warning(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """
    The NuCS library loads with no warning. Its overload of strictly_decreasing named its parameter x, and those of
    MiniZinc name it xs: each compile that included globals.mzn printed a warning about the names.
    """
    result = _compile("array[1..4] of var 1..9: x; constraint strictly_decreasing(x);", tmp_path)
    assert "Warning" not in result.stderr, result.stderr
    assert "constraint fzn_strictly_increasing_int(" in result.stdout


def test_strictly_decreasing_reaches_native_strictly_increasing(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """The redefinitions.mzn non-optional overload routes strictly_decreasing to NuCS's native
    strictly_increasing propagator (over the reversed array) instead of an int_lin_le decomposition chain."""
    fzn = _compile_to_fzn("array[1..4] of var 0..9: x; constraint strictly_decreasing(x);", tmp_path)
    assert "constraint fzn_strictly_increasing_int(" in fzn
    assert "int_lin_le" not in fzn


def test_set_variable_is_decomposed_into_bools(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """The nosets.mzn include rewrites a var set into an array of var bool, so no var set reaches NuCS
    (which has no set variables); the model flattens instead of failing with 'domain set is not supported'."""
    fzn = _compile_to_fzn("var set of 1..4: s; constraint 2 in s; constraint card(s) = 2;", tmp_path)
    assert "var set" not in fzn
    assert "var bool" in fzn


def test_max_reaches_native_array_int_maximum(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """The redefinitions-2.0.mzn body-less declaration keeps the n-ary max native (NuCS's MAX_EQ propagator)
    instead of decomposing it into a chain of binary int_max constraints with one introduced variable each."""
    fzn = _compile_to_fzn("array[1..4] of var 0..9: x; var int: m = max(x);", tmp_path)
    assert "constraint array_int_maximum(" in fzn
    assert "constraint int_max(" not in fzn


def test_min_reaches_native_array_int_minimum(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """The redefinitions-2.0.mzn body-less declaration keeps the n-ary min native (NuCS's MIN_EQ propagator)
    instead of decomposing it into a chain of binary int_min constraints with one introduced variable each."""
    fzn = _compile_to_fzn("array[1..4] of var 0..9: x; var int: m = min(x);", tmp_path)
    assert "constraint array_int_minimum(" in fzn
    assert "constraint int_min(" not in fzn


def test_bin_packing_load_non_one_based_bins(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """bin_packing_load whose load array is indexed from 0: flattening reindexes load to 1..n but leaves the
    bin *values* on the model's own labels, so the propagator's bin offset has to come from the globals
    library. Assuming 1 made every such model unsatisfiable."""
    out = _solve(
        "array[0..2] of var 0..9: load;\narray[1..4] of var 0..2: bin;\n"
        "constraint bin_packing_load(load, bin, [3, 2, 2, 1]);\n"
        "constraint load[0] = 5;\nconstraint load[1] = 2;\nconstraint load[2] = 1;\n"
        "solve :: int_search(bin, input_order, indomain_min, complete) satisfy;",
        tmp_path,
    )
    # items 1 and 2 (weights 3 and 2) fill bin 0, item 3 goes to bin 1 and item 4 to bin 2
    assert "load = [0: 5, 1: 2, 2: 1];" in out
    assert "bin = [0, 0, 1, 2];" in out


@pytest.mark.parametrize("base", [-1, 0, 2])
@pytest.mark.parametrize(
    "function,domain,count", [("arg_max", "0..2", 8), ("arg_min", "0..2", 8), ("arg_max", "bool", 2)]
)
def test_arg_extremum_non_one_based_index(base, function, domain, count, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """
    arg_max and arg_min over an index set that does not start at 1. Flattening gives the array the index set 1..n,
    but the index keeps the value of the model, so the library gives the first index to the propagator. The count
    is that of the arrays whose first extremum is the second element: 8 for 3 values in 0..2, 2 for 3 booleans.
    """
    model = f"array[{base}..{base + 2}] of var {domain}: x;\nconstraint {function}(x) = {base + 1};"
    assert _count_solutions(model, tmp_path) == count


def test_cumulative_variable_demands_over_long_horizon(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """cumulative with variable demands falls back to a decomposition. Over a horizon beyond 5000 it must be the
    task-indexed one, as in the standard library: the time-indexed one posts a sum per time unit, which kept
    test-scheduling from flattening in 600 s."""
    model = "array[1..3] of var 0..9000: s; array[1..3] of var 0..1: r;\nconstraint cumulative(s, [5, 5, 5], r, 1);\n"
    fzn = _compile_to_fzn(model, tmp_path)
    assert fzn.count("constraint ") < 60, f"a per-time-unit decomposition was posted:\n{fzn[:2000]}"


def test_cumulative_variable_demands_counts_solutions(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """The task-indexed decomposition keeps exactly the solutions of cumulative: two unit-duration tasks on a
    capacity-1 resource overlap only when one of them has demand 0."""
    model = "array[1..2] of var 0..2: s; array[1..2] of var 0..1: r;\nconstraint cumulative(s, [1, 1], r, 1);"
    count = sum(
        1 for s0, s1, r0, r1 in itertools.product(range(3), range(3), range(2), range(2)) if s0 != s1 or r0 + r1 <= 1
    )
    assert _count_solutions(model, tmp_path) == count


@pytest.mark.parametrize("second_start, count", [(7000, 3), (7010, 4)])
def test_cumulative_variable_demands_over_long_horizon_counts_solutions(  # type: ignore[no-untyped-def]
    second_start, count, tmp_path
) -> None:
    """The task-indexed decomposition keeps exactly the solutions of cumulative: tasks starting together share
    the capacity-1 resource only when one has demand 0, and tasks that do not overlap never compete."""
    model = (
        "array[1..2] of var 0..9000: s; array[1..2] of var 0..1: r;\n"
        f"constraint cumulative(s, [5, 5], r, 1);\nconstraint s[1] = 7000 /\\ s[2] = {second_start};"
    )
    assert _count_solutions(model, tmp_path) == count


def test_diffn_non_one_based_index(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """diffn over an index set that does not start at 1: the fixed-size arrays the library builds are read at
    that index set, so they must be coerced to it -- an array comprehension is 1-based, and indexing it out of
    range made the whole constraint undefined, hence false."""
    out = _solve(
        "array[0..1] of var 0..3: x;\narray[0..1] of var 0..3: y;\n"
        "constraint diffn(x, y, array1d(0..1, [2, 2]), array1d(0..1, [2, 2]));\n"
        "solve :: int_search(x ++ y, input_order, indomain_min, complete) satisfy;",
        tmp_path,
    )
    assert "=====UNSATISFIABLE=====" not in out
    assert "x = [0: 0, 1: 0];" in out
    assert "y = [0: 0, 1: 2];" in out


@pytest.mark.parametrize(
    "model,constraint,variable_nb",
    [
        ("array[1..5] of var 1..5: s;", "circuit(s)", 5),
        ("array[0..4] of var 0..4: s;", "circuit(s)", 5),
        ("array[2..6] of var -100..100: s;", "circuit(s)", 5),
        ("array[1..5] of var 1..5: s;", "subcircuit(s)", 5),
        ("array[-2..2] of var -100..100: s;", "subcircuit(s)", 5),
        ("array[1..4] of var 1..4: f; array[1..4] of var 1..4: g;", "inverse(f, g)", 8),
        ("array[0..3] of var -9..9: f; array[3..6] of var -9..9: g;", "inverse(f, g)", 8),
    ],
)
def test_graph_global_needs_no_shift_variables(model, constraint, variable_nb, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """circuit, subcircuit and inverse carry their node numbering as a propagator parameter, so the
    successor arrays reach the propagators as they are -- under any index set, and even when the declared
    domains are wider than the node set. Rebasing them used to cost one auxiliary variable and one offset
    propagator per node, which is what this pins down: the model holds exactly the declared variables."""
    fzn = _compile_to_fzn(model + f" constraint {constraint};", tmp_path)
    problem = build_model(parse(fzn)).problem
    assert len(problem.domains) == variable_nb
    assert not any(prop[1] == ALG_ADD_C_EQ for prop in problem.propagators)
