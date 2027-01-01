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
The ``fzn-nucs`` executable that MiniZinc invokes: it reads a FlatZinc file, solves it with NuCS and
streams the solutions on stdout.
"""

import argparse
import sys
import time

from nucs.fzn.errors import FznError
from nucs.fzn.model import build_model
from nucs.fzn.parser import parse
from nucs.fzn.register import register
from nucs.fzn.runner import run
from nucs.fzn.search_annotations import uses_lcg
from nucs.heuristics.domain.random_value_dom_heuristic import RANDOM_SEED_MAX
from nucs.solvers.restart_policies import RestartPolicy, parse_restart


def build_arg_parser() -> argparse.ArgumentParser:
    """
    Builds the command-line argument parser for the FlatZinc solver interface.

    :return: the argument parser
    :rtype: argparse.ArgumentParser
    """
    parser = argparse.ArgumentParser(prog="fzn-nucs", description="Solve a FlatZinc model with NuCS")
    parser.add_argument("fzn", nargs="?", help="the FlatZinc (.fzn) file to solve")
    parser.add_argument(
        "--register",
        action="store_true",
        help="register NuCS as a MiniZinc solver (writes a resolved nucs.msc into the user solvers directory)",
    )
    parser.add_argument(
        "-a",
        "--all-solutions",
        action="store_true",
        help="print all solutions (satisfaction) or every improving solution (optimization)",
    )
    parser.add_argument(
        "-i",
        "--intermediate-solutions",
        action="store_true",
        help="print every improving solution of an optimization problem",
    )
    parser.add_argument("-n", "--num-solutions", type=int, default=None, help="stop after this many solutions")
    parser.add_argument("-s", "--statistics", action="store_true", help="print statistics as stdout comments")
    parser.add_argument(
        "--output-mode",
        choices=["item", "dzn", "json"],
        default="item",
        help="format solutions as a FlatZinc assignment stream (item/dzn) or as JSON",
    )
    parser.add_argument(
        "--output-objective",
        action="store_true",
        help="include the objective value (as _objective) in each solution for optimization problems",
    )
    parser.add_argument(
        "-t",
        "--time-limit",
        type=int,
        default=None,
        help="stop after this many milliseconds and report the best solution found so far",
    )
    parser.add_argument(
        "--last-conflict",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="branch first on the variable of the last refuted decision, as long as it is unbound "
        "(default: on with -f, off otherwise)",
    )
    parser.add_argument(
        "--restart",
        type=_restart_arg,
        default=None,
        metavar="POLICY[,SCALE[,BASE]]",
        help="restart after a number of failures (luby, geometric, linear, constant or none), e.g. luby,500 "
        "(default: luby,500 with -f, the model's restart annotation otherwise)",
    )
    parser.add_argument(
        "-f",
        "--free-search",
        action="store_true",
        help="ignore how the search annotations branch: lazy clause generation with the activities and the saved "
        "values (with --no-lcg: dom/wdeg) on the annotated variables, then on the others, with last-conflict and Luby "
        "restarts unless told otherwise",
    )
    parser.add_argument(
        "--lcg",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="learn a clause from each failure (lazy clause generation) and backjump (default: on with -f, off "
        "otherwise)",
    )
    parser.add_argument(
        "-r",
        "--random-seed",
        type=_seed_arg,
        default=None,
        help=f"the seed of the random choices of the search (indomain_random), from 0 to {RANDOM_SEED_MAX}",
    )
    # ignored, for the FlatZinc interface: NuCS uses one thread
    parser.add_argument("-p", "--parallel", type=int, default=None, help=argparse.SUPPRESS)
    return parser


def _seed_arg(text: str) -> int:
    """
    Converts the -r argument, so that a seed outside 0..RANDOM_SEED_MAX is a usage error: Numba takes the seed modulo
    2^32, and two seeds would give the same search.

    :param text: the argument
    :type text: str

    :return: the seed
    :rtype: int
    """
    try:
        seed = int(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"invalid seed {text!r}") from e
    if not 0 <= seed <= RANDOM_SEED_MAX:
        raise argparse.ArgumentTypeError(f"the seed {seed} is not between 0 and {RANDOM_SEED_MAX}")
    return seed


def _restart_arg(text: str) -> RestartPolicy:
    """
    Converts the --restart argument, so that a wrong one is reported as a usage error.

    :param text: the argument
    :type text: str

    :return: the restart policy
    :rtype: RestartPolicy
    """
    try:
        return parse_restart(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from e


def main(argv: list[str] | None = None) -> int:
    """
    Entry point for the ``fzn-nucs`` executable.

    :param argv: the command-line arguments, defaults to sys.argv
    :type argv: Optional[List[str]]

    :return: the process exit code
    :rtype: int
    """
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.register:
        try:
            target = register()
        except FznError as e:
            sys.stderr.write(f"fzn-nucs: {e}\n")
            return 1
        sys.stderr.write(f"fzn-nucs: registered NuCS as a MiniZinc solver at {target}\n")
        return 0
    if args.fzn is None:
        parser.error("a FlatZinc file is required (or use --register)")
    start_time = time.perf_counter()
    try:
        with open(args.fzn, "r") as f:
            text = f.read()
        lcg = uses_lcg(args.free_search, args.lcg)
        model = build_model(parse(text), lcg, args.free_search)
        run(
            model,
            sys.stdout,
            all_solutions=args.all_solutions,
            num_solutions=args.num_solutions,
            statistics=args.statistics,
            output_mode=args.output_mode,
            output_objective=args.output_objective,
            intermediate_solutions=args.intermediate_solutions,
            time_limit_ms=args.time_limit,
            stop_on_sigterm=True,
            last_conflict=args.last_conflict,
            free_search=args.free_search,
            restart=args.restart,
            lcg=lcg,
            random_seed=args.random_seed,
            start_time=start_time,
        )
    except FznError as e:
        sys.stderr.write(f"fzn-nucs: {e}\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
