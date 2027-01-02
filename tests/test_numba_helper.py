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
import os
import subprocess
import sys
from types import CodeType

import numpy as np
import pytest
from numba import int32, njit, types  # type: ignore
from numba.core.dispatcher import Dispatcher
from numpy.typing import NDArray

from nucs.numba_helper import (
    NUMBA_DISABLE_JIT,
    addresses_from_functions,
    function_at,
    njit_allocating,
    njit_no_refcount,
)
from nucs.propagators.propagators import COMPUTE_DOMAINS_FCTS
from nucs.solvers.backtrack import backtrack_solver
from nucs.solvers.backtrack.bc_algorithm import bc_algorithm
from nucs.solvers.lcg import lcg_solver
from nucs.solvers.lcg.lcg_algorithm import lcg_algorithm

# they make arrays in each call: the counts are a small part of their time
ALLOCATING_PROPAGATORS = ["bin_packing_load", "cumulative", "cumulative_energy", "cumulative_var", "disjunctive"]


class TestNumbaHelper:
    @pytest.mark.parametrize("value,disabled", [("0", False), ("1", True)])
    def test_numba_disable_jit_follows_numba(self, value: str, disabled: bool) -> None:
        # the flag is read at import, so a new interpreter; "0" once read as true and ran the no-JIT paths under the JIT
        result = subprocess.run(
            [sys.executable, "-c", "from nucs.numba_helper import NUMBA_DISABLE_JIT; print(NUMBA_DISABLE_JIT)"],
            capture_output=True,
            text=True,
            env={**os.environ, "NUMBA_DISABLE_JIT": value},
            check=True,
        )
        assert result.stdout.strip() == str(disabled)

    def test_function_at(self) -> None:
        # with the JIT, the functions are addresses; without it, they are the Python functions
        signature = int32(int32)
        functions = [njit(signature)(function) for function in (lambda x: x + 1, lambda x: x * 10)]
        function_type = types.FunctionType(signature)
        table = addresses_from_functions(functions, signature)

        @njit
        def call(table: NDArray, idx: int, x: int) -> int:
            return function_at(table, idx, function_type)(np.int32(x))

        assert [call(table, 0, 3), call(table, 1, 3)] == [4, 30]

    @pytest.mark.skipif(bool(NUMBA_DISABLE_JIT), reason="without the JIT, the functions are not compiled")
    def test_addresses_from_functions_refuses_a_python_function(self) -> None:
        # its address would be 0, and the call would crash
        with pytest.raises(TypeError, match="is not a function compiled with njit"):
            addresses_from_functions([lambda x: x], int32(int32))


@pytest.mark.skipif(bool(NUMBA_DISABLE_JIT), reason="inspects the options of the compiled functions")
class TestNoRefcount:
    @pytest.mark.parametrize(
        "function",
        [backtrack_solver.run_search_loop, bc_algorithm, lcg_solver.run_search_loop, lcg_algorithm]
        + [f for f in dict.fromkeys(COMPUTE_DOMAINS_FCTS) if f.__module__.startswith("nucs.")],
        ids=lambda function: f"{function.__module__.split('.')[-1]}.{function.__name__}",
    )
    def test_the_search_does_not_count_the_references(self, function: Dispatcher) -> None:
        """
        A function without NRT calls only functions that are inlined or that say if they have NRT.

        A callee with no option gets the one of the first function that called it, and the cache keeps it: the counts can
        then come back in the search, and only its speed shows it.
        """
        if function.py_func.__name__.removeprefix("compute_domains_") in ALLOCATING_PROPAGATORS:
            assert "_nrt" not in function.targetoptions
            return
        assert function.targetoptions.get("_nrt") is False
        assert unmarked_callees(function) == []

    def test_unmarked_callees_finds_a_callee_through_an_inlined_one(self) -> None:
        assert unmarked_callees(calls_inlined) == ["unmarked"]

    def test_a_function_without_nrt_can_call_one_that_allocates(self) -> None:
        values = np.array([5, 2, 9], dtype=np.int32)
        sort_values(values)
        assert values.tolist() == [2, 5, 9]


def unmarked_callees(function: Dispatcher) -> list[str]:
    """
    Returns the names of the functions that a compiled function calls, directly or through inlined ones, that are not
    inlined and do not say if they have NRT.

    :param function: the compiled function
    :type function: Dispatcher

    :return: the names of the functions
    :rtype: list[str]
    """
    unmarked, seen, todo = [], {function}, [function]
    while todo:
        caller = todo.pop()
        for name in global_names(caller.py_func.__code__):
            callee = caller.py_func.__globals__.get(name)
            if not isinstance(callee, Dispatcher) or callee in seen:
                continue
            seen.add(callee)
            if callee.targetoptions.get("inline") == "always":
                todo.append(callee)
            elif "_nrt" not in callee.targetoptions:
                unmarked.append(name)
            elif not callee.targetoptions["_nrt"]:
                todo.append(callee)
    return unmarked


def global_names(code: CodeType) -> set[str]:
    """
    Returns the names of the globals and of the attributes that a function uses, with those of its inner functions.

    :param code: the code of the function
    :type code: CodeType

    :return: the names
    :rtype: set[str]
    """
    names = set(code.co_names)
    for constant in code.co_consts:
        if isinstance(constant, CodeType):
            names |= global_names(constant)
    return names


@njit
def unmarked(x: int) -> int:
    return x + 1


@njit(inline="always")
def inlined(x: int) -> int:
    return unmarked(x)


@njit_no_refcount
def calls_inlined(x: int) -> int:
    return inlined(x)


@njit_allocating
def sort_with_a_copy(values: NDArray) -> None:
    values[:] = np.sort(values)


@njit_no_refcount
def sort_values(values: NDArray) -> None:
    sort_with_a_copy(values)
