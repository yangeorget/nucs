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
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from numba import njit, types  # type: ignore
from numba.core import cgutils, config
from numba.experimental.function_type import _get_jit_address
from numba.extending import intrinsic
from numpy.typing import NDArray

if TYPE_CHECKING:
    from numba.core.dispatcher import Dispatcher

# Numba's parse of the setting: the raw variable "0" would read as true
NUMBA_DISABLE_JIT = bool(config.DISABLE_JIT)  # type: ignore[attr-defined]  # set dynamically by Numba


def njit_no_refcount[F: Callable[..., Any]](function: F) -> "Dispatcher[F]":
    """
    Compiles a function without the runtime of Numba that counts the references to the arrays (NRT).

    It is for the functions that the search calls and that are not inlined. Such a function cannot make an array. It can
    call only functions that are inlined, or that also have this decorator (design/compilation.md, "The two rules").

    :param function: the Python function
    :type function: Callable

    :return: the compiled function
    :rtype: Dispatcher
    """
    return njit(cache=True, _nrt=False)(function)  # type: ignore[call-overload, no-any-return]


def njit_allocating[F: Callable[..., Any]](function: F) -> "Dispatcher[F]":
    """
    Compiles a function that makes arrays, and that a function without NRT calls (see :func:`njit_no_refcount`).

    Without an option of its own, a function gets the one of the first function that calls it, and does not compile.

    :param function: the Python function
    :type function: Callable

    :return: the compiled function
    :rtype: Dispatcher
    """
    return njit(cache=True, _nrt=True)(function)  # type: ignore[call-overload, no-any-return]


@intrinsic
def function_ptr_from_address(typingctx, func_type_ref: types.FunctionType, addr: int):  # type: ignore
    """
    Recovers a function from FunctionType and the address that _jit_address gives.
    """
    func_type = func_type_ref.instance_type  # type: ignore[attr-defined]

    def codegen(context, builder, sig, args):  # type: ignore
        sfunc = cgutils.create_struct_proxy(func_type)(context, builder)
        # not c_addr: that one is the address of a C wrapper, which prints an exception and returns 0
        sfunc.jit_addr = builder.inttoptr(args[1], context.get_value_type(types.voidptr))
        return sfunc._getvalue()

    return func_type(func_type_ref, addr), codegen


def addresses_from_functions(
    functions: Sequence[Callable], signature: Any, used: NDArray | None = None, filler_index: int | None = None
) -> Any:
    """
    Returns the compiled addresses of the functions, or the list of the functions without the JIT.

    :func:`function_at` reads the result. When a function raises an exception, its caller raises it too, as between two
    compiled functions (design/compilation.md, "Functions are values").

    Resolving an address compiles the code, which costs: with used, only these indices are resolved, and the others get
    the address of the filler function, which is never called.

    :param functions: the functions
    :type functions: Sequence[Callable]
    :param signature: the Numba signature of the functions
    :type signature: Any
    :param used: the indices of the functions to resolve, all of them if None
    :type used: Optional[NDArray]
    :param filler_index: the index of the function whose address fills the unresolved slots,
                         if None all the functions are resolved
    :type filler_index: Optional[int]

    :return: the addresses, or the functions without the JIT
    :rtype: Union[NDArray, list[Callable]]

    :raises TypeError: if a function to resolve is not compiled with njit
    """
    if NUMBA_DISABLE_JIT:
        return list(functions)
    if used is None or filler_index is None:
        return np.array([_jit_address(function, signature) for function in functions], dtype=np.uint64)
    addresses = np.full(len(functions), _jit_address(functions[filler_index], signature), dtype=np.uint64)
    for index in used:
        addresses[index] = _jit_address(functions[index], signature)
    return addresses


def _jit_address(function: Callable, signature: Any) -> int:
    """
    Returns the address of a compiled function that follows the calling convention of Numba.

    Until 21.1.0, the tables had the addresses of C wrappers, as int64. They are uint64 now, so that Numba compiles again
    each caller that an older version left in its cache: with an address of the other convention, it would crash.

    :param function: the function
    :type function: Callable
    :param signature: the Numba signature of the function
    :type signature: Any

    :return: the address
    :rtype: int

    :raises TypeError: if the function is not compiled with njit
    """
    address = _get_jit_address(function, signature)
    if address == 0:
        raise TypeError(f"{function} is not a function compiled with njit")
    return address


@njit(cache=True, inline="always")
def _function_at_address(addresses: NDArray, idx: int, function_type: Any) -> Any:
    """
    Returns the function whose compiled address is in a cell.

    :param addresses: the addresses of the functions
    :type addresses: NDArray
    :param idx: the index of the function
    :type idx: int
    :param function_type: the Numba type of the function
    :type function_type: types.FunctionType

    :return: the function
    :rtype: Callable
    """
    return function_ptr_from_address(function_type, addresses[idx])  # type: ignore[call-arg, arg-type]


def _function_in_list(functions: Any, idx: int, function_type: Any) -> Any:
    """
    Returns a function of a list, without the JIT.

    :param functions: the Python functions
    :type functions: list[Callable]
    :param idx: the index of the function
    :type idx: int
    :param function_type: the Numba type of the function, unused
    :type function_type: types.FunctionType

    :return: the function
    :rtype: Callable
    """
    return functions[idx]


# Reads the result of addresses_from_functions. An array of addresses, not a typed list of functions: a typed list needs
# the runtime that counts the references. Inlined, so it adds no cache load.
function_at = _function_in_list if NUMBA_DISABLE_JIT else _function_at_address
