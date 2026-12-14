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
from collections.abc import Sequence

import numpy as np
from numba import njit  # type: ignore
from numpy.typing import NDArray

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN, EVENT_MASK_MIN_MAX, PROP_CONSISTENCY, PROP_INCONSISTENCY
from nucs.propagators.explanations import explain_naive, write_literal

# Budgets bounding the exact subset-sum reasoning so a single call stays cheap on large instances; beyond
# them the propagator falls back to the (always sound) load bounds and O(1) item rules.
SUBSET_SUM_CAP = 4096  # maximum total candidate weight for which the reachability array is built
ITEM_SUBSET_CAP = 48  # maximum number of candidates for which per-item no-sum pruning is run

# The status of an item for one bin, in the explanation.
ITEM_IN = 0  # the item is fixed to the bin
ITEM_OUT = 1  # a bound of the item excludes the bin
ITEM_CANDIDATE = 2  # the item can be in the bin or not

# What the explanation asks one bin to prove.
BIN_QUERY_FAIL = 0  # the bin has no valid load
BIN_QUERY_LOAD_MIN = 1  # the load is at least the bound
BIN_QUERY_LOAD_MAX = 2  # the load is at most the bound
BIN_QUERY_EXCLUDE = 3  # the item t is not in the bin
BIN_QUERY_FORCE = 4  # the item t is in the bin

NEED_NONE = 1 << 40  # no bound needed, in the table of the bounds that the explanation needs

# The explanation of one bin builds the subset sums up to item_nb + 3 times, in O(item_nb * W) each, and a literal can
# ask each bin: above this bound on bin_nb * (item_nb + 3) * item_nb * (W + 1), the explanation is the naive one.
EXPLAIN_WORK_CAP = 1 << 18


def _table_shape(parameters: Sequence[int]) -> tuple[int, int]:
    """
    Returns the (rows, columns) of the suffix reachability table this propagator can need.

    Both dimensions are already bounded by the caps the exact reasoning runs under, and the column count is
    bounded again by the weights actually posted, so a small instance reserves a small table.

    :param parameters: the bin offset followed by the item weights
    :type parameters: Sequence[int]

    :return: the number of rows and columns
    :rtype: tuple[int, int]
    """
    item_nb = len(parameters) - 1
    total_cap = min(sum(int(w) for w in parameters[1:]), SUBSET_SUM_CAP)
    return min(item_nb, ITEM_SUBSET_CAP) + 2, total_cap + 1


def get_state_bin_packing_load(n: int, parameters: Sequence[int]) -> tuple[int, int]:
    """
    Returns the size of this propagator's state block: the suffix reachability table the item rule needs.

    The item rule asks, for each candidate in turn, whether the *other* candidates can still fill the bin,
    and was answering it by rebuilding the whole subset-sum without that candidate -- O(nc^2 * total) for a
    bin, and on the model in datasets/fzn 1.67 billion inner iterations. Reachability without candidate t is
    the subsets of those before t combined with the subsets of those after it, so one pass from the right
    records every suffix and one running prefix covers the rest: O(nc * total) for the whole rule.

    The table is an untrailed hint, rebuilt from the domains on every call; it is state only in the sense
    that the memory persists. At the caps the exact reasoning runs under it is at most (48 + 2) * 4097
    cells, and usually far less, since the column count follows the weights actually posted.

    :param n: the number of variables, the loads followed by the items
    :type n: int
    :param parameters: the bin offset followed by the item weights
    :type parameters: Sequence[int]

    :return: (trailed_nb, hint_nb)
    :rtype: tuple[int, int]
    """
    rows, cols = _table_shape(parameters)
    return 0, rows * cols


def get_complexity_bin_packing_load(n: int, parameters: NDArray) -> int:
    """
    Returns the time complexity of the propagator as an int.

    :param n: the number of variables (loads and bins)
    :type n: int
    :param parameters: the bin offset followed by the item weights
    :type parameters: NDArray

    :return: an int
    :rtype: int
    """
    item_nb = len(parameters) - 1
    bin_nb = n - item_nb
    return item_nb * item_nb * bin_nb


@njit(cache=True)
def get_triggers_bin_packing_load(n: int, variable: int, parameters: NDArray) -> int:
    """
    Wakes on every bound change: bin bounds define the required/possible load and load bounds drive the
    reverse pruning of the bins.

    :param n: the number of variables
    :type n: int
    :param variable: the variable index, unused here
    :type variable: int
    :param parameters: the parameters, unused here
    :type parameters: NDArray

    :return: an event mask
    :rtype: int
    """
    return EVENT_MASK_MIN_MAX


@njit(cache=True)
def _reach(weights: NDArray, count: int, skip: int, total: int) -> NDArray:
    """
    Builds the subset-sum reachability of ``weights[0:count]`` (optionally skipping index ``skip``).

    ``result[s]`` is 1 iff some subset of the selected weights sums to ``s``.

    :param weights: the candidate weights
    :type weights: NDArray
    :param count: the number of candidates to consider
    :type count: int
    :param skip: an index to exclude, or -1 to include them all
    :type skip: int
    :param total: the sum of the selected weights (the size of the reachability array minus one)
    :type total: int

    :return: the reachability array of length total + 1
    :rtype: NDArray
    """
    reach = np.zeros(total + 1, dtype=np.uint8)
    reach[0] = 1
    for t in range(count):
        if t == skip:
            continue
        w = weights[t]
        for s in range(total, w - 1, -1):
            if reach[s - w]:
                reach[s] = 1
    return reach


@njit(cache=True)
def _any_split(prefix: NDArray, counts: NDArray, lo: int, hi: int, total: int, without_total: int) -> bool:
    """
    Returns whether some subset of the candidates other than one reaches a sum in ``[lo, hi]``.

    Those subsets are exactly a subset of the candidates before it plus one of those after, so the question
    is whether any reachable prefix sum ``a`` leaves ``[lo - a, hi - a]`` reachable in the suffix. ``counts``
    is the suffix's running count, which makes each of those tests a subtraction.

    :param prefix: reachability of the candidates before the excluded one, as 0/1 by sum
    :type prefix: NDArray
    :param counts: how many suffix sums are reachable up to and including each index
    :type counts: NDArray
    :param lo: the lowest sum that would do
    :type lo: int
    :param hi: the highest sum that would do
    :type hi: int
    :param total: the largest sum either side is indexed by
    :type total: int
    :param without_total: the largest sum reachable without the excluded candidate
    :type without_total: int

    :return: whether the two sides together reach the window
    :rtype: bool
    """
    if hi < 0 or lo > without_total:
        return False
    for a in range(min(total, without_total) + 1):
        if prefix[a]:
            b_lo = max(lo - a, 0)
            b_hi = min(hi - a, without_total)
            if b_lo > b_hi:
                continue
            if counts[b_hi] - (counts[b_lo - 1] if b_lo > 0 else 0) > 0:
                return True
    return False


@njit(cache=True)
def compute_domains_bin_packing_load(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements the bin_packing_load constraint: each item i (with non-negative weight w[i]) is placed in bin
    bin[i], and load[j] equals the sum of the weights of the items placed in bin j.

    The first ``bin_nb`` domains are the loads, the remaining ``item_nb`` domains are the bins; parameters[0]
    is the bin offset (the value of bin[i] denoting the first load) and parameters[1:] are the item weights.

    Filtering (weights are non-negative, per the MiniZinc contract), in one pass: a later rule can make an earlier
    rule prune again, thus the propagator is registered as not idempotent:

    - each bin[i] is a bin: between the offset and the offset + bin_nb - 1;
    - each load[j] is bounded below by its required load (items fixed to j) and above by its possible load;
    - when the candidate weights are small enough, exact subset-sum reasoning (Shaw's no-sum, but complete)
      tightens load[j] to a value its candidates can actually reach, prunes a candidate from a bin when the
      remaining items cannot complete a valid load, and forces a candidate into a bin when nothing else can;
    - otherwise the cheap O(1) overflow / forced rules are used.

    :param domains: the domains of the loads then the bins
    :type domains: NDArray
    :param parameters: the bin offset then the item weights
    :type parameters: NDArray
    :param prop_state: this propagator's state block (unused)
    :type prop_state: NDArray

    :return: the status of the propagation (consistency or inconsistency) as an int
    :rtype: int
    """
    bin_low = parameters[0]
    item_nb = len(parameters) - 1
    bin_nb = domains.shape[0] - item_nb
    cand_idx = np.empty(item_nb, dtype=np.int64)
    cand_w = np.empty(item_nb, dtype=np.int64)
    cols_cap = len(prop_state) // (min(item_nb, ITEM_SUBSET_CAP) + 2)
    suffix = prop_state
    prefix = np.empty(cols_cap, dtype=np.int32)
    counts = np.empty(cols_cap, dtype=np.int32)
    bin_high = bin_low + bin_nb - 1
    # each item is in a bin, as in the decomposition of MiniZinc: an item on a value that is not a bin was in no load.
    # The first call, in the fixpoint at the root, sets these bounds; explain_bin_packing_load gives no row for a bound
    # that only puts an item in the bins.
    for i in range(item_nb):
        item = domains[bin_nb + i]
        item[DOMAIN_MIN] = max(item[DOMAIN_MIN], bin_low)
        item[DOMAIN_MAX] = min(item[DOMAIN_MAX], bin_high)
        if item[DOMAIN_MIN] > item[DOMAIN_MAX]:
            return PROP_INCONSISTENCY
    for j in range(bin_nb):
        v = bin_low + j
        required = 0
        total = 0  # sum of the candidate weights
        nc = 0
        for i in range(item_nb):
            item = domains[bin_nb + i]
            if item[DOMAIN_MIN] <= v <= item[DOMAIN_MAX]:
                w = parameters[1 + i]
                if item[DOMAIN_MIN] == item[DOMAIN_MAX]:
                    required += w
                else:
                    cand_idx[nc] = i
                    cand_w[nc] = w
                    total += w
                    nc += 1
        load = domains[j]
        # load bounds: required <= load[j] <= required + (all candidates)
        load[DOMAIN_MIN] = max(load[DOMAIN_MIN], required)
        load[DOMAIN_MAX] = min(load[DOMAIN_MAX], required + total)
        if load[DOMAIN_MIN] > load[DOMAIN_MAX]:
            return PROP_INCONSISTENCY
        if nc == 0:
            continue  # the load is fully determined by the fixed items
        if total <= SUBSET_SUM_CAP:
            reach = _reach(cand_w, nc, -1, total)
            lo = load[DOMAIN_MIN] - required
            hi = load[DOMAIN_MAX] - required
            # tighten the load to the sub-range its candidates can actually sum to
            min_c = -1
            for s in range(lo, hi + 1):
                if reach[s]:
                    min_c = s
                    break
            if min_c < 0:
                return PROP_INCONSISTENCY
            max_c = -1
            for s in range(hi, lo - 1, -1):
                if reach[s]:
                    max_c = s
                    break
            load[DOMAIN_MIN] = max(load[DOMAIN_MIN], required + min_c)
            load[DOMAIN_MAX] = min(load[DOMAIN_MAX], required + max_c)
            lo = load[DOMAIN_MIN] - required
            hi = load[DOMAIN_MAX] - required
            if nc <= ITEM_SUBSET_CAP:
                # reachability without candidate t is the subsets before t combined with those after it.
                # suf[t] holds the subsets of candidates t..nc-1, built once from the right; prefix holds
                # the subsets of 0..t-1, carried forward as the loop advances. Between them every "without
                # t" question is answered without rebuilding anything.
                cols = total + 1
                for sm in range(cols):
                    suffix[nc * cols + sm] = 0
                suffix[nc * cols] = 1
                for t in range(nc - 1, -1, -1):
                    w = cand_w[t]
                    src = (t + 1) * cols
                    dst = t * cols
                    for sm in range(cols):
                        suffix[dst + sm] = suffix[src + sm]
                    for sm in range(total, w - 1, -1):
                        if suffix[src + sm - w]:
                            suffix[dst + sm] = 1
                for sm in range(cols):
                    prefix[sm] = 0
                prefix[0] = 1
                for t in range(nc):
                    item = domains[bin_nb + cand_idx[t]]
                    w = cand_w[t]
                    if item[DOMAIN_MIN] != item[DOMAIN_MAX]:  # not already committed by an earlier rule
                        # running count of the suffix, so "does it reach anything in [a, b]" is O(1)
                        src = (t + 1) * cols
                        running = 0
                        for sm in range(cols):
                            running += suffix[src + sm]
                            counts[sm] = running
                        without_total = total - w
                        # can the item still be in bin j? the others must fill [lo - w, hi - w]
                        if not _any_split(prefix, counts, lo - w, hi - w, total, without_total):
                            if item[DOMAIN_MIN] == v:
                                item[DOMAIN_MIN] += 1
                            elif item[DOMAIN_MAX] == v:
                                item[DOMAIN_MAX] -= 1
                            if item[DOMAIN_MIN] > item[DOMAIN_MAX]:
                                return PROP_INCONSISTENCY
                        # can the item still be out of bin j? the others alone must fill [lo, hi]
                        elif not _any_split(prefix, counts, lo, hi, total, without_total):
                            item[DOMAIN_MIN] = v
                            item[DOMAIN_MAX] = v
                    for sm in range(total, w - 1, -1):  # advance the prefix past candidate t
                        if prefix[sm - w]:
                            prefix[sm] = 1
        else:
            # large candidate weight: fall back to the cheap sound rules
            for t in range(nc):
                item = domains[bin_nb + cand_idx[t]]
                if item[DOMAIN_MIN] == item[DOMAIN_MAX]:
                    continue
                w = cand_w[t]
                if required + w > load[DOMAIN_MAX]:  # the item cannot fit in bin j
                    if item[DOMAIN_MIN] == v:
                        item[DOMAIN_MIN] += 1
                    elif item[DOMAIN_MAX] == v:
                        item[DOMAIN_MAX] -= 1
                    if item[DOMAIN_MIN] > item[DOMAIN_MAX]:
                        return PROP_INCONSISTENCY
                elif required + total - w < load[DOMAIN_MIN]:  # nothing else can fill bin j
                    item[DOMAIN_MIN] = v
                    item[DOMAIN_MAX] = v
    # total-weight channeling: each item is in a bin, so the loads sum to the total weight
    weight_sum = 0
    for i in range(item_nb):
        weight_sum += parameters[1 + i]
    load_min_sum = 0
    load_max_sum = 0
    for j in range(bin_nb):
        load_min_sum += domains[j][DOMAIN_MIN]
        load_max_sum += domains[j][DOMAIN_MAX]
    for j in range(bin_nb):
        load = domains[j]
        new_min = weight_sum - (load_max_sum - load[DOMAIN_MAX])
        new_max = weight_sum - (load_min_sum - load[DOMAIN_MIN])
        load[DOMAIN_MIN] = max(load[DOMAIN_MIN], new_min)
        load[DOMAIN_MAX] = min(load[DOMAIN_MAX], new_max)
        if load[DOMAIN_MIN] > load[DOMAIN_MAX]:
            return PROP_INCONSISTENCY
    return PROP_CONSISTENCY


@njit(cache=True, inline="always")
def item_status(domains: NDArray, bin_nb: int, i: int, v: int) -> int:
    """
    Returns the status of an item for the bin with the value v.

    :param domains: the bounds that the call read
    :type domains: NDArray
    :param bin_nb: the number of bins
    :type bin_nb: int
    :param i: the item
    :type i: int
    :param v: the value of the bin
    :type v: int

    :return: ITEM_IN, ITEM_OUT or ITEM_CANDIDATE
    :rtype: int
    """
    if domains[bin_nb + i, DOMAIN_MIN] > v or domains[bin_nb + i, DOMAIN_MAX] < v:
        return ITEM_OUT
    if domains[bin_nb + i, DOMAIN_MIN] == domains[bin_nb + i, DOMAIN_MAX]:
        return ITEM_IN
    return ITEM_CANDIDATE


@njit(cache=True, inline="always")
def set_bin_statuses(domains: NDArray, parameters: NDArray, j: int, status: NDArray) -> None:
    """
    Writes the status of each item for the bin j.

    :param domains: the bounds that the call read
    :type domains: NDArray
    :param parameters: the bin offset then the item weights
    :type parameters: NDArray
    :param j: the bin
    :type j: int
    :param status: one cell for each item, which gets its status
    :type status: NDArray
    """
    item_nb = len(status)
    bin_nb = len(domains) - item_nb
    v = parameters[0] + j
    for k in range(item_nb):
        status[k] = item_status(domains, bin_nb, k, v)


@njit(cache=True, inline="always")
def bin_sums(parameters: NDArray, status: NDArray, t: int) -> tuple[int, int]:
    """
    Returns the weight of the items in a bin, and the weight of its candidates other than t.

    :param parameters: the bin offset then the item weights
    :type parameters: NDArray
    :param status: the status of each item for the bin
    :type status: NDArray
    :param t: an item to leave out of the candidates, -1 for none
    :type t: int

    :return: the weight of the items in the bin, and the weight of the candidates other than t
    :rtype: tuple[int, int]
    """
    required = 0
    total = 0
    for k in range(len(status)):
        if status[k] == ITEM_IN:
            required += parameters[1 + k]
        elif status[k] == ITEM_CANDIDATE and k != t:
            total += parameters[1 + k]
    return required, total


@njit(cache=True, inline="always")
def fill_reach(parameters: NDArray, status: NDArray, t: int, total: int, reach: NDArray) -> None:
    """
    Marks in reach the sums of the subsets of the candidates other than t.

    :param parameters: the bin offset then the item weights
    :type parameters: NDArray
    :param status: the status of each item for the bin
    :type status: NDArray
    :param t: an item to leave out of the candidates, -1 for none
    :type t: int
    :param total: the weight of the candidates other than t
    :type total: int
    :param reach: at least total + 1 cells, which get 1 for each sum of a subset and 0 for the others
    :type reach: NDArray
    """
    reach[: total + 1] = 0
    reach[0] = 1
    for k in range(len(status)):
        if status[k] == ITEM_CANDIDATE and k != t:
            w = parameters[1 + k]
            for sm in range(total, w - 1, -1):
                if reach[sm - w]:
                    reach[sm] = 1


@njit(cache=True, inline="always")
def bin_proves(
    parameters: NDArray, status: NDArray, load_lo: int, load_hi: int, query: int, t: int, bound: int, reach: NDArray
) -> bool:
    """
    Returns whether one bin proves a query by exact subset-sum reasoning: no sum of the candidates other than t
    gives a load in the window of the query.

    :param parameters: the bin offset then the item weights
    :type parameters: NDArray
    :param status: the status of each item for the bin
    :type status: NDArray
    :param load_lo: the lower bound of the load
    :type load_lo: int
    :param load_hi: the upper bound of the load
    :type load_hi: int
    :param query: one of the BIN_QUERY_* constants
    :type query: int
    :param t: the item of BIN_QUERY_EXCLUDE and BIN_QUERY_FORCE, -1 for the others
    :type t: int
    :param bound: the bound of BIN_QUERY_LOAD_MIN and BIN_QUERY_LOAD_MAX
    :type bound: int
    :param reach: at least the total weight + 1 cells of scratch
    :type reach: NDArray

    :return: True when the query holds
    :rtype: bool
    """
    required, total = bin_sums(parameters, status, t)
    lo = load_lo - required
    hi = load_hi - required
    if query == BIN_QUERY_LOAD_MIN:
        hi = bound - 1 - required
    elif query == BIN_QUERY_LOAD_MAX:
        lo = bound + 1 - required
    elif query == BIN_QUERY_EXCLUDE:
        lo -= parameters[1 + t]
        hi -= parameters[1 + t]
    lo = max(lo, 0)
    hi = min(hi, total)
    if lo > hi:
        return True
    fill_reach(parameters, status, t, total, reach)
    for sm in range(lo, hi + 1):
        if reach[sm]:
            return False
    return True


@njit(cache=True, inline="always")
def need_bound(need: NDArray, var: int, side: int, value: int) -> None:
    """
    Records that the explanation needs [var >= value] or [var <= value], and keeps the stronger of two bounds of the
    same side.

    :param need: the bounds that the explanation needs, one row for each variable
    :type need: NDArray
    :param var: the variable
    :type var: int
    :param side: DOMAIN_MIN for [var >= value], DOMAIN_MAX for [var <= value]
    :type side: int
    :param value: the value of the bound
    :type value: int
    """
    if side == DOMAIN_MIN:
        need[var, DOMAIN_MIN] = max(need[var, DOMAIN_MIN], value)
    else:
        need[var, DOMAIN_MAX] = min(need[var, DOMAIN_MAX], value)


@njit(cache=True, inline="always")
def explain_bin(
    domains: NDArray,
    parameters: NDArray,
    weight_sum: int,
    j: int,
    query: int,
    t: int,
    bound: int,
    status: NDArray,
    reach: NDArray,
    need: NDArray,
) -> bool:
    """
    Explains a query by the bin j alone, when it proves the query from the bounds that the call read.

    The explanation starts from the bounds of the load and from the status of each item, then removes each of them
    that the bin does not need: a bound of the load becomes 0 or the total weight, which the constraint implies, and
    an item in or out becomes a candidate. An item in needs its two bounds, an item out the bound that excludes the
    bin, as weak as it can be.

    :param domains: the bounds that the call read
    :type domains: NDArray
    :param parameters: the bin offset then the item weights
    :type parameters: NDArray
    :param weight_sum: the total weight of the items
    :type weight_sum: int
    :param j: the bin
    :type j: int
    :param query: one of the BIN_QUERY_* constants
    :type query: int
    :param t: the item of BIN_QUERY_EXCLUDE and BIN_QUERY_FORCE, a candidate of the bin, -1 for the others
    :type t: int
    :param bound: the bound of BIN_QUERY_LOAD_MIN and BIN_QUERY_LOAD_MAX
    :type bound: int
    :param status: one cell for each item, of scratch
    :type status: NDArray
    :param reach: at least the total weight + 1 cells of scratch
    :type reach: NDArray
    :param need: the bounds that the explanation needs, which get those of the bin
    :type need: NDArray

    :return: False when the bin alone does not prove the query, and need is then unchanged
    :rtype: bool
    """
    item_nb = len(status)
    bin_nb = len(domains) - item_nb
    v = parameters[0] + j
    set_bin_statuses(domains, parameters, j, status)
    load_lo = max(domains[j, DOMAIN_MIN], 0)  # a load is a sum of non-negative weights
    load_hi = min(domains[j, DOMAIN_MAX], weight_sum)
    # the step -1 checks the bounds that the call read, the steps 0 and 1 relax the bounds of the load, and the step
    # 2 + k relaxes the item k; one call of bin_proves keeps the code that Numba inlines small
    for step in range(-1, item_nb + 2):
        try_lo = load_lo
        try_hi = load_hi
        k = step - 2
        kept = ITEM_CANDIDATE
        if step == 0:
            if load_lo == 0:
                continue
            try_lo = 0
        elif step == 1:
            if load_hi == weight_sum:
                continue
            try_hi = weight_sum
        elif step >= 2:
            if k == t or status[k] == ITEM_CANDIDATE:
                continue
            kept = status[k]
            status[k] = ITEM_CANDIDATE
        if bin_proves(parameters, status, try_lo, try_hi, query, t, bound, reach):
            load_lo = try_lo
            load_hi = try_hi
        elif step == -1:
            return False
        elif step >= 2:
            status[k] = kept
    if load_lo > 0:
        need_bound(need, j, DOMAIN_MIN, load_lo)
    if load_hi < weight_sum:
        need_bound(need, j, DOMAIN_MAX, load_hi)
    for k in range(item_nb):
        if k != t:
            if status[k] == ITEM_IN:
                need_bound(need, bin_nb + k, DOMAIN_MIN, v)
                need_bound(need, bin_nb + k, DOMAIN_MAX, v)
            elif status[k] == ITEM_OUT:
                if domains[bin_nb + k, DOMAIN_MIN] > v:
                    need_bound(need, bin_nb + k, DOMAIN_MIN, v + 1)
                else:
                    need_bound(need, bin_nb + k, DOMAIN_MAX, v - 1)
    return True


@njit(cache=True, inline="always")
def bin_load_bounds(
    domains: NDArray, parameters: NDArray, weight_sum: int, k: int, status: NDArray, reach: NDArray
) -> tuple[int, int]:
    """
    Returns the smallest and the largest load of the bin k that the bin alone proves: the loads, within the bounds of
    the load, that the items in the bin and a subset of its candidates give.

    :param domains: the bounds that the call read
    :type domains: NDArray
    :param parameters: the bin offset then the item weights
    :type parameters: NDArray
    :param weight_sum: the total weight of the items
    :type weight_sum: int
    :param k: the bin
    :type k: int
    :param status: one cell for each item, of scratch
    :type status: NDArray
    :param reach: at least the total weight + 1 cells of scratch
    :type reach: NDArray

    :return: the smallest and the largest load, with the smallest above the largest when the bin has no valid load
    :rtype: tuple[int, int]
    """
    set_bin_statuses(domains, parameters, k, status)
    required, total = bin_sums(parameters, status, -1)
    lo = max(max(domains[k, DOMAIN_MIN], 0) - required, 0)
    hi = min(min(domains[k, DOMAIN_MAX], weight_sum) - required, total)
    fill_reach(parameters, status, -1, total, reach)
    first = -1
    for sm in range(lo, hi + 1):
        if reach[sm]:
            first = sm
            break
    if first < 0:
        return 1, 0
    last = first
    for sm in range(hi, first, -1):
        if reach[sm]:
            last = sm
            break
    return required + first, required + last


@njit(cache=True, inline="always")
def explain_channeling(
    domains: NDArray,
    parameters: NDArray,
    weight_sum: int,
    j: int,
    side: int,
    value: int,
    load_bounds: NDArray,
    status: NDArray,
    reach: NDArray,
    need: NDArray,
) -> bool:
    """
    Explains a bound of the load j, or a failure (j = -1), by the total weight: when each item is in a bin, the loads
    add up to the total weight. The explanation needs the bounds of the items that keep them in the bins, and one
    bound of each other load: the bound that its bin alone proves (bin_load_bounds), with the explanation of that bin.
    The propagator also adds up the loads after each bin made them stronger.

    :param domains: the bounds that the call read
    :type domains: NDArray
    :param parameters: the bin offset then the item weights
    :type parameters: NDArray
    :param weight_sum: the total weight of the items
    :type weight_sum: int
    :param j: the load of the literal, -1 for a failure
    :type j: int
    :param side: DOMAIN_MIN for [load_j >= value], DOMAIN_MAX for [load_j <= value]
    :type side: int
    :param value: the value of the literal
    :type value: int
    :param load_bounds: one row for each bin, of scratch, which gets the loads that the bin alone proves
    :type load_bounds: NDArray
    :param status: one cell for each item, of scratch
    :type status: NDArray
    :param reach: at least the total weight + 1 cells of scratch
    :type reach: NDArray
    :param need: the bounds that the explanation needs, which get those of the total weight
    :type need: NDArray

    :return: False when the total weight does not prove the literal; need can then have changed
    :rtype: bool
    """
    item_nb = len(parameters) - 1
    bin_nb = len(domains) - item_nb
    bin_low = parameters[0]
    bin_high = bin_low + bin_nb - 1
    for i in range(item_nb):
        if domains[bin_nb + i, DOMAIN_MIN] < bin_low or domains[bin_nb + i, DOMAIN_MAX] > bin_high:
            return False
    min_sum = 0
    max_sum = 0
    for k in range(bin_nb):
        if k != j:
            load_min, load_max = bin_load_bounds(domains, parameters, weight_sum, k, status, reach)
            if load_min > load_max:
                return False
            load_bounds[k, DOMAIN_MIN] = load_min
            load_bounds[k, DOMAIN_MAX] = load_max
            min_sum += load_min
            max_sum += load_max
    if j < 0:
        if min_sum > weight_sum:
            load_side = DOMAIN_MIN
        elif max_sum < weight_sum:
            load_side = DOMAIN_MAX
        else:
            return False
    elif side == DOMAIN_MIN and weight_sum - max_sum >= value:
        load_side = DOMAIN_MAX
    elif side == DOMAIN_MAX and weight_sum - min_sum <= value:
        load_side = DOMAIN_MIN
    else:
        return False
    query = BIN_QUERY_LOAD_MIN if load_side == DOMAIN_MIN else BIN_QUERY_LOAD_MAX
    for k in range(bin_nb):
        if k != j:
            bound = load_bounds[k, load_side]
            implied = bound <= 0 if load_side == DOMAIN_MIN else bound >= weight_sum
            if not implied and not explain_bin(
                domains, parameters, weight_sum, k, query, -1, bound, status, reach, need
            ):
                return False
    for i in range(item_nb):
        need_bound(need, bin_nb + i, DOMAIN_MIN, bin_low)
        need_bound(need, bin_nb + i, DOMAIN_MAX, bin_high)
    return True


@njit(cache=True)
def explain_bin_packing_load(
    domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray
) -> int:
    """
    Explains a literal, or a failure, of the bin_packing_load constraint by one bin, or by the total weight
    (design/proposals/lcg.md, 5.3):

    - a bound of a load, or a failure: one bin that proves it by exact subset-sum reasoning (explain_bin), else the
      total weight of the items (explain_channeling);
    - [bin_i >= x]: one bin u >= x that the item must be in, else each bin from the lower bound of the item to x - 1,
      which the item cannot be in, and the lower bound of the item; [bin_i <= x] is the same on the other side;
    - each item is in a bin: a literal that only puts an item in the bins needs no reason, and an item with no bin fails
      by one of its bounds.

    Each bin proves its part from the bounds that the call read. The propagator also chains the bins in one call: a
    bin reads the items that an earlier bin fixed. A literal that only this chain gives gets the naive explanation.
    So does each literal when a weight is negative, which the subset sums do not allow, and when the work is above
    EXPLAIN_WORK_CAP, as the propagator uses its cheap rules above its own caps. The bounds go first into a table,
    which keeps for each variable and side the strongest bound that a part needs, thus the explanation has at most
    2 * n rows. The explanation allocates the table and the subset sums: the signature of the explain functions gives
    no state.

    :param domains: the bounds that the call read, the loads then the bins
    :type domains: NDArray
    :param parameters: the bin offset then the item weights
    :type parameters: NDArray
    :param var_idx: the variable of the literal, -1 for a failure
    :type var_idx: int
    :param side: DOMAIN_MIN for [x >= value], DOMAIN_MAX for [x <= value]
    :type side: int
    :param value: the value of the literal
    :type value: int
    :param out: the explanation
    :type out: NDArray

    :return: the number of rows written in out
    :rtype: int
    """
    n = len(domains)
    item_nb = len(parameters) - 1
    bin_nb = n - item_nb
    bin_low = parameters[0]
    bin_high = bin_low + bin_nb - 1
    # each item is in a bin: an item with no bin fails by one of its bounds, and a bound that puts an item in the bins
    # needs no reason
    if var_idx < 0:
        for i in range(item_nb):
            if domains[bin_nb + i, DOMAIN_MAX] < bin_low:
                return write_literal(out, 0, bin_nb + i, DOMAIN_MAX, bin_low - 1)
            if domains[bin_nb + i, DOMAIN_MIN] > bin_high:
                return write_literal(out, 0, bin_nb + i, DOMAIN_MIN, bin_high + 1)
    elif var_idx >= bin_nb and (value <= bin_low if side == DOMAIN_MIN else value >= bin_high):
        return 0
    weight_sum = 0
    for i in range(item_nb):
        if parameters[1 + i] < 0:
            return explain_naive(domains, parameters, var_idx, side, value, out)
        weight_sum += parameters[1 + i]
    if bin_nb * (item_nb + 3) * item_nb * (weight_sum + 1) > EXPLAIN_WORK_CAP:
        return explain_naive(domains, parameters, var_idx, side, value, out)
    cells = np.empty(weight_sum + 1 + item_nb + 2 * n + 2 * bin_nb, dtype=np.int64)
    reach = cells[: weight_sum + 1]
    status = cells[weight_sum + 1 : weight_sum + 1 + item_nb]
    need = cells[weight_sum + 1 + item_nb : weight_sum + 1 + item_nb + 2 * n].reshape((n, 2))
    load_bounds = cells[weight_sum + 1 + item_nb + 2 * n :].reshape((bin_nb, 2))
    need[:, DOMAIN_MIN] = -NEED_NONE
    need[:, DOMAIN_MAX] = NEED_NONE
    # the parts read the items in the bins, as the propagator does; the rows below skip the bounds that only put an
    # item in the bins, so each row is true in the bounds that the call read
    inside = domains.copy()
    for i in range(item_nb):
        inside[bin_nb + i, DOMAIN_MIN] = max(inside[bin_nb + i, DOMAIN_MIN], bin_low)
        inside[bin_nb + i, DOMAIN_MAX] = min(inside[bin_nb + i, DOMAIN_MAX], bin_high)
    found = False
    if var_idx < 0:
        for j in range(bin_nb):
            if explain_bin(inside, parameters, weight_sum, j, BIN_QUERY_FAIL, -1, 0, status, reach, need):
                found = True
                break
        if not found:
            found = explain_channeling(
                inside, parameters, weight_sum, -1, side, value, load_bounds, status, reach, need
            )
    elif var_idx < bin_nb:
        query = BIN_QUERY_LOAD_MIN if side == DOMAIN_MIN else BIN_QUERY_LOAD_MAX
        found = explain_bin(inside, parameters, weight_sum, var_idx, query, -1, value, status, reach, need)
        if not found:
            found = explain_channeling(
                inside, parameters, weight_sum, var_idx, side, value, load_bounds, status, reach, need
            )
    else:
        i = var_idx - bin_nb
        item_min = inside[var_idx, DOMAIN_MIN]
        item_max = inside[var_idx, DOMAIN_MAX]
        # the bins that would give the literal if the item had to be in one of them
        if side == DOMAIN_MIN:
            force_lo = max(value, bin_low)
            force_hi = min(item_max, bin_high)
        else:
            force_lo = max(item_min, bin_low)
            force_hi = min(value, bin_high)
        for u in range(force_lo, force_hi + 1):
            if explain_bin(inside, parameters, weight_sum, u - bin_low, BIN_QUERY_FORCE, i, 0, status, reach, need):
                found = True
                break
        if not found:
            # the bins between the bound of the item and the literal, which the item cannot be in
            if side == DOMAIN_MIN:
                exclude_lo = item_min
                exclude_hi = value - 1
            else:
                exclude_lo = value + 1
                exclude_hi = item_max
            found = bin_low <= exclude_lo and exclude_hi <= bin_high
            v = exclude_lo
            while found and v <= exclude_hi:
                found = explain_bin(
                    inside, parameters, weight_sum, v - bin_low, BIN_QUERY_EXCLUDE, i, 0, status, reach, need
                )
                v += 1
            if found:
                need_bound(need, var_idx, side, item_min if side == DOMAIN_MIN else item_max)
    if not found:
        return explain_naive(domains, parameters, var_idx, side, value, out)
    row = 0
    for var in range(n):
        # no bound needed, or for an item a bound that the constraint gives
        low = -NEED_NONE if var < bin_nb else bin_low
        high = NEED_NONE if var < bin_nb else bin_high
        if need[var, DOMAIN_MIN] > low:
            row = write_literal(out, row, var, DOMAIN_MIN, need[var, DOMAIN_MIN])
        if need[var, DOMAIN_MAX] < high:
            row = write_literal(out, row, var, DOMAIN_MAX, need[var, DOMAIN_MAX])
    return row
