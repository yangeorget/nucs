% NuCS-specific redefinitions added to the standard library (this shadows the empty std
% redefinitions.mzn; the versioned redefinitions-*.mzn files are unaffected).
%
% MiniZinc's strictly_decreasing has no non-optional int overload, so a `var int` array routes through the
% optional path (fzn_strictly_increasing_int_opt), which decomposes into a pairwise int_lin_le chain instead
% of reaching NuCS's native strictly_increasing propagator. Supplying the more specific non-optional overload
% routes it straight to fzn_strictly_increasing_int(reverse(x)) -- one propagator instead of n-1, matching
% how decreasing already maps to fzn_increasing_int.
%
% redefinitions.mzn is auto-included for every model, so it must declare fzn_strictly_increasing_int itself
% (it is not pulled in unless the model includes globals.mzn) -- otherwise every compilation fails with
% "no function or predicate with name 'fzn_strictly_increasing_int' found".
include "fzn_strictly_increasing_int.mzn";

% NuCS has no set variables (its domains are integer intervals). Including the standard nosets.mzn rewrites
% every `var set` into an array of `var bool` plus int/bool constraints NuCS already supports, so set-based
% models flatten instead of failing with "domain 'set' is not supported". This is what the other non-set
% solvers (cp-sat, chuffed, the linear/MIP backend) do. Caveat: a set comprehension over a large value
% universe can blow up into a huge bool encoding -- such models compile but may be impractical for a
% single-threaded bounds solver.
include "nosets.mzn";

predicate strictly_decreasing(array [$X] of var int: xs) = fzn_strictly_increasing_int(reverse(array1d(xs)));

% Declaring the half-reified (implied) builtins as natively supported lets MiniZinc emit `r -> C`
% (implication) instead of the fully-reified `r <-> C` wherever the reified boolean is used monotonically.
% Half-reification propagates one direction only, so it is strictly cheaper per node -- a large win on
% reification-heavy flattenings (scheduling/objective encodings). Every builtin NuCS reifies natively has its
% half-reified counterpart here (see the *_imp handlers in nucs/fzn/builtins.py): the comparisons map onto the
% half-reified propagators, while the boolean connectives need none -- r -> (a or b) is the clause
% (a or b or not r) and r -> (a and b) is r <= a, r <= b.
predicate int_eq_imp(var int: a, var int: b, var bool: r);
predicate int_ne_imp(var int: a, var int: b, var bool: r);
predicate int_le_imp(var int: a, var int: b, var bool: r);
predicate int_lt_imp(var int: a, var int: b, var bool: r);
predicate int_ge_imp(var int: a, var int: b, var bool: r);
predicate int_gt_imp(var int: a, var int: b, var bool: r);
predicate int_lin_eq_imp(array [int] of int: as, array [int] of var int: bs, int: c, var bool: r);
predicate int_lin_le_imp(array [int] of int: as, array [int] of var int: bs, int: c, var bool: r);
predicate int_lin_ne_imp(array [int] of int: as, array [int] of var int: bs, int: c, var bool: r);
predicate bool_eq_imp(var bool: a, var bool: b, var bool: r);
predicate bool_le_imp(var bool: a, var bool: b, var bool: r);
predicate bool_lt_imp(var bool: a, var bool: b, var bool: r);
predicate bool_ge_imp(var bool: a, var bool: b, var bool: r);
predicate bool_gt_imp(var bool: a, var bool: b, var bool: r);
predicate bool_xor_imp(var bool: a, var bool: b, var bool: r);
predicate bool_and_imp(var bool: a, var bool: b, var bool: r);
predicate bool_or_imp(var bool: a, var bool: b, var bool: r);
predicate bool_clause_imp(array [int] of var bool: as, array [int] of var bool: bs, var bool: r);
predicate array_bool_and_imp(array [int] of var bool: as, var bool: r);
predicate array_bool_or_imp(array [int] of var bool: as, var bool: r);
predicate set_in_imp(var int: x, set of int: S, var bool: r);

% The standard member_int.mzn only includes fzn_member_int_reif.mzn, and MiniZinc half-reifies a call only when
% its _imp predicate is visible, so the half-reified membership has to be included here.
include "fzn_member_int_imp.mzn";

% array_bool_xor and int_pow are FlatZinc builtins (flatzinc_builtins.mzn) with no propagator in NuCS: without the two
% definitions below, a model that uses xorall or pow with a variable exponent stops with "constraint ... is not
% supported". Each is written with constraints that NuCS supports.
%
% An odd number of the Booleans is true when their sum is 2 * k + 1. When all the Booleans but one are fixed, the
% bounds of this sum fix the last one. With no Boolean, the sum is 0 and the constraint is false, as xor of nothing.
predicate array_bool_xor(array [int] of var bool: as) =
    let { var 0..(length(as) - 1) div 2: k } in sum(a in as)(bool2int(a)) = 2 * k + 1;

% z = x^y, and z = 1 div x^-y when y < 0 (the doc comment of int_pow in flatzinc_builtins.mzn). This is an element
% over the values of y, whose entry for each value i is the power with the constant exponent i, as in the library of
% Gecode, with three changes:
% - It excludes x = 0 with y < 0 itself: pow does too, but a direct call of int_pow did not, and 1 div 0 has no value.
% - No entry makes a product larger than m, the largest |z|: x times itself i times grows out of int32 for a large i,
%   also when y is never i. When |x| is larger than the largest base c with c^i <= m, y can not be i.
% - An entry that y can not take is m + 1, a value that z can not take, so that the element never chooses it. A
%   constraint "condition -> y != i" would give the same solutions, but its half-reified Booleans are free when
%   y != i, and an enumeration of all the solutions would find each one 2^k times.
% When z has no bounds (or very wide ones), m is the largest int32 but one, and z != m + 1 is posted.
predicate int_pow(var int: x, var int: y, var int: z) =
    let {
        bool: bounded = has_bounds(z) /\ max(abs(lb(z)), abs(ub(z))) < 1073741824;
        int: m = if bounded then max([abs(lb(z)), abs(ub(z)), 1]) else 2147483646 endif;
        array [lb(y)..ub(y)] of var int: powers = [i: nucs_pow_entry(x, y, i, m) | i in lb(y)..ub(y)];
    } in z = powers[y] /\ (bounded \/ z != m + 1);

% The entry of the exponent i in int_pow: x^i, or m + 1 when y can not be i.
function var int: nucs_pow_entry(var int: x, var int: y, int: i, int: m) =
    if not (i in dom(y)) then
        0
    elseif i = 0 then
        1
    elseif i = 1 then
        x
    elseif i < 0 then
        % 1 div x^-i: 1 for x = 1, +-1 for x = -1, 0 for |x| >= 2, and no value for x = 0
        if x = 1 then 1 elseif x = -1 then (if i mod 2 = 0 then 1 else -1 endif) elseif x = 0 then m + 1 else 0 endif
    else
        let { int: c = nucs_pow_base(m, i) } in
        if abs(x) > c then m + 1 else nucs_pow_small(x, i, c) endif
    endif;

% x^i for i >= 2 when |x| <= c, with no product larger than c^i.
function var int: nucs_pow_small(var int: x, int: i, int: c) =
    if c = 1 then
        % x is -1, 0 or 1, so the power needs no product
        if x = 1 then 1 elseif x = -1 then (if i mod 2 = 0 then 1 else -1 endif) else 0 endif
    else
        % x limited to -c..c by min and max, whose bounds MiniZinc computes: a let variable with the domain -c..c
        % would not do, since in a branch of an if-then-else its domain is a reified constraint, not a bound
        pow(max(-c, min(c, x)), i)
    endif;

% The largest integer c >= 1 with c^i <= m, for i >= 2 and m >= 1. The power of a float can be one unit off, so the
% function checks the integers next to it; for i >= 31, 2^i is more than m.
function int: nucs_pow_base(int: m, int: i) =
    if i >= 31 then
        1
    else
        let { int: f = max(1, floor(pow(int2float(m), 1.0 / int2float(i)))) } in
        if pow(f + 1, i) <= m then f + 1 elseif pow(f, i) <= m then f else f - 1 endif
    endif;
