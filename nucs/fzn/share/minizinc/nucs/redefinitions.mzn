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

predicate strictly_decreasing(array [$X] of var int: x) = fzn_strictly_increasing_int(reverse(array1d(x)));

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
% over the values of y, whose entry for each value is the power with that constant exponent: MiniZinc writes it with
% int_pow_fixed, a product of x for a positive value and 1 div that product for a negative one. An entry that is not
% defined (x = 0 with a negative value) takes lb(z): MiniZinc posts the condition x != 0 \/ y >= 0 itself. As in the
% library of Gecode, the array has one entry for each value between the bounds of y, so y needs a small domain.
predicate int_pow(var int: x, var int: y, var int: z) =
    let {
        array [lb(y)..ub(y)] of var int: powers = [
            i: if i in dom(y) then pow(x, i) default lb(z) else lb(z) endif | i in lb(y)..ub(y)
        ];
    } in z = powers[y];
