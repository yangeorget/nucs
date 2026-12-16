% Keep the boolean arg_max native, as the integer one. Booleans are 0/1 integer variables in NuCS, and the adapter
% absorbs bool2int into the variable of the boolean.
include "fzn_arg_max_int.mzn";

predicate fzn_maximum_arg_bool(array [int] of var bool: xs, var int: idx) =
  nucs_maximum_arg_int([bool2int(xs[i]) | i in index_set(xs)], min(index_set(xs)), idx);
