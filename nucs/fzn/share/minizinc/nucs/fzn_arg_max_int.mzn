% Keep arg_max native so NuCS uses its bounds-consistent arg_max propagator, instead of the decomposition of the
% standard library, which posts one weighted term and one reified comparison for each element.
%
% Flattening gives xs the index set 1..n, but the value of idx is an index of the index set of the model, which
% can start at another value (e.g. array [0..9] of var int). Only the compiler knows that index set, so the
% predicate gives its first index to the propagator, as Gecode does.
predicate nucs_maximum_arg_int(array [int] of var int: xs, int: offset, var int: idx);

predicate fzn_maximum_arg_int(array [int] of var int: xs, var int: idx) =
  nucs_maximum_arg_int(xs, min(index_set(xs)), idx);
