% Keep connected native so NuCS uses its bounds-consistent connected propagator, instead of the decomposition of the
% standard library, with a root, and a parent and a distance for each node.
%
% The nodes in from and to are indices of ns, whose index set can start at another value than 1. Flattening gives ns the
% index set 1..n and does not change these labels, so the predicate gives the first label to the propagator.
predicate nucs_connected(
  array [int] of int: from,
  array [int] of int: to,
  int: offset,
  array [int] of var bool: ns,
  array [int] of var bool: es,
);

predicate fzn_connected(
  array [int] of int: from,
  array [int] of int: to,
  array [int] of var bool: ns,
  array [int] of var bool: es,
) =
  if length(ns) = 0 then false else nucs_connected(from, to, min(index_set(ns)), ns, es) endif;
