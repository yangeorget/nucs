% As fzn_tree_enum.mzn, for the version of tree whose nodes are 1..N.
include "fzn_tree_enum.mzn";

predicate fzn_tree(
  int: N,
  int: E,
  array [int] of int: from,
  array [int] of int: to,
  var int: root,
  array [int] of var bool: ns,
  array [int] of var bool: es,
) =
  fzn_tree(from, to, root, ns, es);
