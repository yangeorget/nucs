% y is the set of the elements of x that are not absent. As fzn_array_int_union.mzn: one reified equality for each value
% in the domain of each element, and not the union of one set for each element.
predicate fzn_array_opt_int_union(array [int] of var opt int: x, var set of int: y) =
  forall (i in index_set(x)) (occurs(x[i]) -> deopt(x[i]) in ub(y)) /\
    forall (v in ub(y)) (
      v in y <-> exists (i in index_set(x) where v in dom(x[i])) (occurs(x[i]) /\ deopt(x[i]) = v)
    );
