% y is the set of the elements of x (array2set, and a set comprehension over variables). NuCS has no set variables, so
% nosets.mzn makes y an array of booleans, one for each value of its universe. The standard definition makes a
% singleton set for each element of x, and the union of all of them: each step of the union is a new array of booleans
% over the universe, so the compilation does about n * u steps for n elements and u values. On 2025/gt-sort, two of the
% five instances did not compile in 900 s.
%
% Here each value v of the universe is in y if and only if an element of x has the value v: one reified equality for
% each value in the domain of each element.
predicate fzn_array_int_union(array [int] of var int: x, var set of int: y) =
  forall (i in index_set(x)) (x[i] in ub(y)) /\
    forall (v in ub(y)) (v in y <-> exists (i in index_set(x) where v in dom(x[i])) (x[i] = v));
