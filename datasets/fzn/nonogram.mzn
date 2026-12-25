% nucs-target: REGULAR
% A nonogram: one regular for each row and column, whose automaton has one state for each cell of the blocks and of the
% gaps between them. So the number of states grows with the line, and a position reaches only a part of them.
include "regular.mzn";
int: n = 30;
int: k = 11;  % the largest number of blocks in a line; 0 fills the shorter clues
array[1..n, 1..k] of 0..n: rows =
  [|1, 2, 2, 1, 0, 0, 0, 0, 0, 0, 0
   |1, 3, 6, 2, 0, 0, 0, 0, 0, 0, 0
   |2, 1, 1, 1, 2, 3, 0, 0, 0, 0, 0
   |1, 1, 1, 1, 2, 2, 1, 1, 1, 0, 0
   |1, 1, 3, 3, 2, 1, 6, 0, 0, 0, 0
   |4, 2, 3, 1, 3, 2, 2, 0, 0, 0, 0
   |2, 2, 1, 2, 3, 1, 0, 0, 0, 0, 0
   |1, 2, 2, 1, 2, 1, 2, 3, 0, 0, 0
   |2, 5, 1, 3, 3, 2, 1, 0, 0, 0, 0
   |3, 4, 4, 3, 0, 0, 0, 0, 0, 0, 0
   |1, 2, 3, 2, 1, 1, 1, 0, 0, 0, 0
   |3, 6, 3, 1, 1, 0, 0, 0, 0, 0, 0
   |3, 2, 2, 4, 3, 2, 1, 0, 0, 0, 0
   |2, 1, 2, 5, 2, 1, 2, 2, 0, 0, 0
   |3, 1, 1, 1, 4, 2, 1, 0, 0, 0, 0
   |3, 1, 4, 4, 0, 0, 0, 0, 0, 0, 0
   |2, 1, 1, 2, 3, 3, 3, 0, 0, 0, 0
   |4, 2, 2, 1, 4, 0, 0, 0, 0, 0, 0
   |1, 1, 4, 1, 1, 2, 2, 1, 0, 0, 0
   |6, 7, 2, 3, 5, 0, 0, 0, 0, 0, 0
   |10, 4, 3, 3, 4, 0, 0, 0, 0, 0, 0
   |2, 2, 11, 2, 1, 0, 0, 0, 0, 0, 0
   |3, 1, 4, 4, 3, 2, 0, 0, 0, 0, 0
   |1, 4, 1, 2, 1, 3, 1, 1, 0, 0, 0
   |3, 2, 1, 4, 1, 1, 0, 0, 0, 0, 0
   |5, 1, 1, 5, 1, 1, 0, 0, 0, 0, 0
   |1, 2, 1, 1, 3, 3, 1, 0, 0, 0, 0
   |4, 1, 2, 1, 2, 3, 1, 3, 0, 0, 0
   |7, 4, 2, 3, 1, 0, 0, 0, 0, 0, 0
   |2, 3, 1, 2, 1, 1, 2, 0, 0, 0, 0|];
array[1..n, 1..k] of 0..n: cols =
  [|1, 4, 4, 1, 4, 2, 0, 0, 0, 0, 0
   |3, 1, 3, 2, 5, 4, 0, 0, 0, 0, 0
   |1, 1, 1, 1, 4, 2, 1, 2, 1, 1, 2
   |7, 5, 2, 2, 2, 0, 0, 0, 0, 0, 0
   |1, 1, 2, 1, 1, 1, 3, 2, 1, 0, 0
   |1, 1, 3, 10, 1, 0, 0, 0, 0, 0, 0
   |1, 1, 4, 2, 1, 4, 0, 0, 0, 0, 0
   |5, 4, 1, 1, 1, 3, 1, 0, 0, 0, 0
   |3, 3, 1, 2, 1, 3, 2, 2, 0, 0, 0
   |2, 1, 4, 1, 5, 1, 3, 0, 0, 0, 0
   |2, 2, 1, 3, 4, 1, 0, 0, 0, 0, 0
   |1, 1, 2, 1, 6, 1, 2, 0, 0, 0, 0
   |2, 6, 1, 4, 1, 1, 1, 0, 0, 0, 0
   |2, 2, 2, 3, 1, 7, 1, 1, 0, 0, 0
   |1, 1, 3, 6, 4, 3, 0, 0, 0, 0, 0
   |1, 3, 1, 7, 7, 1, 0, 0, 0, 0, 0
   |1, 1, 6, 4, 4, 0, 0, 0, 0, 0, 0
   |1, 1, 1, 2, 5, 1, 2, 0, 0, 0, 0
   |6, 1, 4, 1, 0, 0, 0, 0, 0, 0, 0
   |5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0
   |1, 1, 3, 2, 2, 1, 0, 0, 0, 0, 0
   |1, 1, 4, 2, 1, 2, 0, 0, 0, 0, 0
   |1, 3, 2, 3, 1, 0, 0, 0, 0, 0, 0
   |2, 4, 1, 6, 2, 0, 0, 0, 0, 0, 0
   |5, 2, 1, 1, 1, 1, 1, 1, 1, 0, 0
   |2, 2, 1, 1, 1, 1, 1, 1, 2, 0, 0
   |2, 1, 3, 4, 2, 0, 0, 0, 0, 0, 0
   |1, 1, 1, 5, 1, 1, 0, 0, 0, 0, 0
   |1, 2, 1, 1, 2, 3, 1, 1, 1, 0, 0
   |4, 1, 1, 1, 3, 1, 3, 0, 0, 0, 0|];
array[1..n, 1..n] of var 1..2: cell;  % 1 = white, 2 = black

predicate line(array[int] of var 1..2: x, array[int] of int: clue) =
  let {
    array[int] of int: b = [c | c in clue where c > 0];
    % what the state q must read to go on: 1 for a black cell of a block, 0 for the gap after a block
    array[int] of int: p = [if j > b[i] then 0 else 1 endif | i in index_set(b), j in 1..b[i] + 1];
    int: Q = max(1, length(p));  % the last gap is not necessary: the last state accepts, and reads white cells
    array[1..Q, 1..2] of int: T = array2d(1..Q, 1..2, [
      if q = Q then if v = 1 then Q else 0 endif
      elseif p[q] = 0 then if v = 1 then q + 1 else 0 endif
      elseif v = 2 then q + 1
      elseif q = 1 then 1
      elseif p[q - 1] = 0 then q
      else 0 endif | q in 1..Q, v in 1..2]);
  } in regular(x, Q, 2, T, 1, {Q});

constraint forall(i in 1..n) (line(row(cell, i), row(rows, i)));
constraint forall(j in 1..n) (line(col(cell, j), row(cols, j)));
solve :: int_search(array1d(cell), input_order, indomain_max, complete) satisfy;
