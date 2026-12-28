# Design documents

This directory has the documents for the contributors of NuCS. The user documentation is in `docs/`, which Read the
Docs builds. `ARCHITECTURE.md`, at the root, gives the shape of the code and is the place to start.

## Where a text goes

There are four levels of documents. They are separate because they become out of date in different ways.

| level | question | when it changes | must not contain |
|---|---|---|---|
| `ARCHITECTURE.md` | What are the parts, and how do they fit? | rarely: a part appears, goes away or moves | numbers, dates, history |
| technical document, `design/*.md` | How does this work now, and why? | in the same pull request as the code | the story of the attempts |
| experiment, `design/experiments.md` | What did we try, and what did it give? | entries are only added | the description of the current code |
| proposal, `design/proposals/*.md` | What did we decide? | until the decision, then it is frozen | facts about the current code that no other document has |

To choose the level of a sentence, ask what happens to it when the code changes. If the sentence must change too, it
goes into a technical document. If it stays true because it tells what somebody measured or decided on a date, it is an
experiment or a proposal.

- **A technical document can give the number that justifies a choice.** The tables of the instances and the variants
  that lost are an experiment.
- **Each fact is in one place.** The other documents, the skills and the docstrings give the rule in one sentence and
  refer to that place for the reason.
- **An experiment that failed is worth an entry**, also when no code lands: it stops the next person who has the same
  idea. [How to add an entry](experiments.md#how-to-add-an-entry) gives its form.
- **Refer to a section with a Markdown link**, not with its title in italics or in quotes. The code cannot hold a link:
  there, give the path from the root, and then the number of the section or its title in double quotes, for example
  `design/lcg.md, 4.5` or `design/data-layout.md, "Events"`. A document that refers often to its own sections can define
  the links one time, at its end (`[4.5]: #45-conflict-analysis`), and then write `[4.5]`. `tests/test_documents.py`
  checks these forms and no other one.

## The current code

These are the technical documents. They describe `main`, and they change with the code. To learn how NuCS works, read
`ARCHITECTURE.md`, and then these documents in the order of the table.

| document | subject |
|---|---|
| [data-layout.md](data-layout.md) | the arrays of the solver, the events, the result codes, the statistics, and where a constant is |
| [choicepoints.md](choicepoints.md) | how the solver saves and restores the search state: the undo trail, the write barrier, the stack of choice points |
| [propagators.md](propagators.md) | the contract between a propagator and the engine: a call, idempotence, the state block, the change reports, the live sets, the guards |
| [search.md](search.md) | what the search learns and records: the failure weights, the restarts, last-conflict, the live lists |
| [compilation.md](compilation.md) | the rules of the compiled code: no reference counts, unsigned indices, functions called by address, no JIT |
| [lcg.md](lcg.md) | lazy clause generation, `LcgSolver`: the concepts, the implication trail, the explanations, the conflict analysis, the learned clauses |
| [benchmarking.md](benchmarking.md) | how to measure a change to the speed or to the pruning, and how to know that the number is correct |

## Experiments

[experiments.md](experiments.md) has one entry for each experiment, with its date, its result, the numbers and the
lesson, and a table at the top to find an idea quickly. **Read this table before you propose a change for speed.**

## Proposals

A proposal records a decision. It starts with a status line: *proposed*, *implemented*, *closed* (a part is
implemented and the rest is rejected) or *rejected*. When the status is not *proposed*, the document is frozen: only
its status line and its references to other documents can change. What stays true about the code goes into a technical
document, and the measurements that decided go into [experiments.md](experiments.md).

| document | status | subject |
|---|---|---|
| [proposals/tdtsp-element-gap.md](proposals/tdtsp-element-gap.md) | proposed, 2026-09 | why Gecode explores 20 times fewer nodes than NuCS on tdtsp: `element` or `alldifferent` |
| [proposals/lcg.md](proposals/lcg.md) | implemented, 2026-12 | lazy clause generation: why, the steps, the measurements at each gate, what was tried and is not in the code |
| [proposals/engine-per-call-overhead.md](proposals/engine-per-call-overhead.md) | closed, 2026-09 | the cost of the engine around each propagator call: dispatch, statistics, write-back |
| [proposals/incremental-filtering.md](proposals/incremental-filtering.md) | closed, 2026-09 | how Choco, Gecode and OR-Tools keep propagator state, and the state block of NuCS |
| [proposals/sequential-search.md](proposals/sequential-search.md) | implemented, 2026-06 | a list of searches, for the sequential search of MiniZinc |

Working drafts go in `specs/`, which git ignores.
