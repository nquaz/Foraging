# AGENTS.md

This file provides guidance to agents such as Codex (OpenAI) and Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

Analysis of behavior and beliefs in a POMDP foraging task: subjects visit boxes with stochastic reward schedules (fast/medium/slow) and receive noisy color cues about time-to-reward.

This is a deliberate rebuild of an earlier codebase (the `foraging` package in XaqLab/Foraging). It holds data loading, the figures built so far and the start of the belief analysis. Everything else is added when an analysis or figure needs it.

## Commands

```bash
# Create the environment: Python 3.12, this package in editable mode, dev tools
conda create -n foraging python=3.12
conda activate foraging
pip install -e .[dev]

# Run tests
pytest

# Format
black src && isort src

# After adding a dependency to pyproject.toml
pip install -e .[dev]

# Open a notebook in the browser, or run it top to bottom as a script
marimo edit notebooks/<name>.py
python notebooks/<name>.py
```

Dependencies are listed only in `pyproject.toml`.

## Layout

- `src/foraging/`: the package.
- `src/foraging/tests/`: tests. `test_data.py` builds small files in the lab's layout (`write_mat`), and `test_analysis.py`, `test_belief.py` and `test_plots.py` work on small made-up tables. None needs the real data.
- `notebooks/`: analysis notebooks, written in marimo. Each is a plain `.py` file. No `.ipynb` files.
- `data/`: raw data, ignored by git.
- `figures/`: figures saved by the notebooks, ignored by git.
- `docs/agents/`: configuration for the agent skills.

## Data

Raw data is not in git. It goes under `data/`, with the Angelaki-lab files in `data/experiments/angelaki/`. Each subject is two files in that folder:

- `data_<subject>.mat`: MATLAB v7.3 (HDF5) with push events and block parameters
- `table_<subject>.xlsx`: one row of metadata per block

Vocabulary:

- **Subject**: `dylan`, `marco` and `viktor` are monkeys. `humans` is all human participants together.
- **Session**: a date (YYYYMMDD) for monkeys, a participant number for `humans`.
- **Block**: a run with fixed schedules and stimulus settings, identified by subject, session and block number.
- **Push**: one press of a box. It is the row of `pushes`.
- **Box position** is where a box is (`S`, `NE`, `NW`). **Box** is its label by schedule rank within the block (`fast`, `medium`, `slow`). The mapping changes from block to block.
- **Schedule**: a box's mean time to reward, in seconds. **Shape**: the gamma shape of that distribution (1 is exponential).
- **Assignment**: one way of giving a block's schedules to its box positions, as a tuple of schedules indexed by box position. The block's real one is its `assigned schedules`.
- **Kappa**: the stimulus parameter of a block. **Stimulus reliability** is its label (`low`, `medium`, `high`), assigned per subject. Kappa is -1 when no visual stimulus was shown, and the label is then `none`.

## Architecture

`src/foraging/data.py` loads and filters the pushes.

- **`load_data(folder)`** returns `(pushes, issues)` for every subject in the folder.
- **`pushes`** has one row per push and a plain index. `BLOCK = ["subject", "session", "block"]` identifies a block. `box` and `stimulus reliability` are ordered categoricals. The module docstring describes every column.
- **`issues`** has one row per problem found in a block. Every block in the files is either in `pushes` or listed in `issues` as skipped. A sheet row with no block in the mat file is listed as missing.
- **`exclude(pushes)`** returns `(pushes, exclusions)`. It applies the criteria that decide what goes into an analysis: a block needs at least 10 pushes and a standard schedule set (7/14/21 or 15/21/35), and a push more than 60 s after the previous one is removed. `exclusions` has one row per block and criterion. `load_data` never applies it, and it does not recompute the derived columns.
- **`reward intervals`** is, on each push, the wait that decided it: the push is rewarded when the time since the previous push at its box is at least that wait. The first push at a box has one only where the file records the wait drawn at the block's start. The human files' block-start waits are kept although 38 of 126 do not follow that rule; the user chose to keep them. The module docstring gives the details.
- **`derive_columns`** computes the columns that depend on push order (numbering, intervals, stay/switch). `load_data` calls it once, on every push. The columns describe what the subject did, so they are not computed again after `exclude`: an interval would then stretch across the removed pushes.

`src/foraging/analysis.py` turns the pushes into the tables that the figures show. A function that takes rows of `pushes` and returns a table goes here.

- **`sliding_rates(pushes, width=60, step=10)`** counts the pushes and the rewarded pushes at each box in a window that slides through each block, per second of clock time. It returns one row per block, box and window, identified by `window centre`. A block ends at its `duration` and contributes only the windows that fit inside it. A block gives a box rates only if it has a push at that box, and such a box has rate 0 in a window without pushes. The caller averages over blocks.
- **`sliding_means(rows, columns, end, by=(), width=60, step=10)`** averages per-push values over the pushes in each sliding window of each block, apart for each combination of `by` (such as `box`). A block has a row for a window only if it has a push there.
- **`means_over_blocks(rows, columns, by)`** averages each block's values over blocks, as the mean and its standard error (`<column> sem`).
- **`means_by_range(rows, column, over, by, edges)`** averages a column in each range of another, pooled over blocks, with its standard error and the number of rows in each range. For a column of true and false it gives a share. It refuses edges out of order and rows with a missing value.
- **`box_returns(pushes, longest=None)`** picks out the pushes at which a subject returned to a box from another one, not counting a box's first push in a block, with the `time away` since the box was last pushed. `longest` leaves out longer absences.
- **`box_shares(pushes)`** counts the pushes and the rewarded pushes at each box in each block, and gives each as a share of the block's. It returns one row per block and box, with the box's schedule and its programmed share: the share of the block's rewards that its schedule offers. A box without a push has shares of 0, and a block without a reward has missing reward shares. The caller averages over blocks.

`src/foraging/belief.py` holds beliefs and their updates by Bayes' rule.

- **`Belief`** is a probability for each of a finite list of possibilities. `probability` gives one, `sample` draws some, and `update` returns the new belief for the likelihoods of a piece of evidence. It knows nothing about the task.
- **The observer** is ideal: it knows a block's schedules and shape but not the assignment, starts each block with every assignment equally likely, and sees the outcome of every push it is given. It does not know of the cap on waits (three times the schedule), which the user decided never to model. It is a reference for behaviour, not a claim about what a subject believes.
- **`reward_probability(waited, schedule, shape)`** is the probability that a reward is waiting at a box that long after its last push: the gamma cumulative probability. It is also the probability that a push then is rewarded.
- **`assignment_beliefs(pushes)`** follows the observer through each block. It returns one row per block, push and assignment, with the assignment's probability `before` and `after` the push. Only the pushes it is given are evidence, so give it the pushes `exclude` kept. It needs their push intervals as `load_data` computed them.
- **`belief_measures(beliefs)`** gives three numbers per push: the probability of the true assignment and the entropy just after it, and the information gain, which is the Kullback-Leibler divergence of the belief after the push from the belief before it. Entropy and information gain are in bits.
- **`identity_beliefs(beliefs)`** gives, per push and box (fast, medium, slow), the probability just after the push that the box is taken for the box it is (`identified`). One third is knowing nothing about a box.
- **`order_beliefs(beliefs)`** gives, per push, the probability that each pair of boxes (`PAIRS`: fast vs medium, fast vs slow, medium vs slow) is in its true order. One half is knowing nothing about a pair.
- **`reward_expectations(beliefs, pushes)`** compares, per push, the reward probability the observer expected with the real one, which is the `reward_probability` under the box's true schedule and is the value the visual cue signal shows (checked against `continuous/visualCueSignal` in the mat files). It also gives the wrong schedule the observer found most likely for the pushed box (`mistaken schedule`) and how likely (`mistaken probability`).
- **`best_boxes(beliefs, made)`** finds, just before each push, the box position with the highest real reward probability and the one with the highest believed one, and how much better each side finds its own best than the other's (`real gap`, `believed gap`). Where two positions share the highest, that side has no best box. Like `reward_availability`, it counts each box's wait from every push made.
- **`best_box_disagreements(best)`** keeps the switch pushes at which the two best boxes differ, and says which side's box the subject chose and by what gap.
- **`believed_schedules(beliefs)`** gives, per push and box position, the schedule the observer expects of the position: the block's schedules averaged by its belief just before the push.
- **`choice_beliefs(beliefs, pushes)`** sets, for each push and box position, the belief just before the push that the position is the fast, the medium and the slow box beside whether the subject then pushed it.
- **`schedule_beliefs(beliefs)`** sums the assignments' probabilities into the probability that each box position has each schedule.
- **`availability_belief(belief, waited, shape)`** joins a belief over assignments with whether a reward waits at each position, as one `Belief` that can be queried and sampled.
- **`reward_availability(beliefs, pushes, times)`** gives the probability that a reward waits at each box at each time. Its `pushes` must be every push made, including those `exclude` removed, because any push restarts a box's wait.

`src/foraging/plots.py` draws the pushes, the rates, the shares and the beliefs.

- **`draw_pushes_violin(rows, ax, column)`** draws one violin per subject and box of a column of `pushes`, with a sample of the values as points and the medians joined by a line. The y axis is linear unless `log_scale=True`.
- **`draw_pushes_raster(rows, ax)`** draws the pushes of one block as triangles at their time and box position, filled if rewarded, joined in time order by a dashed line. It refuses rows from more than one block.
- **`draw_rates(rows, ax, column)`** draws one subject's mean of a column at each box over time, as a line over a semi-transparent band of one standard error. Its rows have one mean per box and `window centre`, with the standard error in the column named `column` plus ` sem`: `sliding_rates` or `sliding_means` averaged over blocks. It refuses more than one row per box and window centre.
- **`draw_subject_means(rows, ax, column)`** draws each subject's mean of a column over time, as a line over a band of one standard error, in the subject's colour.
- **`draw_box_means(rows, ax, column, x)`** draws each box's mean of a column against another as a line with a dot at each value, over a band of one standard error.
- **`draw_mistaken_box_means(rows, ax, column, x)`** draws each box's mean of a column against a belief that it is another box: two lines per box, in the colour of the box it is and the line style of the box it is taken for (`BELIEVED_STYLE`).
- **`draw_pair_means(rows, ax)`** draws one subject's mean of each pair's column over time in the subject's colour, telling the pairs apart by line style (`PAIR_STYLE`).
- **`draw_subject_table(rows, ax)`** draws a table with one row per subject in the subject's colours, from a table of cell texts.
- **`draw_reward_intervals(rows, ax, limit)`** draws each push as a point at its reward interval and its push interval, in its box's colour, on axes that both end at `limit`. A dashed line of unity splits the plot into a pale green triangle of rewarded pushes and a pale red one of unrewarded pushes. It refuses a row without a reward interval or a push interval.
- **`draw_reward_expectations(rows, ax)`** draws each push as an open circle at its believed reward probability and its real one, in its box's colour, with a dashed line of unity.
- **`draw_belief_choices(rows, ax)`** draws the share of times a box is pushed against the belief that it is each box, as a line with a dot at each value over a band of one standard error, in the colour of the box the belief is about.
- **`draw_matching(rows, means, ax)`** draws one subject's `box_shares` rows as points at each box's reward share and push share, the means over blocks as large dots joined by a line, a dashed line of unity, and an open diamond on the x axis at each box's programmed share, taken from the means. A row without a share, as in a block without rewards, is not drawn. It refuses more than one mean per box.
- **`draw_push_outcomes(rows, ax, column)`** draws each push as a triangle at its time and its value of a column, filled if rewarded. The raster uses it for its triangles, and `outcome_handles()` gives the legend's filled and open triangle.
- **`draw_probabilities(rows, ax, column)`** draws each box's probability over time as a line from 0 to 1, stepped with `stepped=True` for a belief that changes only at a push.
- **`kernel_density`** is the density behind each violin. It is fitted to the values in their own units, never to their logarithms.
- **`BOX_FILL`** and **`BOX_SHADE`** are the box colours for every figure. **`SUBJECT_FILL`** and **`SUBJECT_SHADE`** are the monkeys' colours, for figures that compare them.

Rules the loader follows, which changes to it must keep:

- The sheet is the source of truth. Every block parameter comes from it. A block is skipped when the sheet has no row for it, when the row lacks schedules, kappa or shape, or when the mat file's own record of one of them differs from the sheet.
- Nothing is guessed or dropped silently. A value that cannot be determined is missing. A block that cannot be loaded is skipped and listed with the reason.
- Each block's parameters are built in their own function call, so nothing carries over from the previous block.
- MATLAB v7.3 stores an empty array as its dimensions. Read datasets through `_array`, which handles this.

## How code is written here

- **Add code when a figure or analysis needs it**, not before.
- **Draw every figure with matplotlib. No seaborn.** A figure must not transform or smooth the data in a way the code does not show. Any estimate behind a mark, such as a kernel density, is made by an explicit call in this repo's code, never as a side effect of a plotting call, and its docstring says which values it is fitted to. The estimator itself may come from a library, as `kernel_density` uses matplotlib's `GaussianKDE`.
- **Use pandas and matplotlib directly.** Add an abstraction only when it names a concept of the task. Merge code when it means the same thing, not because it looks alike.
- **Separate computing from drawing.** A compute function takes and returns DataFrames and has a test. A draw function takes its rows and an `Axes`. Whatever lays out a figure grid owns the subsetting, panel titles and legend.
- **Keep tables flat.** Identity lives in columns, order lives in ordered categoricals, and a block key is a tuple in `BLOCK` order.
- **Fail loudly.** An unknown column or argument raises. No bare or broad `except`. Where partial failure is expected, collect the failures and return them, as `issues` does.
- **Return new tables.** Do not mutate arguments.
- **Add to an existing module before creating one.** Each module is about one kind of thing: `data.py` loads, `analysis.py` turns `pushes` into tables, `plots.py` draws. A new function goes in the module it is the same kind of thing as. Start a new module only for code that fits none of them, as the belief model will. Split a module when it has come to hold two unrelated kinds of thing, whatever its length. Do not split one only because it is long.
- **Keep constants with the code that gives them meaning.** A constant needed by several modules moves to a module named for what it holds. No catch-all `constants.py`, `config.py` or `utils.py`.
- **No compatibility shims or aliases.** Change the callers.
- **Write docstrings in the Google style.** A one-line summary, then `Args:`, `Returns:` and `Raises:` sections where they apply. A test function needs no docstring.
- **Format with black and isort** (profile black).

## Porting from the earlier codebase

The earlier codebase is the reference for numbers, not for structure.

- **Port tested math with its tests** (`models/distribution.py`, the computations in `utils/belief.py`) and check ported results against the old output.
- **Rebuild plumbing.** Do not bring over `Experiment`, `HashableDict`, `SuperDict`, `Embeddable`, `bp`, the Plotter classes or nested `*_kwargs` passing.
- **Other old code is ported when needed**, for example push binning and continuous eye/position data, both in its `utils/data.py`.
- **The Valentin dataset has no loader here.** The old `make_valentin_experiment` does not run on the current data folder and its column interpretation is unverified. Ask before porting it.

`data.py` differs from the old `make_angelaki_experiment` output on purpose. Do not change it to match:

- Human session 1, block 5 is skipped, because its sheet row has no schedules or kappa.
- Viktor 20221017, block 3 is skipped, because the mat file's schedules (15, 21, 235) differ from the sheet's (15, 21, 35).
- A block the old loader could not label got the previous block's `stimulus reliability`. Such a block is now `none` if its kappa is -1, and missing otherwise.
- `stimulus type` and `duration` come from each block's own records. For blocks it failed to parse, the old loader used a hard-coded type and, for human blocks, the previous block's duration.
- `eye tracking` and `position tracking` are real booleans. They were NaN in every row.
- A block in which a box was never pushed starts at push 1. The old loader counted two phantom pushes for each empty box.
- Missing reward wait times are NaN, not -1.
- `reward intervals` holds each wait on the push it decides. The old loader kept the file's order, which in files with as many waits as pushes puts each wait one push early.
- `block_id`, `unique schedules`, `stimulus reliability order`, `rewarded?`, `time`, `$\kappa$` and `$\alpha$` are gone.

`exclude` differs from the old `angelaki_exclusion_criteria` on purpose:

- The longest push interval kept is 60 s, not 30 s. `exclude(pushes, max_interval=30)` reproduces the old cut.
- A block is kept only if its schedules are a standard set. This covers the old rules against a schedule of 80 and against fewer than 3 distinct schedules, and also removes the four blocks with a schedule of 30 or 28.
- The rule on mean vertical position above 750 mm is not ported, because nothing here reads the position traces yet. On the current files the old code removed 504 pushes with it, 481 of them Viktor's.

## Agent skills

### Issue tracker

Issues are tracked in this repo's GitHub Issues (via the `gh` CLI). See `docs/agents/issue-tracker.md`.

### Domain docs

Single-context: one `GLOSSARY.md` and `docs/adr/` at the repo root. See `docs/agents/domain.md`.
