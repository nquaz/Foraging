import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from matplotlib.legend_handler import HandlerTuple

    from foraging.analysis import means_over_blocks, sliding_means
    from foraging.belief import (
        PAIRS,
        assignment_beliefs,
        belief_measures,
        best_box_disagreements,
        best_boxes,
        choice_beliefs,
        choice_shares,
        order_beliefs,
        reward_availability,
        reward_expectations,
        schedule_beliefs,
    )
    from foraging.data import exclude, load_data
    from foraging.plots import (
        draw_belief_choices,
        draw_pair_means,
        draw_probabilities,
        draw_push_outcomes,
        draw_pushes_raster,
        draw_reward_expectations,
        draw_subject_means,
        draw_subject_table,
        outcome_handles,
    )

    return (
        HandlerTuple,
        PAIRS,
        assignment_beliefs,
        belief_measures,
        best_box_disagreements,
        best_boxes,
        choice_beliefs,
        choice_shares,
        draw_belief_choices,
        draw_pair_means,
        draw_probabilities,
        draw_push_outcomes,
        draw_pushes_raster,
        draw_reward_expectations,
        draw_subject_means,
        draw_subject_table,
        exclude,
        load_data,
        means_over_blocks,
        mo,
        np,
        order_beliefs,
        outcome_handles,
        pd,
        plt,
        reward_availability,
        reward_expectations,
        schedule_beliefs,
        sliding_means,
    )


@app.cell
def _(exclude, load_data, mo):
    # `made` holds every push the subjects made. `pushes` holds the ones that count
    # as evidence: those `exclude` kept.
    data_dir = mo.notebook_dir().parent / "data" / "experiments" / "angelaki"
    made, _issues = load_data(data_dir)
    pushes, _exclusions = exclude(made)
    return made, pushes


@app.cell
def _(
    assignment_beliefs,
    made,
    np,
    pd,
    pushes,
    reward_availability,
    schedule_beliefs,
):
    # An ideal observer's beliefs over the first five minutes of the example block,
    # one of Viktor's. The observer knows the block's three schedules and sees
    # every push and its outcome.
    example_end = 300
    _block = (
        (pushes["subject"] == "viktor")
        & (pushes["session"] == 20221011)
        & (pushes["block"] == 3)
    )
    example_pushes = pushes[_block & (pushes["push times"] <= example_end)]
    _beliefs = assignment_beliefs(pushes[_block])

    # Each box's probability of having the block's shortest schedule: the starting
    # belief at time 0, then the belief after each push.
    _by_schedule = schedule_beliefs(_beliefs)
    _fast = _by_schedule[_by_schedule["schedule"] == _by_schedule["schedule"].min()]
    _start = _fast[_fast["push #"] == _fast["push #"].iloc[0]]
    is_fast = pd.concat(
        [
            _start.assign(time=0.0, probability=_start["before"]),
            _fast.assign(time=_fast["push times"], probability=_fast["after"]),
        ]
    )
    is_fast = is_fast[is_fast["time"] <= example_end]

    # The probability that a reward is waiting at each box, every half second.
    available = reward_availability(
        _beliefs, made, np.arange(0, example_end + 0.5, 0.5)
    )
    return available, example_end, example_pushes, is_fast


@app.cell
def _(
    available,
    draw_probabilities,
    draw_pushes_raster,
    example_end,
    example_pushes,
    is_fast,
    plt,
):
    # Top: the pushes. Middle: the probability that each box is the one with the
    # fast schedule, which changes at each push. Bottom: the probability that a
    # reward is waiting at each box, which rises with the time since the box was
    # last pushed and drops to 0 when it is pushed.
    _fig, (_top, _middle, _bottom) = plt.subplots(
        3,
        1,
        figsize=(12, 7),
        sharex=True,
        height_ratios=[1, 2, 2],
        layout="constrained",
    )
    draw_pushes_raster(example_pushes, _top)
    _handles = draw_probabilities(is_fast, _middle, "probability", stepped=True)
    draw_probabilities(available, _bottom, "reward available")
    _middle.set(ylabel=r"$\hat{P}$(box is the fast one)")
    _bottom.set(
        ylabel=r"$\hat{P}$(reward is waiting)", xlabel="time (s)", xlim=(0, example_end)
    )
    for _ax in (_top, _middle, _bottom):
        _ax.spines[["top", "right"]].set_visible(False)
    _fig.align_ylabels()
    _fig.legend(
        _handles.values(),
        [f"{box} box" for box in _handles],
        loc="outside upper right",
        ncols=3,
        frameon=False,
    )
    _fig
    return


@app.cell
def _(
    available,
    draw_probabilities,
    draw_push_outcomes,
    example_end,
    example_pushes,
    is_fast,
    outcome_handles,
    plt,
):
    # The same figure without the row of pushes. Each push is a triangle on the
    # line of the box that was pushed, at the probability the push left that box
    # with, filled if it was rewarded. A push moves all three lines, and only the
    # pushed box's line gets the triangle.
    _after_push = is_fast[is_fast["time"] > 0]
    _on_line = example_pushes.merge(
        _after_push[["push #", "box", "probability"]], on=["push #", "box"]
    )

    _fig, (_top, _bottom) = plt.subplots(
        2, 1, figsize=(12, 6), sharex=True, layout="constrained"
    )
    _handles = draw_probabilities(is_fast, _top, "probability", stepped=True)
    draw_push_outcomes(_on_line, _top, "probability")
    draw_probabilities(available, _bottom, "reward available")
    _top.set(ylabel=r"$\hat{P}$(box is the fast one)")
    _bottom.set(
        ylabel=r"$\hat{P}$(reward is waiting)", xlabel="time (s)", xlim=(0, example_end)
    )
    for _ax in (_top, _bottom):
        _ax.spines[["top", "right"]].set_visible(False)
    _fig.align_ylabels()
    _outcomes = outcome_handles()
    _fig.legend(
        [*_handles.values(), _outcomes[True], _outcomes[False]],
        [*(f"{box} box" for box in _handles), "rewarded", "unrewarded"],
        loc="outside upper right",
        ncols=5,
        frameon=False,
    )
    _fig
    return


@app.cell
def _(assignment_beliefs, pushes):
    # The observer's belief at every push of the monkeys' blocks with exponential
    # schedules.
    monkey_pushes = pushes[
        pushes["subject"].isin(["dylan", "marco", "viktor"]) & (pushes["shape"] == 1)
    ]
    monkey_beliefs = assignment_beliefs(monkey_pushes)
    return monkey_beliefs, monkey_pushes


@app.cell
def _(belief_measures, means_over_blocks, monkey_beliefs, sliding_means):
    # Three numbers per push: the probability of the true assignment and the
    # entropy just after the push, and the information the push gave. Each is
    # averaged over the pushes in a 60 s window moved in 10 s steps through the
    # first 15 minutes of a block, then over a monkey's blocks. A block counts in
    # a window only if it has a push there.
    _measures = ["true probability", "entropy", "information gain"]
    mean_measures = means_over_blocks(
        sliding_means(belief_measures(monkey_beliefs), _measures, end=900),
        _measures,
        by=["subject", "window centre"],
    )
    return (mean_measures,)


@app.cell
def _(draw_subject_means, mean_measures, plt):
    # How the observer's belief develops over a block, for each monkey: the
    # probability it gives the true assignment, its entropy, and the information
    # gained at a push.
    _fig, _axes = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
    _labels = {
        "true probability": r"$\hat{P}$(true assignment)",
        "entropy": "entropy (bits)",
        "information gain": "information gain per push (bits)",
    }
    for _ax, (_column, _label) in zip(_axes, _labels.items()):
        _handles = draw_subject_means(mean_measures, _ax, _column)
        _ax.set(xlabel="time (s)", ylabel=_label, xlim=(0, 900))
        _ax.set_xticks(range(0, 901, 300))
        _ax.set_ylim(bottom=0)
        _ax.spines[["top", "right"]].set_visible(False)
    _axes[0].set_ylim(0, 1)
    _fig.legend(
        _handles.values(),
        [subject[0].upper() for subject in _handles],
        loc="outside upper right",
        ncols=3,
        frameon=False,
    )
    _fig
    return


@app.cell
def _(
    HandlerTuple,
    PAIRS,
    draw_pair_means,
    means_over_blocks,
    monkey_beliefs,
    order_beliefs,
    plt,
    sliding_means,
):
    # The belief about the assignment taken apart into its three pairs of boxes:
    # the probability, just after each push, that the observer has the two boxes
    # of a pair in their true order. One half is knowing nothing about the pair.
    # It is averaged over windows and blocks as the measures above are.
    _means = means_over_blocks(
        sliding_means(order_beliefs(monkey_beliefs), PAIRS, end=900),
        PAIRS,
        by=["subject", "window centre"],
    )

    _fig, _axes = plt.subplots(
        1, 3, figsize=(14, 4.2), sharey=True, layout="constrained"
    )
    for _ax, (_subject, _of_subject) in zip(_axes, _means.groupby("subject")):
        _handles = draw_pair_means(_of_subject, _ax)
        _ax.set_title(
            _subject[0].upper(), loc="left", x=0.008, color="0.6", fontsize="medium"
        )
        _ax.set(xlabel="time (s)", xlim=(0, 900), ylim=(0.5, 1))
        _ax.set_xticks(range(0, 901, 300))
        _ax.spines[["top", "right"]].set_visible(False)
    _axes[0].set(ylabel=r"$\hat{P}$(pair in true order)")
    _fig.legend(
        _handles.values(),
        _handles.keys(),
        loc="outside upper right",
        ncols=3,
        handler_map={tuple: HandlerTuple(ndivide=None)},
        frameon=False,
    )
    _fig
    return


@app.cell
def _(
    draw_reward_expectations,
    monkey_beliefs,
    monkey_pushes,
    plt,
    reward_expectations,
):
    # The pushes at which the observer was confidently wrong about the box it saw
    # pushed: just before the push it gave at least 0.7 to one schedule that the
    # box does not have. Each is drawn at the reward probability the observer
    # expected and at the real one, which is what the visual cue shows. Both come
    # from the time the box had waited, and differ only in the schedule.
    _expected = reward_expectations(monkey_beliefs, monkey_pushes)
    _mistaken = _expected[_expected["mistaken probability"] >= 0.7]

    _fig, _axes = plt.subplots(
        1, 3, figsize=(13, 5), sharex=True, sharey=True, layout="constrained"
    )
    for _ax, (_subject, _of_subject) in zip(_axes, _mistaken.groupby("subject")):
        _boxes = draw_reward_expectations(_of_subject, _ax)
        _ax.set_title(
            _subject[0].upper(), loc="left", x=0.008, color="0.6", fontsize="medium"
        )
        _ax.set(xlabel="believed reward probability")
        _ax.spines[["top", "right"]].set_visible(False)
    _axes[0].set(ylabel="real reward probability")
    _fig.legend(
        _boxes.values(),
        [f"{box} box" for box in _boxes],
        loc="outside upper right",
        ncols=3,
        handletextpad=0.1,
        frameon=False,
    )
    _fig
    return


@app.cell
def _(
    best_box_disagreements,
    best_boxes,
    draw_subject_table,
    made,
    monkey_beliefs,
    plt,
):
    # Which box the monkeys go to when the real reward probabilities, which the cue
    # shows, and the observer's believed ones disagree about the best box. Only
    # the pushes at which the monkey switched boxes are counted, and only where
    # each side has one best box. The gap is how much better the chosen box was
    # than the other side's best, by the side the monkey went with. A few choices
    # go to the third box, so the two percentages do not quite add up to 100.
    # Each number is the mean over a monkey's disagreements.
    _disagreements = best_box_disagreements(best_boxes(monkey_beliefs, made))
    _summary = (
        _disagreements.assign(
            **{
                "% chose cue": 100 * _disagreements["chose real"],
                "% chose belief": 100 * _disagreements["chose believed"],
            }
        )
        .groupby("subject")[["% chose cue", "% chose belief", "gap"]]
        .mean()
        .reset_index()
    )
    for _column in ["% chose cue", "% chose belief"]:
        _summary[_column] = _summary[_column].map("{:.0f}%".format)
    _summary["gap"] = _summary["gap"].map("{:.3f}".format)

    _fig, _ax = plt.subplots(figsize=(7.2, 2.3), layout="constrained")
    _table = draw_subject_table(_summary, _ax)
    _table.auto_set_font_size(False)
    _table.set_fontsize(13)
    _table.scale(1, 2.1)
    _fig
    return


@app.cell
def _(
    choice_beliefs,
    choice_shares,
    draw_belief_choices,
    monkey_beliefs,
    monkey_pushes,
    plt,
):
    # How often a monkey pushes a box, against the observer's belief just before
    # the push that the box is the fast, the medium or the slow one. The colour is
    # the box the belief is about. At every push each of the three boxes has the
    # three beliefs, and each of those nine counts once in its belief's range, as
    # pushed or not: one box in three is pushed, so one third is no relation. The
    # beliefs are grouped in ten equal ranges and drawn at the middle of each, and
    # the plots show the upper half of them. A share is over all of a monkey's
    # pushes, pooled across blocks, with a band of one standard error that treats
    # them as independent.
    _shares = choice_shares(
        choice_beliefs(monkey_beliefs, monkey_pushes), by=["subject"]
    )

    _fig, _axes = plt.subplots(
        1, 3, figsize=(13, 4.4), sharex=True, sharey=True, layout="constrained"
    )
    for _ax, (_subject, _of_subject) in zip(_axes, _shares.groupby("subject")):
        _handles = draw_belief_choices(_of_subject, _ax)
        _ax.set_title(
            _subject[0].upper(), loc="left", x=0.008, color="0.6", fontsize="medium"
        )
        _ax.set(xlabel="belief", ylim=(0, 0.6), xlim=(0.5, 1))
        _ax.spines[["top", "right"]].set_visible(False)
    _axes[0].set(ylabel="P(push box)")
    _fig.legend(
        _handles.values(),
        [rf"$\hat{{P}}$({box})" for box in _handles],
        loc="outside upper right",
        ncols=3,
        frameon=False,
    )
    _fig
    return


if __name__ == "__main__":
    app.run()
