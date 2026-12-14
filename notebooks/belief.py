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
    from matplotlib.transforms import ScaledTranslation

    from foraging.analysis import (
        box_returns,
        means_by_range,
        means_over_blocks,
        sliding_means,
    )
    from foraging.belief import (
        PAIRS,
        assignment_beliefs,
        belief_measures,
        believed_schedules,
        best_box_disagreements,
        best_boxes,
        choice_beliefs,
        identity_beliefs,
        order_beliefs,
        reward_availability,
        reward_expectations,
        schedule_beliefs,
    )
    from foraging.data import BLOCK, exclude, load_data
    from foraging.plots import (
        draw_belief_choices,
        draw_box_means,
        draw_mistaken_box_means,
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
        BLOCK,
        HandlerTuple,
        PAIRS,
        ScaledTranslation,
        assignment_beliefs,
        belief_measures,
        believed_schedules,
        best_box_disagreements,
        best_boxes,
        box_returns,
        choice_beliefs,
        draw_belief_choices,
        draw_box_means,
        draw_mistaken_box_means,
        draw_pair_means,
        draw_probabilities,
        draw_push_outcomes,
        draw_pushes_raster,
        draw_reward_expectations,
        draw_subject_means,
        draw_subject_table,
        exclude,
        identity_beliefs,
        load_data,
        means_by_range,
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

    # Each push on the line of the box that was pushed, at the probability the
    # push left that box with.
    _after_push = is_fast[is_fast["time"] > 0]
    example_outcomes = example_pushes.merge(
        _after_push[["push #", "box", "probability"]], on=["push #", "box"]
    )

    # The probability that a reward is waiting at each box, every half second.
    available = reward_availability(
        _beliefs, made, np.arange(0, example_end + 0.5, 0.5)
    )
    return available, example_end, example_outcomes, example_pushes, is_fast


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
    example_outcomes,
    is_fast,
    outcome_handles,
    plt,
):
    # The same figure without the row of pushes. Each push is a triangle on the
    # line of the box that was pushed, at the probability the push left that box
    # with, filled if it was rewarded. A push moves all three lines, and only the
    # pushed box's line gets the triangle.
    _fig, (_top, _bottom) = plt.subplots(
        2, 1, figsize=(12, 6), sharex=True, layout="constrained"
    )
    _handles = draw_probabilities(is_fast, _top, "probability", stepped=True)
    draw_push_outcomes(example_outcomes, _top, "probability")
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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Q: why is marco's entropy much lower than dylan's but his IG looks so similar to dylan's?
    A: remember the IG graph is per push, and if marco is making much more pushes than dylan than his total IG will be higher, thus driving entropy way down
    """)
    return


@app.cell
def _(identity_beliefs, means_over_blocks, monkey_beliefs, sliding_means):
    # How well the observer knows each box: the probability, just after each push,
    # that it takes the fast box for the fast one, the medium box for the medium
    # one and the slow box for the slow one. One third is knowing nothing about a
    # box. It is averaged over windows and blocks as the measures above are.
    mean_identities = means_over_blocks(
        sliding_means(
            identity_beliefs(monkey_beliefs), ["identified"], end=900, by=["box"]
        ),
        ["identified"],
        by=["subject", "box", "window centre"],
    )
    return (mean_identities,)


@app.cell
def _(draw_box_means, mean_identities, plt):
    _fig, _axes = plt.subplots(
        1, 3, figsize=(14, 4.2), sharey=True, layout="constrained"
    )
    for _ax, (_subject, _of_subject) in zip(_axes, mean_identities.groupby("subject")):
        _handles = draw_box_means(_of_subject, _ax, "identified")
        _ax.set_title(
            _subject[0].upper(), loc="left", x=0.008, color="0.6", fontsize="medium"
        )
        _ax.set(xlabel="time (s)", xlim=(0, 900), ylim=(0, 1))
        _ax.set_xticks(range(0, 901, 300))
        _ax.spines[["top", "right"]].set_visible(False)
    _axes[0].set(ylabel=r"$\hat{P}$(box correct identity)")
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
def _(choice_beliefs, monkey_beliefs, monkey_pushes):
    # For every push and box, the observer's belief just before the push that the
    # box is the fast, the medium and the slow one, and whether it was pushed.
    choices = choice_beliefs(monkey_beliefs, monkey_pushes)
    return (choices,)


@app.cell
def _(choices, means_by_range, np):
    # How often a monkey pushes a box, against the observer's belief just before
    # the push that the box is the fast, the medium or the slow one. The colour is
    # the box the belief is about. At every push each of the three boxes has the
    # three beliefs, and each of those nine counts once in its belief's range, as
    # pushed or not: one box in three is pushed, so one third is no relation. The
    # beliefs are grouped in ten equal ranges and drawn at the middle of each, and
    # the plots show those above one third. A share is over all of a monkey's
    # pushes, pooled across blocks, with a band of one standard error that treats
    # them as independent.
    push_shares = means_by_range(
        choices,
        "pushed",
        over="belief",
        by=["subject", "believed box"],
        edges=np.linspace(0, 1, 11),
    )
    return (push_shares,)


@app.cell
def _(draw_belief_choices, plt, push_shares):
    _fig, _axes = plt.subplots(
        1, 3, figsize=(13, 4.4), sharex=True, sharey=True, layout="constrained"
    )
    for _ax, (_subject, _of_subject) in zip(_axes, push_shares.groupby("subject")):
        _handles = draw_belief_choices(_of_subject, _ax)
        _ax.set_title(
            _subject[0].upper(), loc="left", x=0.008, color="0.6", fontsize="medium"
        )
        _ax.set(xlabel="belief", ylim=(0, 0.6), xlim=(0.33, 1))
        _ax.spines[["top", "right"]].set_visible(False)
    _axes[0].set(ylabel="P(push box)")
    _fig.legend(
        _handles.values(),
        [rf"$\hat{{P}}$({box} box)" for box in _handles],
        loc="outside upper right",
        ncols=3,
        frameon=False,
    )
    _fig
    return


@app.cell
def _(
    BLOCK,
    believed_schedules,
    box_returns,
    means_by_range,
    monkey_beliefs,
    monkey_pushes,
):
    # Whether a monkey stays away longer from a box that the observer believes is
    # slower, with the box's real identity held fixed. A return is a push at a box
    # after a push at another one, leaving out a box's first push in a block, and
    # its time away is the time since the box was last pushed (`box_returns`). The
    # believed
    # schedule is the one the observer expected of the box just before the return:
    # 15 s if it was sure the box is fast, 35 s if sure it is slow. Along one line
    # the box is really the same, so its cue behaves the same, and only the belief
    # about it changes: a line that rises is time away following the belief, and a
    # flat one is time away that ignores it. The believed schedules are grouped in
    # ranges of 2 s, each drawn at its middle if it holds at least 30 returns, as
    # the mean with a band of one standard error, pooled across blocks. A few
    # returns come after minutes away and weigh heavily on a mean. Confident
    # beliefs come late in a block, which this does not control.
    _returned = box_returns(monkey_pushes)[
        [*BLOCK, "push #", "box position label", "stimulus reliability", "time away"]
    ]
    returns = believed_schedules(monkey_beliefs).merge(_returned)
    _means = means_by_range(
        returns,
        "time away",
        over="believed schedule",
        by=["subject", "box"],
        edges=range(15, 36, 2),
    )
    time_away = _means[_means["rows"] >= 30]
    return returns, time_away


@app.cell
def _(draw_box_means, plt, time_away):
    _fig, _axes = plt.subplots(1, 3, figsize=(13, 4.4), layout="constrained")
    for _ax, (_subject, _of_subject) in zip(_axes, time_away.groupby("subject")):
        _handles = draw_box_means(
            _of_subject, _ax, "time away", x="believed schedule", dots=True
        )
        _ax.set_title(
            _subject[0].upper(), loc="left", x=0.008, color="0.6", fontsize="medium"
        )
        _ax.set(xlabel="believed schedule (s)", xlim=(15, 35))
        _ax.set_xticks(range(15, 36, 5))
        _ax.set_ylim(bottom=0)
        _ax.spines[["top", "right"]].set_visible(False)
    _axes[0].set(ylabel="time away (s)")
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
def _(draw_box_means, means_by_range, plt, returns):
    # The same, apart for the blocks with a visual cue of low reliability (top) and
    # of high reliability (bottom). If the monkeys lean on what a box's history
    # says when the cue is hard to read, the lines should rise more in the top row.
    _means = means_by_range(
        returns,
        "time away",
        over="believed schedule",
        by=["subject", "stimulus reliability", "box"],
        edges=range(15, 36, 2),
    )
    _means = _means[_means["rows"] >= 30]

    _reliabilities = ["low", "high"]
    _fig, _axes = plt.subplots(
        2, 3, figsize=(13, 8), sharex=True, sharey="col", layout="constrained"
    )
    for _row, _reliability in zip(_axes, _reliabilities):
        _of_reliability = _means[_means["stimulus reliability"] == _reliability]
        for _ax, (_subject, _of_subject) in zip(
            _row, _of_reliability.groupby("subject")
        ):
            _handles = draw_box_means(
                _of_subject, _ax, "time away", x="believed schedule", dots=True
            )
            _ax.set_title(
                _subject[0].upper(), loc="left", x=0.008, color="0.6", fontsize="medium"
            )
            _ax.set(xlim=(15, 35), xticks=range(15, 36, 5))
            _ax.spines[["top", "right"]].set_visible(False)
        _row[0].set(ylabel="time away (s)")
        _row[-1].set_title(
            f"{_reliability} reliability", loc="right", color="0.6", fontsize="medium"
        )
    for _ax in _axes[-1]:
        _ax.set(xlabel="believed schedule (s)")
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
def _(BLOCK, box_returns, choices, means_by_range, monkey_pushes, np):
    # The monkeys' behaviour at a box against how well the observer knows the box:
    # its probability, just before a push, that the box is the box it really is.
    # The figure of identification above follows the same probability over time,
    # taken just after each push. One third is knowing nothing about a box, and
    # the probabilities from there to 1 are grouped in eight equal ranges, each
    # kept if it holds at least 30 rows. A box the observer leans the wrong way
    # on, with a probability below one third, is left out. Along
    # one box's line the box is really the same, so its cue behaves the same, and
    # only the belief about it changes. If the monkeys act on what the observer
    # knows, the boxes should be treated alike at the left and apart at the right.
    # Means pool a monkey's pushes across blocks, with a standard error that
    # treats them as independent.
    _identified = choices[choices["believed box"] == choices["box"]].rename(
        columns={"belief": "identified"}
    )
    _edges = np.linspace(1 / 3, 1, 9)

    # How often each box is pushed: at a push each box counts once, as pushed or
    # not, so one third is no preference.
    _pushed = means_by_range(
        _identified, "pushed", over="identified", by=["subject", "box"], edges=_edges
    )
    pushed_by_identity = _pushed[_pushed["rows"] >= 30]

    # How long a box had gone unpushed when the monkey returned to it from another
    # box, leaving out a box's first push in a block. A return after more than
    # 120 s away is left out: such absences come mostly early in a block, when the
    # observer knows little, and a few of them would carry the mean.
    short_returns = box_returns(monkey_pushes, longest=120)[
        [*BLOCK, "push #", "box position label", "time away"]
    ]
    _away = means_by_range(
        _identified.merge(short_returns),
        "time away",
        over="identified",
        by=["subject", "box"],
        edges=_edges,
    )
    away_by_identity = _away[_away["rows"] >= 30]
    return away_by_identity, pushed_by_identity, short_returns


@app.cell
def _(away_by_identity, draw_box_means, plt, pushed_by_identity):
    # Top: the time away before a return. Bottom: how often a box is pushed.
    _fig, _axes = plt.subplots(2, 3, figsize=(13, 8), sharex=True, layout="constrained")
    _rows = {"time away": away_by_identity, "pushed": pushed_by_identity}
    for _row, (_column, _means) in zip(_axes, _rows.items()):
        for _ax, (_subject, _of_subject) in zip(_row, _means.groupby("subject")):
            _handles = draw_box_means(
                _of_subject, _ax, _column, x="identified", dots=True
            )
            _ax.set_title(
                _subject[0].upper(), loc="left", x=0.008, color="0.6", fontsize="medium"
            )
            _ax.set(xlim=(1 / 3, 1))
            _ax.spines[["top", "right"]].set_visible(False)
    _axes[0, 0].set(ylabel="time away (s)")
    _axes[1, 0].set(ylabel="P(push box)")
    for _ax in _axes[1]:
        _ax.set(xlabel=r"$\hat{P}$(box correct identity)", ylim=(0, 0.6))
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
    choices,
    draw_mistaken_box_means,
    means_by_range,
    np,
    plt,
    short_returns,
):
    # The same two behaviours against the observer being wrong about a box: its
    # probability, just before a push, that the box is one of the two boxes it is
    # not. A colour is the box as it really is, and a line style the box it is
    # taken for, so each box has two lines. One third is knowing nothing, and the
    # probabilities from there to 1 are grouped and averaged as above. Along a
    # line the box is really the same and the observer grows surer of one wrong
    # answer. Top: the time away before a return of up to 120 s. Bottom: how often
    # a box is pushed.
    _mistaken = choices[choices["believed box"] != choices["box"]].rename(
        columns={"belief": "mistaken"}
    )
    _rows = {"time away": _mistaken.merge(short_returns), "pushed": _mistaken}

    _fig, _axes = plt.subplots(2, 3, figsize=(13, 8), sharex=True, layout="constrained")
    for _row, (_column, _values) in zip(_axes, _rows.items()):
        _means = means_by_range(
            _values,
            _column,
            over="mistaken",
            by=["subject", "box", "believed box"],
            edges=np.linspace(1 / 3, 1, 9),
        )
        _means = _means[_means["rows"] >= 30]
        for _ax, (_subject, _of_subject) in zip(_row, _means.groupby("subject")):
            _boxes, _believed = draw_mistaken_box_means(
                _of_subject, _ax, _column, x="mistaken"
            )
            _ax.set_title(
                _subject[0].upper(), loc="left", x=0.008, color="0.6", fontsize="medium"
            )
            _ax.set(xlim=(1 / 3, 1))
            _ax.spines[["top", "right"]].set_visible(False)
    _axes[0, 0].set(ylabel="time away (s)")
    _axes[1, 0].set(ylabel="P(push box)")
    for _ax in _axes[1]:
        _ax.set(xlabel=r"$\hat{P}$(box taken for another)", ylim=(0, 0.6))
    _fig.legend(
        [*_boxes.values(), *_believed.values()],
        [
            *(f"{box} box" for box in _boxes),
            *(f"taken for {box}" for box in _believed),
        ],
        loc="outside upper right",
        ncols=6,
        frameon=False,
    )
    _fig
    return


@app.cell
def _(
    ScaledTranslation,
    away_by_identity,
    draw_box_means,
    draw_probabilities,
    draw_push_outcomes,
    draw_subject_means,
    example_end,
    example_outcomes,
    is_fast,
    mean_identities,
    mean_measures,
    mo,
    outcome_handles,
    plt,
    pushed_by_identity,
):
    # The figures above as the rows of one: (a) the example block's beliefs with
    # its pushes on the lines, (b) the three measures of the belief over time, with
    # a line per monkey, (c) how well each box is identified over time, and
    # against how well it is identified, (d) how often a box is pushed and (e) the
    # time away from it. In c to e each monkey has a column, headed by its initial
    # above c. The box colours are named once, above the figure, for the boxes as
    # they really are. The figure is drawn, saved and shown at one text size, so
    # the cell shows the saved file.
    _subjects = ["dylan", "marco", "viktor"]

    def _letter(ax, letter):
        """Put a bold panel letter left of a plot's y axis and above its top.

        Args:
            ax: The `Axes` to letter.
            letter: The letter.
        """
        ax.text(
            0,
            1,
            letter,
            transform=ax.transAxes
            + ScaledTranslation(-0.85, 0.12, ax.figure.dpi_scale_trans),
            fontsize=20,
            fontweight="bold",
        )

    def _above(ax, handles, labels):
        """Put a legend on one line above a plot, ending at its right edge.

        Args:
            ax: The `Axes` to put it on.
            handles: The legend's handles, from left to right.
            labels: Their labels.
        """
        legend = ax.legend(
            handles,
            labels,
            loc="lower right",
            bbox_to_anchor=(1, 1),
            borderaxespad=0.3,
            borderpad=0,
            ncols=len(handles),
            frameon=False,
        )
        # It may be wider than its plot, which must not shrink to make room.
        legend.set_in_layout(False)

    with plt.rc_context({"font.size": 14}):
        _fig = plt.figure(figsize=(14.4, 19), layout="constrained")
        _grid = _fig.add_gridspec(5, 3, height_ratios=[2.6, 3, 3, 3, 3])

        _a = _fig.add_subplot(_grid[0, :])
        _boxes = draw_probabilities(is_fast, _a, "probability", stepped=True)
        draw_push_outcomes(example_outcomes, _a, "probability")
        _a.set(
            ylabel=r"$\hat{P}$(box is the fast one)",
            xlabel="time (s)",
            xlim=(0, example_end),
        )
        _a.set_title("example block", loc="left", x=0.008, color="0.6", pad=7)
        _outcomes = outcome_handles()
        _above(_a, [_outcomes[True], _outcomes[False]], ["rewarded", "unrewarded"])
        _letter(_a, "a")

        _measures = {
            "true probability": r"$\hat{P}$(true assignment)",
            "entropy": "entropy (bits)",
            "information gain": "information gain (bits)",
        }
        _b = [_fig.add_subplot(_grid[1, _column]) for _column in range(3)]
        for _ax, (_measure, _label) in zip(_b, _measures.items()):
            _monkeys = draw_subject_means(mean_measures, _ax, _measure)
            _ax.set(ylabel=_label, xlim=(0, 900), xticks=range(0, 901, 300))
            _ax.set_ylim(bottom=0)
        _b[0].set_ylim(0, 1)
        _above(_b[2], _monkeys.values(), [name[0].upper() for name in _monkeys])

        _c, _d, _e = [], [], []
        for _column, _subject in enumerate(_subjects):
            _ax = _fig.add_subplot(_grid[2, _column], sharey=_c[0] if _c else None)
            draw_box_means(
                mean_identities[mean_identities["subject"] == _subject],
                _ax,
                "identified",
            )
            _ax.set_title(_subject[0].upper(), loc="left", x=0.008, color="0.6", pad=7)
            _ax.set(xlim=(0, 900), xticks=range(0, 901, 300), ylim=(0, 1))
            _c.append(_ax)

            _ax = _fig.add_subplot(_grid[3, _column], sharey=_d[0] if _d else None)
            draw_box_means(
                pushed_by_identity[pushed_by_identity["subject"] == _subject],
                _ax,
                "pushed",
                x="identified",
                dots=True,
            )
            _ax.set(xlim=(1 / 3, 1), ylim=(0, 0.6))
            _d.append(_ax)

            _ax = _fig.add_subplot(_grid[4, _column])
            draw_box_means(
                away_by_identity[away_by_identity["subject"] == _subject],
                _ax,
                "time away",
                x="identified",
                dots=True,
            )
            _ax.set(xlim=(1 / 3, 1))
            _e.append(_ax)

        # Each row's axis labels are on its left plot, except that the plots of b
        # show different measures and each has its own y label. The plots of c and
        # of d share a y axis, so only the left one has numbers on it.
        _b[0].set(xlabel="time (s)")
        _c[0].set(ylabel=r"$\hat{P}$(box correct identity)", xlabel="time (s)")
        _identified = r"$\hat{P}$(box correct identity)"
        _d[0].set(ylabel="P(push box)", xlabel=_identified)
        _e[0].set(ylabel="wait time (s)", xlabel=_identified)
        for _ax in [*_c[1:], *_d[1:]]:
            _ax.tick_params(labelleft=False)
        for _row, _name in zip([_b, _c, _d, _e], "bcde"):
            _letter(_row[0], _name)

        for _ax in _fig.axes:
            _ax.spines[["top", "right"]].set_visible(False)
        _fig.align_ylabels([_a, _b[0], _c[0], _d[0], _e[0]])
        _fig.legend(
            _boxes.values(),
            [f"{box} box" for box in _boxes],
            loc="outside upper right",
            ncols=3,
            frameon=False,
        )

        _folder = mo.notebook_dir().parent / "figures"
        _folder.mkdir(exist_ok=True)
        _fig.savefig(_folder / "belief.pdf")
        _fig.savefig(_folder / "belief.png", dpi=300)
    plt.close(_fig)
    mo.image(_folder / "belief.png")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Figure 2. An ideal observer's beliefs about the boxes, and how the monkeys' pushes relate to them.**
    The observer knows a block's three schedules (15, 21 and 35 s) but not which box has which. It starts each block with a uniform prior over all six possible assignments of schedules to boxes and updates its belief after the outcome of each push it sees. Colors mark the boxes by their true schedule: fast (15 s), medium (21 s) and slow (35 s).
    **(a)** The first five minutes of one of monkey V's blocks. Each line is the observer's probability that a box is the fast one, which changes at every push. Each triangle is a push, drawn on the line of the box that was pushed at the probability the push left it with, filled if it was rewarded and open if not.
    **(b)** The observer's belief over the first 15 minutes of a block, for each monkey: the probability it gives the true assignment (left), the entropy of its belief over the six assignments (middle) and the information gained at a push, which is the Kullback-Leibler divergence of the belief after the push from the belief before it (right). Each quantity is taken at every push, averaged over the pushes in a 60 s window moved in 10 s steps within a block, and then over blocks. Lines are means over the blocks with a push in the window and bands are ± 1 s.e.m.
    **(c)** The observer's probability of correctly identifying the box's true schedule, computed and averaged as in (b).
    **(d)** How often a box is pushed, against the observer's probability, just before the push, that the box has the correct identity. A probability of one third means complete ignorance about the box. At a push each box enters once, as pushed or not, unless its probability is below one third, where the observer leans toward a wrong identity. Probabilities from one third to one are binned into eight equal buckets, and a bucket with fewer than 30 pushes is not shown. Points are shares over all of a monkey's pushes, pooled across blocks, and bands are ± 1 s.e.m., treating pushes as independent.
    **(e)** The time a subject waits to push the box again, against the same probability, binned in the same way. A box's first push in a block, waits longer than 120 s, and consecutive pushes at the same box, are omitted. Points are means over all of a monkey's returns, pooled across blocks, and bands are ± 1 s.e.m. The y axis differs between monkeys and does not start at zero.
    """)
    return


if __name__ == "__main__":
    app.run()
