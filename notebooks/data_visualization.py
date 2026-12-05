import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    from foraging.data import exclude, load_data
    from foraging.rates import sliding_rates
    from foraging.shares import box_shares

    return box_shares, exclude, load_data, mo, sliding_rates


@app.cell
def _(exclude, load_data, mo):
    data_dir = mo.notebook_dir().parent / "data" / "experiments" / "angelaki"
    pushes, issues = load_data(data_dir)
    pushes, exclusions = exclude(pushes)
    return exclusions, issues, pushes


@app.cell
def _(pushes):
    pushes
    return


@app.cell
def _(issues):
    issues
    return


@app.cell
def _(exclusions):
    exclusions
    return


@app.cell
def _():
    import matplotlib.pyplot as plt
    from matplotlib.transforms import ScaledTranslation

    from foraging.plots import (
        draw_matching,
        draw_pushes_raster,
        draw_pushes_violin,
        draw_rates,
        draw_reward_intervals,
    )

    return (
        ScaledTranslation,
        draw_matching,
        draw_pushes_raster,
        draw_pushes_violin,
        draw_rates,
        draw_reward_intervals,
        plt,
    )


@app.cell
def _(ScaledTranslation):
    def box_labels(rows):
        """Name each box in the rows with its schedule, as in "fast (15 s)".

        Args:
            rows: Rows of `pushes` in which each box has one schedule.

        Returns:
            A dict from box to its label, in box order.

        Raises:
            ValueError: If a box has more than one schedule in the rows.
        """
        schedules = rows.groupby("box", observed=True)["schedule"].unique()
        mixed = [box for box, values in schedules.items() if len(values) > 1]
        if mixed:
            raise ValueError(f"more than one schedule in the rows for {mixed}")
        return {box: f"{box} ({values[0]:g} s)" for box, values in schedules.items()}

    def add_header(ax, title, handles, labels):
        """Put a grey title and a legend on one line above a plot.

        The title starts 2 mm right of the y axis and the legend ends where the x
        axis does, 5 points above the plot whatever its height.

        Args:
            ax: The `Axes` to put them on.
            title: The title.
            handles: The legend's handles, from left to right.
            labels: Their labels.
        """
        ax.set_title(title, loc="left", x=0.008, color="0.6", fontsize="medium", pad=7)
        ax.legend(
            handles,
            labels,
            loc="lower right",
            bbox_to_anchor=(1, 1),
            bbox_transform=ax.transAxes
            + ScaledTranslation(0, 5 / 72, ax.figure.dpi_scale_trans),
            borderaxespad=0,
            borderpad=0,
            ncols=len(handles),
            frameon=False,
        )

    return add_header, box_labels


@app.cell
def _(box_labels, draw_pushes_violin, plt, pushes):
    # The monkeys' push intervals in blocks with exponential schedules, pooled over
    # stimulus reliability, on a linear and on a log axis. A box's first push is
    # timed from the start of the block, so it is left out, and so are intervals
    # over 60 s.
    _rows = pushes[
        pushes["subject"].isin(["dylan", "marco", "viktor"])
        & (pushes["shape"] == 1)
        & (pushes["push # by box"] > 1)
        & (pushes["push intervals"] <= 60)
    ]
    _labels = box_labels(_rows)

    _fig, _axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for _ax, _log_scale in zip(_axes, [False, True]):
        _handles = draw_pushes_violin(
            _rows, _ax, "push intervals", log_scale=_log_scale
        )
        _initials = [label.get_text()[0].upper() for label in _ax.get_xticklabels()]
        _ax.set_xticks(_ax.get_xticks(), _initials)
        _ax.set(xlabel="subject", ylabel="push interval (s)")
        _ax.spines[["top", "right"]].set_visible(False)
    _fig.legend(
        [_handles[box] for box in _labels],
        _labels.values(),
        loc="outside upper center",
        ncols=3,
        frameon=False,
    )
    _fig
    return


@app.cell
def _(add_header, box_labels, draw_pushes_raster, plt, pushes):
    # The pushes in the first two minutes of one of Viktor's blocks, joined in time
    # order.
    _rows = pushes[
        (pushes["subject"] == "viktor")
        & (pushes["session"] == 20221011)
        & (pushes["block"] == 3)
        & (pushes["push times"] <= 120)
    ]
    _labels = box_labels(_rows)

    _fig, _ax = plt.subplots(figsize=(10, 2.5), layout="constrained")
    _boxes, _outcomes = draw_pushes_raster(_rows, _ax)
    _ax.set(xlabel="time (s)", xlim=(0, 120))
    _ax.spines[["top", "right"]].set_visible(False)
    add_header(
        _ax,
        "example block",
        [*(_boxes[box] for box in _labels), _outcomes[True], _outcomes[False]],
        [*_labels.values(), "rewarded", "unrewarded"],
    )
    _fig
    return


@app.cell
def _(add_header, box_labels, draw_rates, mo, plt, pushes, sliding_rates):
    # Each monkey's push rate (top) and reward rate (bottom) at each box over the
    # first 15 minutes of blocks with exponential schedules: its pushes, and its
    # rewarded pushes, in a 60 s window moved in 10 s steps, per second of clock time.
    # The pushes that `exclude` removed count as never made, and a block gives a box
    # rates only if it has pushes left at that box. Each line is the mean over
    # blocks, with a band of one standard error on either side.
    _rows = pushes[
        pushes["subject"].isin(["dylan", "marco", "viktor"]) & (pushes["shape"] == 1)
    ]
    _rates = sliding_rates(_rows, width=60, step=10)
    # Only the windows centred on the x axis, which ends at 900 s, set the y limits.
    _rates = _rates[_rates["window centre"] <= 900]
    _mean_rates = (
        _rates.groupby(["subject", "box", "window centre"], observed=True)
        .agg(
            **{
                "push rate": ("push rate", "mean"),
                "push rate sem": ("push rate", "sem"),
                "reward rate": ("reward rate", "mean"),
                "reward rate sem": ("reward rate", "sem"),
            }
        )
        .reset_index()
    )
    _labels = box_labels(_rows)

    _figures = []
    for _subject, _subject_rates in _mean_rates.groupby("subject"):
        _fig, (_top, _bottom) = plt.subplots(
            2, 1, figsize=(10, 5), sharex=True, layout="constrained"
        )
        _handles = draw_rates(_subject_rates, _top, "push rate")
        draw_rates(_subject_rates, _bottom, "reward rate")
        _top.set(ylabel="push rate (per s)")
        _bottom.set(ylabel="reward rate (per s)", xlabel="time (s)", xlim=(0, 900))
        for _ax in (_top, _bottom):
            _ax.set_ylim(bottom=0)
            _ax.spines[["top", "right"]].set_visible(False)
        _fig.align_ylabels()
        add_header(_top, _subject, [_handles[box] for box in _labels], _labels.values())
        _figures.append(_fig)
    mo.vstack(_figures)
    return


@app.cell
def _(box_labels, draw_reward_intervals, plt, pushes):
    # Each monkey's pushes in blocks with exponential schedules, at the reward
    # interval that decided the push and the time since the previous push at the
    # same box. A box's first push in a block is left out: its reward interval was
    # drawn when the block started, and the files of these blocks do not record it.
    # Both axes end at 120 s, and a push beyond that is not drawn.
    _rows = pushes[
        pushes["subject"].isin(["dylan", "marco", "viktor"])
        & (pushes["shape"] == 1)
        & (pushes["push # by box"] > 1)
    ]
    _labels = box_labels(_rows)

    _fig, _axes = plt.subplots(
        1, 3, figsize=(12, 4.6), sharex=True, sharey=True, layout="constrained"
    )
    for _ax, (_subject, _subject_rows) in zip(_axes, _rows.groupby("subject")):
        _handles = draw_reward_intervals(_subject_rows, _ax, limit=120)
        _ax.set_title(_subject, loc="left", x=0.008, color="0.6", fontsize="medium")
        _ax.set_xticks(range(0, 121, 30))
        _ax.set_yticks(range(0, 121, 30))
        _ax.set(xlabel="reward interval (s)")
        _ax.spines[["top", "right"]].set_visible(False)
    _axes[0].set(ylabel="push interval (s)")
    _fig.legend(
        [_handles[box] for box in _labels],
        _labels.values(),
        loc="outside upper center",
        ncols=3,
        frameon=False,
    )
    _fig
    return


@app.cell
def _(box_labels, box_shares, draw_matching, plt, pushes):
    # The matching law for each monkey in blocks with exponential schedules: each
    # box's share of a block's pushes against its share of the rewards obtained in
    # the block. A small point is one box in one block, and a large dot is a box's
    # mean over blocks, each block counting equally. An open diamond on the x axis
    # marks the share of the rewards that a box's schedule offers. Only the pushes
    # that `exclude` kept are counted. Both axes end at 0.8.
    _rows = pushes[
        pushes["subject"].isin(["dylan", "marco", "viktor"]) & (pushes["shape"] == 1)
    ]
    _shares = box_shares(_rows)
    _means = (
        _shares.groupby(["subject", "box"], observed=True)[
            ["reward share", "push share", "programmed share"]
        ]
        .mean()
        .reset_index()
    )
    _labels = box_labels(_rows)

    _fig, _axes = plt.subplots(
        1, 3, figsize=(12, 4.6), sharex=True, sharey=True, layout="constrained"
    )
    for _ax, (_subject, _subject_shares) in zip(_axes, _shares.groupby("subject")):
        _boxes, _programmed = draw_matching(
            _subject_shares, _means[_means["subject"] == _subject], _ax
        )
        _ax.set_title(_subject, loc="left", x=0.008, color="0.6", fontsize="medium")
        _ax.set(xlabel="share of rewards")
        _ax.spines[["top", "right"]].set_visible(False)
        _ax.set_xlim([0, 0.8])
        _ax.set_ylim([0, 0.8])
    _axes[0].set(ylabel="share of pushes")
    _fig.legend(
        [*(_boxes[box] for box in _labels), _programmed],
        [*_labels.values(), "programmed"],
        loc="outside upper center",
        ncols=4,
        frameon=False,
    )
    _fig
    return


if __name__ == "__main__":
    app.run()
