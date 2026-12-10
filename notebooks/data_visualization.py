import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    from foraging.analysis import box_shares, sliding_rates
    from foraging.data import exclude, load_data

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
    from matplotlib.transforms import ScaledTranslation, blended_transform_factory

    from foraging.plots import (
        draw_box_means,
        draw_matching,
        draw_pushes_raster,
        draw_pushes_violin,
        draw_reward_intervals,
    )

    return (
        ScaledTranslation,
        blended_transform_factory,
        draw_matching,
        draw_pushes_raster,
        draw_pushes_violin,
        draw_box_means,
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

    def add_header(ax, title, handles, labels, symbol_gap=0.8):
        """Put a grey title and a legend on one line above a plot.

        The title starts just right of the y axis and the legend ends where the x
        axis does, 5 points above the plot whatever its height.

        Args:
            ax: The `Axes` to put them on.
            title: The title.
            handles: The legend's handles, from left to right.
            labels: Their labels.
            symbol_gap: The space between a symbol and its label, in units of the
                font size. A marker is narrower than a line, so it needs less.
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
            handletextpad=symbol_gap,
            frameon=False,
        )

    return add_header, box_labels


@app.cell
def _(box_labels, box_shares, pushes, sliding_rates):
    # The tables behind the figures of the monkeys' blocks with exponential
    # schedules.
    monkey_pushes = pushes[
        pushes["subject"].isin(["dylan", "marco", "viktor"]) & (pushes["shape"] == 1)
    ]
    box_names = box_labels(monkey_pushes)
    # Each monkey is named in the figures by its initial.
    initials = {
        subject: subject[0].upper()
        for subject in sorted(monkey_pushes["subject"].unique())
    }
    # A box's first push in a block has no earlier push at that box to be timed
    # from, and the files of these blocks do not record its reward interval.
    repeated_pushes = monkey_pushes[monkey_pushes["push # by box"] > 1]

    # Each monkey's push rate and reward rate at each box over the first 15 minutes
    # of a block: its pushes, and its rewarded pushes, in a 60 s window moved in
    # 10 s steps, per second of clock time. The pushes that `exclude` removed count
    # as never made, and a block gives a box rates only if it has pushes left at
    # that box. The mean is over blocks, with its standard error.
    _rates = sliding_rates(monkey_pushes, width=60, step=10)
    # The figures show the first 900 s, so later windows are left out here, where
    # they would otherwise stretch the y axes.
    _rates = _rates[_rates["window centre"] <= 900]
    # Accuracy is the share of a box's pushes in a window that were rewarded: its
    # reward rate over its push rate. A block has none in a window without a push at
    # the box, and it is left out of that window's mean, so the number of blocks
    # behind a mean changes over time.
    _rates = _rates.assign(
        accuracy=(_rates["reward rate"] / _rates["push rate"]).where(
            _rates["push rate"] > 0
        )
    )
    mean_rates = (
        _rates.groupby(["subject", "box", "window centre"], observed=True)
        .agg(
            **{
                "push rate": ("push rate", "mean"),
                "push rate sem": ("push rate", "sem"),
                "reward rate": ("reward rate", "mean"),
                "reward rate sem": ("reward rate", "sem"),
                "accuracy": ("accuracy", "mean"),
                "accuracy sem": ("accuracy", "sem"),
            }
        )
        .reset_index()
    )

    # Each box's share of a block's pushes and of the rewards obtained in it, and
    # each monkey's mean over blocks, each block counting equally. Only the pushes
    # made more than 450 s into a block are counted, and of those only the ones
    # that `exclude` kept. A block without such a push has no shares.
    shares = box_shares(monkey_pushes[monkey_pushes["push times"] > 450])
    mean_shares = (
        shares.groupby(["subject", "box"], observed=True)[
            ["reward share", "push share", "programmed share"]
        ]
        .mean()
        .reset_index()
    )

    # The pushes of the example block: the first two minutes of one of Viktor's.
    example_pushes = pushes[
        (pushes["subject"] == "viktor")
        & (pushes["session"] == 20221011)
        & (pushes["block"] == 3)
        & (pushes["push times"] <= 120)
    ]
    return (
        box_names,
        example_pushes,
        initials,
        mean_rates,
        mean_shares,
        repeated_pushes,
        shares,
    )


@app.cell
def _(box_names, draw_pushes_violin, initials, plt, repeated_pushes):
    # The monkeys' push intervals in blocks with exponential schedules, pooled over
    # stimulus reliability, on a linear and on a log axis. A box's first push is
    # timed from the start of the block, so it is left out, and so are intervals
    # over 60 s.
    _rows = repeated_pushes[repeated_pushes["push intervals"] <= 60]

    _fig, _axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for _ax, _log_scale in zip(_axes, [False, True]):
        _handles = draw_pushes_violin(
            _rows, _ax, "push intervals", log_scale=_log_scale
        )
        _ax.set_xticks(
            _ax.get_xticks(),
            [initials[label.get_text()] for label in _ax.get_xticklabels()],
        )
        _ax.set(xlabel="subject", ylabel="push interval (s)")
        _ax.spines[["top", "right"]].set_visible(False)
    _fig.legend(
        [_handles[box] for box in box_names],
        box_names.values(),
        loc="outside upper center",
        ncols=3,
        frameon=False,
    )
    _fig
    return


@app.cell
def _(add_header, box_names, draw_pushes_raster, example_pushes, plt):
    # The pushes of the example block, joined in time order.
    _fig, _ax = plt.subplots(figsize=(10, 2.5), layout="constrained")
    _boxes, _outcomes = draw_pushes_raster(example_pushes, _ax)
    _ax.set(xlabel="time (s)", xlim=(0, 120))
    _ax.spines[["top", "right"]].set_visible(False)
    add_header(
        _ax,
        "example block",
        [*(_boxes[box] for box in box_names), _outcomes[True], _outcomes[False]],
        [*box_names.values(), "rewarded", "unrewarded"],
        symbol_gap=0.1,
    )
    _fig
    return


@app.cell
def _(add_header, box_names, draw_box_means, initials, mean_rates, mo, plt):
    # Each monkey's push rate (top), reward rate (middle) and accuracy (bottom) at
    # each box over the first 15 minutes of a block. Each line is the mean over
    # blocks, with a band of one standard error on either side.
    _figures = []
    for _subject, _subject_rates in mean_rates.groupby("subject"):
        _fig, (_top, _middle, _bottom) = plt.subplots(
            3, 1, figsize=(10, 7.5), sharex=True, layout="constrained"
        )
        _handles = draw_box_means(_subject_rates, _top, "push rate")
        draw_box_means(_subject_rates, _middle, "reward rate")
        draw_box_means(_subject_rates, _bottom, "accuracy")
        _top.set(ylabel="push rate (s$^{-1}$)", ylim=(0, None))
        _middle.set(ylabel="reward rate (s$^{-1}$)", ylim=(0, None))
        _bottom.set(ylabel="accuracy", ylim=(0, 1), xlabel="time (s)", xlim=(0, 900))
        for _ax in (_top, _middle, _bottom):
            _ax.spines[["top", "right"]].set_visible(False)
        _fig.align_ylabels()
        add_header(
            _top,
            initials[_subject],
            [_handles[box] for box in box_names],
            box_names.values(),
        )
        _figures.append(_fig)
    mo.vstack(_figures)
    return


@app.cell
def _(box_names, draw_reward_intervals, initials, plt, repeated_pushes):
    # Each monkey's pushes in blocks with exponential schedules, at the reward
    # interval that decided the push and the time since the previous push at the
    # same box. A box's first push in a block is left out: its reward interval was
    # drawn when the block started, and the files of these blocks do not record it.
    # Both axes end at 120 s, and a push beyond that is not drawn.
    _fig, _axes = plt.subplots(
        1, 3, figsize=(12, 4.6), sharex=True, sharey=True, layout="constrained"
    )
    for _ax, (_subject, _subject_rows) in zip(
        _axes, repeated_pushes.groupby("subject")
    ):
        _handles = draw_reward_intervals(_subject_rows, _ax, limit=120)
        _ax.set_title(
            initials[_subject], loc="left", x=0.008, color="0.6", fontsize="medium"
        )
        _ax.set_xticks(range(0, 121, 30))
        _ax.set_yticks(range(0, 121, 30))
        _ax.set(xlabel="reward interval (s)")
        _ax.spines[["top", "right"]].set_visible(False)
    _axes[0].set(ylabel="push interval (s)")
    _fig.legend(
        [_handles[box] for box in box_names],
        box_names.values(),
        loc="outside upper center",
        ncols=3,
        handletextpad=0.1,
        frameon=False,
    )
    _fig
    return


@app.cell
def _(box_names, draw_matching, initials, mean_shares, plt, shares):
    # The matching law for each monkey in blocks with exponential schedules: each
    # box's share of a block's pushes against its share of the rewards obtained in
    # the block, counting only the pushes made more than 450 s into the block. A
    # small point is one box in one block, and a large dot is a box's mean over
    # blocks. An open diamond on the x axis marks the share of the rewards
    # that a box's schedule offers. Both axes end at 0.8.
    _fig, _axes = plt.subplots(
        1, 3, figsize=(12, 4.6), sharex=True, sharey=True, layout="constrained"
    )
    for _ax, (_subject, _subject_shares) in zip(_axes, shares.groupby("subject")):
        _boxes, _programmed = draw_matching(
            _subject_shares, mean_shares[mean_shares["subject"] == _subject], _ax
        )
        _ax.set_title(
            initials[_subject], loc="left", x=0.008, color="0.6", fontsize="medium"
        )
        _ax.set(xlabel="reward fraction")
        _ax.spines[["top", "right"]].set_visible(False)
        _ax.set_xlim([0, 0.8])
        _ax.set_ylim([0, 0.8])
    _axes[0].set(ylabel="push fraction")
    _fig.legend(
        [*(_boxes[box] for box in box_names), _programmed],
        [*box_names.values(), "programmed fraction"],
        loc="outside upper center",
        ncols=4,
        handletextpad=0.1,
        frameon=False,
    )
    _fig
    return


@app.cell
def _(
    ScaledTranslation,
    add_header,
    blended_transform_factory,
    box_names,
    draw_matching,
    draw_pushes_raster,
    draw_pushes_violin,
    draw_box_means,
    draw_reward_intervals,
    example_pushes,
    initials,
    mean_rates,
    mean_shares,
    mo,
    plt,
    repeated_pushes,
    shares,
):
    # The figures above as the panels of one: (a) the example block, (b) the push
    # intervals on a log axis, (c) the push rates over time, (d) the reward interval
    # against the push interval and (e) the matching law. In c to e each monkey has a
    # column, headed by its initial above c. The colours are named once, above the
    # figure. The figure is drawn, saved and shown at one text size, so the cell
    # shows the saved file.
    def _letter(ax, letter, top=None):
        """Put a bold panel letter left of a plot's y axis and above its top.

        Args:
            ax: The `Axes` to letter.
            letter: The letter.
            top: The `Axes` whose top the letter sits above, when another plot in
                the row is taller than `ax`. Defaults to `ax`.
        """
        ax.text(
            0,
            1,
            letter,
            transform=blended_transform_factory(ax.transAxes, (top or ax).transAxes)
            + ScaledTranslation(-0.75, 0.12, ax.figure.dpi_scale_trans),
            fontsize=20,
            fontweight="bold",
        )

    with plt.rc_context({"font.size": 14}):
        _fig = plt.figure(figsize=(14.4, 17), layout="constrained")
        _grid = _fig.add_gridspec(4, 6, height_ratios=[3.2, 2.8, 4.6, 4.6])

        _a = _fig.add_subplot(_grid[0, :3])
        _boxes, _outcomes = draw_pushes_raster(example_pushes, _a)
        _a.set(xlabel="time (s)", xlim=(0, 120))
        # The raster is kept flat, so it is shorter than its row and centred in it.
        _a.set_box_aspect(0.3)
        add_header(
            _a,
            "example block",
            [_outcomes[True], _outcomes[False]],
            ["rewarded", "unrewarded"],
            symbol_gap=0.1,
        )

        _b = _fig.add_subplot(_grid[0, 3:])
        _colours = draw_pushes_violin(
            repeated_pushes[repeated_pushes["push intervals"] <= 60],
            _b,
            "push intervals",
            log_scale=True,
        )
        _b.set_xticks(_b.get_xticks(), initials.values())
        _b.set(ylabel="push interval (s)")
        _letter(_a, "a", top=_b)
        _letter(_b, "b")

        _c, _d, _e = [], [], []
        for _i, _subject in enumerate(initials):
            _columns = slice(2 * _i, 2 * _i + 2)

            _ax = _fig.add_subplot(_grid[1, _columns])
            draw_box_means(
                mean_rates[mean_rates["subject"] == _subject], _ax, "push rate"
            )
            _ax.set_title(initials[_subject], loc="left", x=0.008, color="0.6", pad=7)
            _ax.set(xlim=(0, 900), xticks=range(0, 901, 300))
            _c.append(_ax)

            _ax = _fig.add_subplot(
                _grid[2, _columns],
                sharex=_d[0] if _d else None,
                sharey=_d[0] if _d else None,
            )
            draw_reward_intervals(
                repeated_pushes[repeated_pushes["subject"] == _subject], _ax, limit=120
            )
            _ax.set_xticks(range(0, 121, 30))
            _ax.set_yticks(range(0, 121, 30))
            _d.append(_ax)

            _ax = _fig.add_subplot(
                _grid[3, _columns],
                sharex=_e[0] if _e else None,
                sharey=_e[0] if _e else None,
            )
            _, _programmed = draw_matching(
                shares[shares["subject"] == _subject],
                mean_shares[mean_shares["subject"] == _subject],
                _ax,
            )
            _ax.set(xlim=(0, 0.8), ylim=(0, 0.8))
            _e.append(_ax)

        # Each row's axis labels are on its left plot. The plots of d and of e share
        # a y axis, so only the left one has numbers on it.
        _c[0].set(ylabel="push rate (s$^{-1}$)")
        _c[0].set(xlabel="time (s)")
        _d[0].set(ylabel="push interval (s)")
        _d[0].set(xlabel="reward interval (s)")
        _e[0].set(ylabel="push fraction")
        _e[0].set(xlabel="reward fraction")
        for _ax in [*_d[1:], *_e[1:]]:
            _ax.tick_params(labelleft=False)
        _e[0].legend(
            [_programmed],
            ["programmed fraction"],
            loc="upper left",
            handletextpad=0.1,
            frameon=False,
        )
        for _row, _name in zip([_c, _d, _e], "cde"):
            _letter(_row[0], _name)

        for _ax in _fig.axes:
            _ax.spines[["top", "right"]].set_visible(False)
        _fig.legend(
            [_colours[box] for box in box_names],
            box_names.values(),
            loc="outside upper right",
            ncols=3,
            frameon=False,
        )

        _folder = mo.notebook_dir().parent / "figures"
        _folder.mkdir(exist_ok=True)
        _fig.savefig(_folder / "behaviour.pdf")
        _fig.savefig(_folder / "behaviour.png", dpi=300)
    plt.close(_fig)
    mo.image(_folder / "behaviour.png")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Figure 1.**
    Data are from three monkeys (D, M, V) in blocks with exponential reward schedules (158, 98 and 193 blocks). Colours mark the three boxes by the mean time to reward of their schedules: fast (15 s), medium (21 s) and slow (35 s). Pushes made more than 60 s after the previous push are excluded throughout.
    **(a)** The first two minutes of one of monkey V's blocks. Each triangle is a push, at the position of the box that was pushed (NE, S, NW), filled if it was rewarded and open if not. The dashed line joins the pushes in time order.
    **(b)** Push intervals, the time between successive pushes of the same box, on a log axis. Each violin is a Gaussian kernel density fitted to the intervals in seconds, scaled to a common maximum width and overlaid with 1,000 randomly sampled intervals. Large dots mark medians. The first push of each box in a block is omitted.
    **(c)** Push rate at each box over the first 15 minutes of a block, counted in a 60 s window moved in 10 s steps. Lines are means over blocks and bands are ± 1 s.e.m.
    **(d)** A push is rewarded when its push interval is at least its reward interval, so rewarded pushes lie above the dashed line of unity (green) and unrewarded pushes below it (red). Reward intervals are capped at three times a box's schedule, which gives the vertical lines at 45, 63 and 105 s. Intervals beyond 120 s on either axis are not shown.
    **(e)** The matching law. Each small point is one box in one block: the fraction of the block's pushes made at that box against the fraction of the block's rewards obtained there, counting only pushes made more than 450 s into the block. Large dots are means over blocks. On the dashed line of unity the two fractions are equal. Open diamonds on the x axis mark the fraction of rewards each schedule offers (0.47, 0.33 and 0.20).
    """)
    return


@app.cell
def _():
    # consider removing d) since it may not add much and looks cluttered (vertical lines are an eye-sore)
    return


if __name__ == "__main__":
    app.run()
