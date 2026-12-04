import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    from foraging.data import exclude, load_data

    return exclude, load_data, mo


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

    from foraging.plots import draw_pushes_violin

    return draw_pushes_violin, plt


@app.cell
def _(draw_pushes_violin, plt, pushes):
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
    _schedule = _rows.groupby("box", observed=True)["schedule"].unique()
    _labels = {box: f"{box} ({s.item():g} s)" for box, s in _schedule.items()}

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


if __name__ == "__main__":
    app.run()
