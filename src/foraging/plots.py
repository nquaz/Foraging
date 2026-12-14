"""Draw the task's data on matplotlib axes.

Each function draws the rows it is given on one `Axes`. The caller chooses the rows
and lays out the figure.
"""

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.mlab import GaussianKDE
from matplotlib.patches import Patch, Polygon
from matplotlib.ticker import LogLocator, StrMethodFormatter

from foraging.data import BLOCK, BOX_LABELS

# Each box's colours: a fill, which is a bright colour mixed 35% with white so that
# points drawn on it stay visible, and a darker shade for outlines and points.
BOX_FILL = {"fast": "#a6e1fe", "medium": "#ffe1a6", "slow": "#ffa6a6"}
BOX_SHADE = {"fast": "#006da3", "medium": "#d98a00", "slow": "#cf0000"}

# The share of a subject's slot on the x axis that its violins fill together.
SLOT_WIDTH = 0.8

# The kernel's width as a share of Scott's rule: 1 is the rule unchanged.
BANDWIDTH_SCALE = 1

# A violin's outline is its density at this many values, spaced evenly on its axis.
GRID_POINTS = 400

# Each point is jittered across this share of its violin's width at the point's value.
JITTER = 0.5

# The colour of the median dots' outlines and of the line that joins them.
SUMMARY_INK = "#191919"


def _require_columns(rows, names):
    """Raise if the rows lack a column that a draw function needs.

    Args:
        rows: The table handed to the draw function.
        names: The columns it needs.

    Raises:
        KeyError: If `rows` lacks one of the columns.
    """
    missing = [name for name in names if name not in rows]
    if missing:
        raise KeyError(f"rows have no column {missing}")


def kernel_density(values, points):
    """Estimate the probability density of `values` with a Gaussian kernel.

    The kernel is fitted to the values as given, in their own units, not to their
    logarithms. Its bandwidth is `BANDWIDTH_SCALE` times Scott's rule, which is the
    values' standard deviation times n ** (-1/5). For push intervals in seconds, the
    result is a density per second.

    Args:
        values: The observed values.
        points: Where to evaluate the density, in the units of `values`.

    Returns:
        An array with the density at each of `points`, per unit of `values`.

    Raises:
        ValueError: If there are fewer than two values.
        numpy.linalg.LinAlgError: If all values are equal.
    """
    values = np.asarray(values, dtype=float)
    factor = BANDWIDTH_SCALE * len(values) ** (-1 / 5)
    return GaussianKDE(values, bw_method=factor).evaluate(points)


def draw_pushes_violin(rows, ax, column, log_scale=False, n_points=1000, seed=0):
    """Draw one violin per subject and box of a column of the pushes table.

    Subjects go along the x axis in alphabetical order, each with a violin for every
    box in the order fast, medium, slow. A violin's half-width at each value is the
    `kernel_density` of its values there, fitted to the values in their own units,
    and scaled so that every violin has the same maximum width. A violin ends at its
    smallest and largest value. The density is the same on either scale: a log scale
    only changes where each value is drawn. On each violin are `n_points` of its
    values, sampled without replacement and jittered within the outline, and a dot
    in the box's colour at the median of all its values. A line joins the medians of
    a subject's boxes.

    Args:
        rows: One row per value, with columns "subject", "box" and `column`.
        ax: The `Axes` to draw on.
        column: The column holding the values.
        log_scale: Whether the y axis is logarithmic. Defaults to linear.
        n_points: How many values to show as points on each violin.
        seed: Seed for sampling and jittering the points.

    Returns:
        A dict from box label to a legend handle for that box's violins.

    Raises:
        KeyError: If `rows` lacks one of the columns.
        ValueError: If a violin has fewer than `n_points` values, or if `log_scale`
            is set and a value is not positive.
    """
    _require_columns(rows, ["subject", "box", column])
    if log_scale and not (rows[column] > 0).all():
        raise ValueError(f"{column} must be positive to draw on a log axis")

    # Subject i is centred at x = i, and its slot is split evenly among the boxes.
    subjects = sorted(rows["subject"].unique())
    box_width = SLOT_WIDTH / len(BOX_LABELS)
    offset = {
        box: (i + 0.5) * box_width - SLOT_WIDTH / 2 for i, box in enumerate(BOX_LABELS)
    }
    rng = np.random.default_rng(seed)
    by_violin = rows.groupby(["subject", "box"], observed=True)[column]
    medians = {subject: [] for subject in subjects}
    for (subject, box), values in by_violin:
        x = subjects.index(subject) + offset[box]
        spaced = np.geomspace if log_scale else np.linspace
        grid = spaced(values.min(), values.max(), GRID_POINTS)
        density = kernel_density(values, grid)
        half_width = density / density.max() * box_width / 2
        ax.fill_betweenx(
            grid,
            x - half_width,
            x + half_width,
            color=BOX_FILL[box],
            linewidth=0,
            zorder=1,
        )
        ax.plot(
            np.concatenate([x - half_width, x + half_width[::-1], [x - half_width[0]]]),
            np.concatenate([grid, grid[::-1], [grid[0]]]),
            color=BOX_SHADE[box],
            linewidth=1.5,
            zorder=3,
        )

        points = values.sample(n_points, random_state=rng)
        spread = JITTER * np.interp(points, grid, half_width)
        ax.scatter(
            x + rng.uniform(-1, 1, n_points) * spread,
            points,
            s=2,
            color=BOX_SHADE[box],
            alpha=0.3,
            linewidths=0,
            zorder=2,
        )
        medians[subject].append((x, values.median()))
        ax.scatter(
            *medians[subject][-1],
            s=40,
            facecolor=BOX_SHADE[box],
            edgecolor=SUMMARY_INK,
            linewidths=1.2,
            zorder=5,
        )

    for across_boxes in medians.values():
        ax.plot(*zip(*across_boxes), color=SUMMARY_INK, linewidth=1.5, zorder=4)

    ax.set_xticks(range(len(subjects)), subjects)
    ax.set_xlim(-0.5, len(subjects) - 0.5)
    if log_scale:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    return {
        box: Patch(facecolor=BOX_FILL[box], edgecolor=BOX_SHADE[box], linewidth=1.5)
        for box in BOX_LABELS
    }


def draw_push_outcomes(rows, ax, column):
    """Draw each push as a triangle at its time, filled if it was rewarded.

    A push is an upward triangle in its box's shade at its push time on the x axis
    and its value of `column` on the y axis, filled if it was rewarded and open if
    not. Where triangles overlap, a filled one is drawn over an open one, and a
    later one over an earlier one. The triangles lie over any lines on the axes.

    Args:
        rows: One row per push, with columns "push times", "box", "reward outcomes"
            and `column`.
        ax: The `Axes` to draw on.
        column: The column holding each push's place on the y axis.

    Raises:
        KeyError: If `rows` lacks one of the columns, or has a box that is not in
            `BOX_SHADE`.
    """
    _require_columns(rows, ["push times", "box", "reward outcomes", column])
    rows = rows.sort_values("push times", kind="stable")
    # Open triangles go first, so that none of them hides a rewarded push.
    for rewarded in [False, True]:
        drawn = rows[rows["reward outcomes"] == rewarded]
        colour = [BOX_SHADE[box] for box in drawn["box"]]
        ax.scatter(
            drawn["push times"],
            drawn[column],
            s=6**2,
            marker="^",
            facecolors=colour if rewarded else "white",
            edgecolors=colour,
            linewidths=1.2,
            zorder=3,
        )


def outcome_handles():
    """Make legend handles for the triangles of `draw_push_outcomes`.

    Returns:
        A dict from a reward outcome to a triangle in a neutral colour: True to a
        filled one and False to an open one.
    """
    triangle = dict(linestyle="none", marker="^", markersize=6, markeredgewidth=1.2)
    return {
        True: Line2D([], [], color="0.25", **triangle),
        False: Line2D([], [], color="0.25", markerfacecolor="white", **triangle),
    }


# The box positions on the rows of `draw_pushes_raster`, from top to bottom.
RASTER_ROWS = ["NE", "S", "NW"]


def draw_pushes_raster(rows, ax):
    """Draw each push of one block as a triangle at its time and box position.

    Time goes along the x axis and each box position has a row, in the order of
    `RASTER_ROWS` from top to bottom. A push is an upward triangle in its box's
    colour, filled if it was rewarded and open if not. Where triangles overlap, a
    filled one is drawn over an open one, and a later one over an earlier one. A
    dashed line joins the pushes in time order, behind the triangles, so it steps
    between rows where the subject switched boxes.

    Args:
        rows: One row per push, all from one block, with the block identity columns
            and "push times", "box position label", "box" and "reward outcomes".
        ax: The `Axes` to draw on.

    Returns:
        A tuple (boxes, outcomes) of legend handles. `boxes` maps each box label to a
        triangle in its colour. `outcomes` maps a reward outcome to a triangle in a
        neutral colour: True to a filled one and False to an open one.

    Raises:
        KeyError: If `rows` lacks one of the columns, or has a box position that is
            not in `RASTER_ROWS` or a box that is not in `BOX_SHADE`.
        ValueError: If the rows come from more than one block.
    """
    _require_columns(
        rows, [*BLOCK, "push times", "box position label", "box", "reward outcomes"]
    )
    blocks = rows[BLOCK].drop_duplicates()
    if len(blocks) > 1:
        raise ValueError(f"rows come from {len(blocks)} blocks, not one")

    rows = rows.sort_values("push times", kind="stable")
    row_y = {label: len(RASTER_ROWS) - 1 - i for i, label in enumerate(RASTER_ROWS)}
    ax.plot(
        rows["push times"],
        [row_y[label] for label in rows["box position label"]],
        color="black",
        linewidth=0.7,
        linestyle="--",
        zorder=1,
    )
    draw_push_outcomes(
        rows.assign(row=[row_y[label] for label in rows["box position label"]]),
        ax,
        "row",
    )

    ax.set_yticks(list(row_y.values()), list(row_y))
    ax.set_ylim(-0.5, len(RASTER_ROWS) - 0.5)
    triangle = dict(linestyle="none", marker="^", markersize=6, markeredgewidth=1.2)
    boxes = {
        box: Line2D([], [], color=BOX_SHADE[box], **triangle) for box in BOX_LABELS
    }
    return boxes, outcome_handles()


# How opaque the band around a mean line is, so that bands show through each other.
BAND_ALPHA = 0.6


def draw_rates(rows, ax, column):
    """Draw each box's mean of a column over time, with its standard error.

    The x axis is the time of each window's centre. For each box, a thick line in its
    shade joins the means, over a semi-transparent band of the mean plus and minus
    one standard error in its fill.

    Args:
        rows: One row per box and window, all from one subject, with columns "box",
            "window centre", `column`, which is the mean over blocks, and
            `column` followed by " sem", which is its standard error.
        ax: The `Axes` to draw on.
        column: The column holding the means, such as a rate.

    Returns:
        A dict from box label to a legend handle for that box: its line.

    Raises:
        KeyError: If `rows` lacks one of the columns.
        ValueError: If a box has more than one row at a window centre.
    """
    _require_columns(rows, ["box", "window centre", column, f"{column} sem"])
    if rows.duplicated(["box", "window centre"]).any():
        raise ValueError("a box has more than one row at a window centre")

    for box, at_box in rows.groupby("box", observed=True):
        _draw_mean_band(at_box, ax, column, BOX_SHADE[box], BOX_FILL[box])
    return {
        box: Line2D([], [], color=BOX_SHADE[box], linewidth=2) for box in BOX_LABELS
    }


# Each monkey's colours, for figures that compare them: a shade for lines and a
# fill for bands. None is a box colour.
SUBJECT_SHADE = {"dylan": "#e75a9c", "marco": "#17b3a6", "viktor": "#a583dc"}
SUBJECT_FILL = {"dylan": "#f9c9df", "marco": "#b3e8e3", "viktor": "#ddd0f3"}


def draw_subject_means(rows, ax, column):
    """Draw each subject's mean of a column over time, with its standard error.

    The x axis is the time of each window's centre. For each subject, a thick line
    in its shade joins the means, over a semi-transparent band of the mean plus and
    minus one standard error in its fill.

    Args:
        rows: One row per subject and window, with columns "subject", "window
            centre", `column`, which is the mean over blocks, and `column` followed
            by " sem", which is its standard error.
        ax: The `Axes` to draw on.
        column: The column holding the means.

    Returns:
        A dict from subject to a legend handle for it: its line.

    Raises:
        KeyError: If `rows` lacks one of the columns, or has a subject that is not
            in `SUBJECT_SHADE`.
        ValueError: If a subject has more than one row at a window centre.
    """
    _require_columns(rows, ["subject", "window centre", column, f"{column} sem"])
    if rows.duplicated(["subject", "window centre"]).any():
        raise ValueError("a subject has more than one row at a window centre")

    handles = {}
    for subject, of_subject in rows.groupby("subject"):
        shade = SUBJECT_SHADE[subject]
        _draw_mean_band(of_subject, ax, column, shade, SUBJECT_FILL[subject])
        handles[subject] = Line2D([], [], color=shade, linewidth=2)
    return handles


def draw_subject_table(rows, ax):
    """Draw a table with a row for each subject, in the subject's colours.

    The first column is the subject's initial on its shade and the others are the
    row's cells on its fill, under a grey header with the column names. The axes
    themselves are hidden.

    Args:
        rows: One row per subject, with a "subject" column and one column per
            column of the table, holding the text of each cell.
        ax: The `Axes` to draw on.

    Returns:
        The `matplotlib.table.Table` that was drawn.

    Raises:
        KeyError: If `rows` lacks the "subject" column, or has a subject that is
            not in `SUBJECT_SHADE`.
        ValueError: If a subject has more than one row.
    """
    _require_columns(rows, ["subject"])
    if rows["subject"].duplicated().any():
        raise ValueError("a subject has more than one row")

    columns = [name for name in rows if name != "subject"]
    table = ax.table(
        cellText=[
            [subject[0].upper(), *cells]
            for subject, *cells in rows[["subject", *columns]].itertuples(index=False)
        ],
        colLabels=["subject", *columns],
        loc="center",
        cellLoc="center",
    )
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_linewidth(2)
        if row == 0:
            cell.set_facecolor("#f2f2f2")
            cell.set_text_props(color="0.3", fontweight="bold")
        elif column == 0:
            cell.set_facecolor(SUBJECT_SHADE[rows["subject"].iloc[row - 1]])
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor(SUBJECT_FILL[rows["subject"].iloc[row - 1]])
    ax.axis("off")
    return table


# How the line of each pair of boxes is told apart where colour is the subject's.
# A pair's means are drawn once per style in its list: fast vs slow is a cross at
# every sixth window and a small open circle halfway between, with no line.
PAIR_STYLE = {
    "fast vs slow": [
        dict(linestyle="none", marker="x", markersize=4.5, markevery=(0, 6)),
        dict(
            linestyle="none",
            marker="o",
            markersize=4,
            markerfacecolor="white",
            markevery=(3, 6),
        ),
    ],
    "fast vs medium": [dict(linestyle="--")],
    "medium vs slow": [dict(linestyle=":")],
}


def draw_pair_means(rows, ax):
    """Draw one subject's mean of each pair's column over time, by line style.

    The x axis is the time of each window's centre. Each pair of `PAIR_STYLE` has
    its means drawn in the subject's shade and the pair's own style, a line or
    markers, over a semi-transparent band of the mean plus and minus one standard
    error in the subject's fill.

    Args:
        rows: One row per window, all from one subject, with columns "subject",
            "window centre" and, for each pair, a column of that name with the mean
            over blocks and one of that name followed by " sem" with its standard
            error.
        ax: The `Axes` to draw on.

    Returns:
        A dict from pair to a legend handle for it: a tuple with a line in a
        neutral colour for each of the pair's styles. A legend shows a tuple's
        lines side by side when given
        `handler_map={tuple: HandlerTuple(ndivide=None)}`.

    Raises:
        KeyError: If `rows` lacks one of the columns, or has a subject that is not
            in `SUBJECT_SHADE`.
        ValueError: If the rows come from more than one subject, or have more than
            one row at a window centre.
    """
    columns = [name for pair in PAIR_STYLE for name in (pair, f"{pair} sem")]
    _require_columns(rows, ["subject", "window centre", *columns])
    subjects = rows["subject"].unique()
    if len(subjects) != 1:
        raise ValueError(f"rows come from {len(subjects)} subjects, not one")
    if rows["window centre"].duplicated().any():
        raise ValueError("more than one row at a window centre")

    shade, fill = SUBJECT_SHADE[subjects[0]], SUBJECT_FILL[subjects[0]]
    handles = {}
    for pair, styles in PAIR_STYLE.items():
        _draw_mean_band(rows, ax, pair, shade, fill, styles)
        handles[pair] = tuple(
            Line2D([], [], color="0.25", linewidth=2, **{**style, "markevery": None})
            for style in styles
        )
    return handles


def draw_belief_choices(rows, ax):
    """Draw how often a box is pushed against the belief that it is each box.

    The x axis is the belief, from 0 to 1, that a box is the fast, the medium or the
    slow one, and the y axis is the share of the times the box was then pushed. Each
    believed box has a thick line with a dot at every value, in that box's shade,
    over a semi-transparent band of the share plus and minus one standard error in
    its fill. The colour is the box the belief is about, not the box a position
    really is.

    Args:
        rows: The shares of one subject from `means_by_range`: one row per
            believed box and belief, with columns "believed box", "belief",
            "pushed", which is the share pushed, and "pushed sem", its standard
            error.
        ax: The `Axes` to draw on.

    Returns:
        A dict from box label to a legend handle for the belief that a box is that
        one: its line.

    Raises:
        KeyError: If `rows` lacks one of the columns.
        ValueError: If a believed box has more than one row at a belief.
    """
    _require_columns(rows, ["believed box", "belief", "pushed", "pushed sem"])
    if rows.duplicated(["believed box", "belief"]).any():
        raise ValueError("a believed box has more than one row at a belief")

    marked = dict(marker="o", markersize=4)
    for box, of_box in rows.groupby("believed box", observed=True):
        _draw_mean_band(
            of_box, ax, "pushed", BOX_SHADE[box], BOX_FILL[box], [marked], x="belief"
        )
    ax.set_xlim(0, 1)
    return {
        box: Line2D([], [], color=BOX_SHADE[box], linewidth=2, **marked)
        for box in BOX_LABELS
    }


def draw_box_means(rows, ax, column, x):
    """Draw each box's mean of a column against another, with its standard error.

    For each box, a thick line with a dot at every value joins the means, in the
    box's shade, over a semi-transparent band of the mean plus and minus one
    standard error in its fill.

    Args:
        rows: One row per box and value of `x`, as `means_by_range` returns them:
            with columns "box", `x`, `column`, which is the mean, and `column`
            followed by " sem".
        ax: The `Axes` to draw on.
        column: The column holding the means.
        x: The column holding each mean's place on the x axis.

    Returns:
        A dict from box label to a legend handle for that box: its line.

    Raises:
        KeyError: If `rows` lacks one of the columns.
        ValueError: If a box has more than one row at a value of `x`.
    """
    _require_columns(rows, ["box", x, column, f"{column} sem"])
    if rows.duplicated(["box", x]).any():
        raise ValueError(f"a box has more than one row at a value of {x}")

    marked = dict(marker="o", markersize=4)
    for box, of_box in rows.groupby("box", observed=True):
        _draw_mean_band(
            of_box, ax, column, BOX_SHADE[box], BOX_FILL[box], [marked], x=x
        )
    return {
        box: Line2D([], [], color=BOX_SHADE[box], linewidth=2, **marked)
        for box in BOX_LABELS
    }


# How the line of each box a belief is about is told apart where colour is the box
# a position really is.
BELIEVED_STYLE = {
    "fast": dict(linestyle="-"),
    "medium": dict(linestyle="--"),
    "slow": dict(linestyle=":"),
}


def draw_mistaken_box_means(rows, ax, column, x):
    """Draw each box's mean of a column against a belief that it is another box.

    A box can be taken for either of the two others, so each box has two lines: in
    the shade of the box it really is and in the line style of the box it is taken
    for (`BELIEVED_STYLE`). Each line has a dot at every value and lies over a
    semi-transparent band of the mean plus and minus one standard error in the
    box's fill.

    Args:
        rows: One row per box, believed box and value of `x`, as `means_by_range`
            returns them: with columns "box", "believed box", `x`, `column`, which
            is the mean, and `column` followed by " sem".
        ax: The `Axes` to draw on.
        column: The column holding the means.
        x: The column holding each mean's place on the x axis.

    Returns:
        A tuple (boxes, believed) of legend handles. `boxes` maps each box label to
        a solid line in its shade. `believed` maps each box label to a line in a
        neutral colour and that box's style.

    Raises:
        KeyError: If `rows` lacks one of the columns.
        ValueError: If a box and believed box have more than one row at a value of
            `x`.
    """
    _require_columns(rows, ["box", "believed box", x, column, f"{column} sem"])
    if rows.duplicated(["box", "believed box", x]).any():
        raise ValueError(f"a box and believed box have two rows at a value of {x}")

    pairs = rows.groupby(["box", "believed box"], observed=True)
    for (box, believed), of_pair in pairs:
        style = dict(marker="o", markersize=4, **BELIEVED_STYLE[believed])
        _draw_mean_band(
            of_pair, ax, column, BOX_SHADE[box], BOX_FILL[box], [style], x=x
        )
    return (
        {box: Line2D([], [], color=BOX_SHADE[box], linewidth=2) for box in BOX_LABELS},
        {
            box: Line2D([], [], color="0.25", linewidth=2, **BELIEVED_STYLE[box])
            for box in BOX_LABELS
        },
    )


def _draw_mean_band(rows, ax, column, shade, fill, styles=({},), x="window centre"):
    """Draw one line of means over the band of its standard error.

    Args:
        rows: One row per value of `x`, with columns `x`, `column` and `column`
            followed by " sem".
        ax: The `Axes` to draw on.
        column: The column holding the means.
        shade: The line's colour.
        fill: The band's colour.
        styles: The means are drawn once for each of these, with it as keywords of
            `Axes.plot`. Defaults to one solid line.
        x: The column holding each mean's place on the x axis.
    """
    rows = rows.sort_values(x)
    mean, sem = rows[column], rows[f"{column} sem"]
    ax.fill_between(
        rows[x],
        mean - sem,
        mean + sem,
        color=fill,
        alpha=BAND_ALPHA,
        linewidth=0,
        zorder=1,
    )
    for style in styles:
        ax.plot(rows[x], mean, color=shade, linewidth=2, zorder=2, **style)


# The pale backgrounds of the pushes that the reward rule rewards and does not.
REWARDED_TINT = "#e6f4e6"
UNREWARDED_TINT = "#fbe9e9"

# How opaque each push's point is, so that a crowd of points reads darker than one.
POINT_ALPHA = 0.3


def draw_reward_intervals(rows, ax, limit):
    """Draw each push at its reward interval and its push interval.

    The x axis is the reward interval: the wait that decided the push. The y axis is
    the push interval: the time since the previous push at the same box. Both run
    from 0 to `limit` at the same scale. A push is rewarded when its push interval is
    at least its reward interval, so a dashed line of unity splits the plot into a
    pale green upper triangle, where pushes are rewarded, and a pale red lower one,
    where they are not.

    Every push is a small semi-transparent point in its box's shade. The points are
    drawn in a shuffled order, the same on every call, so that no box lies on top of
    the others. A push beyond `limit` on either axis is outside the plot.

    Args:
        rows: One row per push with columns "box", "reward intervals" and "push
            intervals".
        ax: The `Axes` to draw on.
        limit: Where both axes end, in seconds.

    Returns:
        A dict from box label to a legend handle for that box: a point.

    Raises:
        KeyError: If `rows` lacks one of the columns.
        ValueError: If a row has no reward interval or no push interval.
    """
    _require_columns(rows, ["box", "reward intervals", "push intervals"])
    missing = rows[["reward intervals", "push intervals"]].isna().any(axis=1).sum()
    if missing:
        raise ValueError(f"{missing} rows have no reward interval or push interval")

    ax.add_patch(
        Polygon(
            [(0, 0), (0, limit), (limit, limit)],
            facecolor=REWARDED_TINT,
            linewidth=0,
            zorder=0,
        )
    )
    ax.add_patch(
        Polygon(
            [(0, 0), (limit, 0), (limit, limit)],
            facecolor=UNREWARDED_TINT,
            linewidth=0,
            zorder=0,
        )
    )
    ax.plot([0, limit], [0, limit], color="0.25", linewidth=1, linestyle="--", zorder=1)
    rows = rows.sample(frac=1, random_state=0)
    ax.scatter(
        rows["reward intervals"],
        rows["push intervals"],
        s=4,
        color=[BOX_SHADE[box] for box in rows["box"]],
        alpha=POINT_ALPHA,
        linewidths=0,
        zorder=2,
    )

    ax.set(xlim=(0, limit), ylim=(0, limit), aspect="equal")
    return {
        box: Line2D([], [], color=BOX_SHADE[box], linestyle="none", marker="o")
        for box in BOX_LABELS
    }


# How opaque an open circle is. It has less ink than a filled point, so it is
# drawn less faint than `POINT_ALPHA`.
OPEN_POINT_ALPHA = 0.6


def draw_reward_expectations(rows, ax):
    """Draw each push at its believed reward probability and its real one.

    The x axis is the reward probability the observer expected at the push and the
    y axis is the real one, both from 0 to 1 at the same scale. On the dashed line
    of unity the two are equal. Above it the box was more likely to pay than the
    observer thought, and below it less. A push is a small open circle in its box's
    shade, drawn in a shuffled order, the same on every call, so that no box lies
    on top of the others.

    Args:
        rows: One row per push, with columns "box", "reward probability" and
            "believed reward probability".
        ax: The `Axes` to draw on.

    Returns:
        A dict from box label to a legend handle for that box: an open circle.

    Raises:
        KeyError: If `rows` lacks one of the columns.
    """
    probabilities = ["believed reward probability", "reward probability"]
    _require_columns(rows, ["box", *probabilities])

    ax.plot([0, 1], [0, 1], color="0.25", linewidth=1, linestyle="--", zorder=1)
    rows = rows.sample(frac=1, random_state=0)
    ax.scatter(
        *(rows[column] for column in probabilities),
        s=12,
        facecolors="none",
        edgecolors=[BOX_SHADE[box] for box in rows["box"]],
        linewidths=0.8,
        alpha=OPEN_POINT_ALPHA,
        zorder=2,
    )

    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
    circle = dict(
        linestyle="none",
        marker="o",
        markersize=5,
        markeredgewidth=0.8,
        markerfacecolor="none",
    )
    return {box: Line2D([], [], color=BOX_SHADE[box], **circle) for box in BOX_LABELS}


def draw_matching(rows, means, ax):
    """Draw each box's share of the pushes against its share of the rewards.

    The x axis is a box's share of the rewards obtained in a block and the y axis is
    its share of the block's pushes, at the same scale. Both run from 0 to 1, which
    the caller may narrow. On the dashed line of unity the two are equal, which is
    what the matching law says.

    Every row of `rows` is a small semi-transparent point in its box's shade, drawn
    in a shuffled order, the same on every call, so that no box lies on top of the
    others. Every row of `means` is a large dot in its box's shade with a dark
    outline, and a dark line joins the dots in box order. An open diamond on the x
    axis marks each row of `means` at its programmed share of the rewards. A row of
    `rows` without a share, as in a block without rewards, has no place in the plot
    and is not drawn.

    Args:
        rows: One row per block and box, with columns "box", "push share" and
            "reward share".
        means: One row per box, with columns "box", "push share", "reward share" and
            "programmed share".
        ax: The `Axes` to draw on.

    Returns:
        A tuple (boxes, programmed) of legend handles. `boxes` maps each box label to
        a dot like the ones at the means. `programmed` is an open diamond in a
        neutral colour.

    Raises:
        KeyError: If `rows` or `means` lacks one of the columns.
        ValueError: If a box has more than one row in `means`.
    """
    shares = ["reward share", "push share"]
    _require_columns(rows, ["box", *shares])
    _require_columns(means, ["box", *shares, "programmed share"])
    if means["box"].duplicated().any():
        raise ValueError("a box has more than one row in the means")

    ax.plot([0, 1], [0, 1], color="0.25", linewidth=1, linestyle="--", zorder=1)
    rows = rows.dropna(subset=shares).sample(frac=1, random_state=0)
    ax.scatter(
        rows["reward share"],
        rows["push share"],
        s=8,
        color=[BOX_SHADE[box] for box in rows["box"]],
        alpha=POINT_ALPHA,
        linewidths=0,
        zorder=2,
    )
    # The diamonds sit on the x axis, so they are drawn whole, not cut off by it.
    means = means.sort_values("box")
    ax.scatter(
        means["programmed share"],
        np.zeros(len(means)),
        s=45,
        marker="D",
        facecolor="white",
        edgecolor=[BOX_SHADE[box] for box in means["box"]],
        linewidths=1.5,
        clip_on=False,
        zorder=6,
    )
    ax.plot(
        *(means[share] for share in shares), color=SUMMARY_INK, linewidth=1.5, zorder=4
    )
    ax.scatter(
        *(means[share] for share in shares),
        s=70,
        facecolor=[BOX_SHADE[box] for box in means["box"]],
        edgecolor=SUMMARY_INK,
        linewidths=1.2,
        zorder=5,
    )

    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
    dot = dict(linestyle="none", marker="o", markersize=8, markeredgewidth=1.2)
    boxes = {
        box: Line2D([], [], color=BOX_SHADE[box], markeredgecolor=SUMMARY_INK, **dot)
        for box in BOX_LABELS
    }
    diamond = Line2D(
        [],
        [],
        linestyle="none",
        marker="D",
        color="0.25",
        markerfacecolor="white",
        markeredgewidth=1.5,
    )
    return boxes, diamond


def draw_probabilities(rows, ax, column, stepped=False):
    """Draw each box's probability over time as a line in the box's shade.

    The x axis is time and the y axis runs from 0 to 1. With `stepped`, a box's line
    holds each value until the next row's time and then jumps, as a belief does that
    changes only at a push. Otherwise straight lines join the values.

    Args:
        rows: One row per box and time, with columns "box", "time" and `column`.
        ax: The `Axes` to draw on.
        column: The column holding the probabilities.
        stepped: Whether a value holds until the next one.

    Returns:
        A dict from box label to a legend handle for that box: its line.

    Raises:
        KeyError: If `rows` lacks one of the columns.
        ValueError: If a box has more than one row at a time, or a value is not a
            probability.
    """
    _require_columns(rows, ["box", "time", column])
    if rows.duplicated(["box", "time"]).any():
        raise ValueError("a box has more than one row at a time")
    if not rows[column].between(0, 1).all():
        raise ValueError(f"{column} has a value outside 0 to 1")

    rows = rows.sort_values("time")
    for box, at_box in rows.groupby("box", observed=True):
        ax.plot(
            at_box["time"],
            at_box[column],
            color=BOX_SHADE[box],
            linewidth=2,
            drawstyle="steps-post" if stepped else "default",
        )
    ax.set_ylim(0, 1)
    return {
        box: Line2D([], [], color=BOX_SHADE[box], linewidth=2) for box in BOX_LABELS
    }
