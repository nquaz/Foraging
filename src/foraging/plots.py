"""Draw the task's data on matplotlib axes.

Each function draws the rows it is given on one `Axes`. The caller chooses the rows
and lays out the figure.
"""

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.mlab import GaussianKDE
from matplotlib.patches import Patch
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
    # Open triangles go first, so that none of them hides a rewarded push.
    for rewarded in [False, True]:
        drawn = rows[rows["reward outcomes"] == rewarded]
        colour = [BOX_SHADE[box] for box in drawn["box"]]
        ax.scatter(
            drawn["push times"],
            [row_y[label] for label in drawn["box position label"]],
            s=6**2,
            marker="^",
            facecolors=colour if rewarded else "white",
            edgecolors=colour,
            linewidths=1.2,
            zorder=2,
        )

    ax.set_yticks(list(row_y.values()), list(row_y))
    ax.set_ylim(-0.5, len(RASTER_ROWS) - 0.5)
    triangle = dict(linestyle="none", marker="^", markersize=6, markeredgewidth=1.2)
    boxes = {
        box: Line2D([], [], color=BOX_SHADE[box], **triangle) for box in BOX_LABELS
    }
    outcomes = {
        True: Line2D([], [], color="0.25", **triangle),
        False: Line2D([], [], color="0.25", markerfacecolor="white", **triangle),
    }
    return boxes, outcomes


# How opaque the band around a mean line is, so that bands show through each other.
BAND_ALPHA = 0.6


def draw_rates(rows, ax, column):
    """Draw each box's mean of a rate column over time, with its standard error.

    The x axis is the time of each window's centre. For each box, a thick line in its
    shade joins the means, over a semi-transparent band of the mean plus and minus
    one standard error in its fill.

    Args:
        rows: One row per box and window, all from one subject, with columns "box",
            "window centre", `column`, which is the mean over blocks, and
            `column` followed by " sem", which is its standard error.
        ax: The `Axes` to draw on.
        column: The column holding the mean rates.

    Returns:
        A dict from box label to a legend handle for that box: its line.

    Raises:
        KeyError: If `rows` lacks one of the columns.
        ValueError: If a box has more than one row at a window centre.
    """
    _require_columns(rows, ["box", "window centre", column, f"{column} sem"])
    if rows.duplicated(["box", "window centre"]).any():
        raise ValueError("a box has more than one row at a window centre")

    rows = rows.sort_values("window centre")
    for box, at_box in rows.groupby("box", observed=True):
        mean, sem = at_box[column], at_box[f"{column} sem"]
        ax.fill_between(
            at_box["window centre"],
            mean - sem,
            mean + sem,
            color=BOX_FILL[box],
            alpha=BAND_ALPHA,
            linewidth=0,
            zorder=1,
        )
        ax.plot(
            at_box["window centre"], mean, color=BOX_SHADE[box], linewidth=2, zorder=2
        )
    return {
        box: Line2D([], [], color=BOX_SHADE[box], linewidth=2) for box in BOX_LABELS
    }
