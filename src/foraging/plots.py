"""Draw the task's data on matplotlib axes.

Each function draws the rows it is given on one `Axes`. The caller chooses the rows
and owns the figure's layout, titles, tick labels and legend.
"""

import numpy as np
from matplotlib.mlab import GaussianKDE
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator, StrMethodFormatter

from foraging.data import BOX_LABELS

# Each box's colours. The fill is the earlier codebase's box colour (#00a9fc, #ff8300,
# #ff0000) mixed 35% with white, so that points drawn on it stay visible. The darker
# shade, for outlines and points, is the earlier codebase's dark colour unchanged.
BOX_FILL = {"fast": "#a6e1fe", "medium": "#ffd4a6", "slow": "#ffa6a6"}
BOX_SHADE = {"fast": "#006da3", "medium": "#cf6b00", "slow": "#cf0000"}

# The share of a subject's slot on the x axis that its violins fill together.
SLOT_WIDTH = 0.8

# The kernel's width as a share of Scott's rule: 1 is the rule unchanged. For push
# intervals the rule gives a kernel 1 to 3 s wide, which spreads a cluster of 1 to
# 2 s intervals over values where there are none. A smaller share narrows it.
BANDWIDTH_SCALE = 1

# A violin's outline is its density at this many values, spaced evenly on its axis.
GRID_POINTS = 400

# Each point is jittered across this share of its violin's width at the point's value.
JITTER = 0.5

# The colour of the median dots' outlines and of the line that joins them.
SUMMARY_INK = "#191919"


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
    missing = [name for name in ["subject", "box", column] if name not in rows]
    if missing:
        raise KeyError(f"rows have no column {missing}")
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
