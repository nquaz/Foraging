"""`kernel_density` on a few values, and the draw functions on small made-up tables."""

import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PathCollection, PolyCollection
from matplotlib.colors import to_hex
from matplotlib.figure import Figure

from foraging.data import BOX, BOX_LABELS
from foraging.plots import (
    BAND_ALPHA,
    BANDWIDTH_SCALE,
    BOX_FILL,
    BOX_SHADE,
    draw_pushes_raster,
    draw_pushes_violin,
    draw_rates,
    kernel_density,
)


def intervals(per_violin=20):
    """Positive values for two subjects and every box."""
    keys = [(subject, box) for subject in ["dylan", "marco"] for box in BOX_LABELS]
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "subject": [subject for subject, _ in keys for _ in range(per_violin)],
            "box": pd.Categorical(
                [box for _, box in keys for _ in range(per_violin)], dtype=BOX
            ),
            "push intervals": rng.lognormal(1, 1, per_violin * len(keys)),
        }
    )


def agg_axes():
    """An `Axes` on a figure drawn by the Agg backend."""
    figure = Figure()
    FigureCanvasAgg(figure)
    return figure.add_subplot()


def centre(violin):
    """The x coordinate halfway across a violin's body."""
    x = violin.get_paths()[0].vertices[:, 0]
    return (x.min() + x.max()) / 2


def inside(violin, points):
    """Whether all points lie in a violin's body.

    A point at the violin's smallest or largest value lies on its flat end, which
    matplotlib may count as outside, so those points count as inside.
    """
    body = violin.get_paths()[0]
    ends = body.vertices[:, 1].min(), body.vertices[:, 1].max()
    return (body.contains_points(points) | np.isin(points[:, 1], ends)).all()


def test_kernel_density_is_a_gaussian_sum_over_the_values_themselves():
    values = np.array([1.0, 2.0, 4.0, 10.0])
    points = np.array([0.5, 3.0, 12.0])
    scott = values.std(ddof=1) * len(values) ** (-1 / 5)
    bandwidth = BANDWIDTH_SCALE * scott
    kernels = np.exp(-((points[:, None] - values) ** 2) / (2 * bandwidth**2))
    expected = kernels.sum(axis=1) / (len(values) * bandwidth * np.sqrt(2 * np.pi))
    assert kernel_density(values, points) == pytest.approx(expected)


def test_draws_a_violin_per_subject_and_box_with_its_points_and_median():
    ax = agg_axes()
    handles = draw_pushes_violin(intervals(), ax, "push intervals", n_points=5)
    ax.figure.canvas.draw()

    # A fill and an outline for each of the 6 violins, and for each of the 2 subjects
    # a line through its 3 medians.
    bodies = [c for c in ax.collections if isinstance(c, PolyCollection)]
    assert len(bodies) == 6
    assert sorted(len(line.get_xdata()) for line in ax.lines)[:2] == [3, 3]
    assert len(ax.lines) == 8
    # 5 points inside each violin, and a median dot at its centre.
    dots = [c for c in ax.collections if isinstance(c, PathCollection)]
    assert sorted(len(d.get_offsets()) for d in dots) == [1] * 6 + [5] * 6
    for d in dots:
        assert any(inside(b, d.get_offsets()) for b in bodies)
    medians = [d.get_offsets()[0, 0] for d in dots if len(d.get_offsets()) == 1]
    assert sorted(medians) == pytest.approx(sorted(map(centre, bodies)))
    assert ax.get_yscale() == "linear"
    assert list(handles) == BOX_LABELS


def test_log_scale_is_optional_and_needs_positive_values():
    ax = agg_axes()
    draw_pushes_violin(intervals(), ax, "push intervals", log_scale=True, n_points=5)
    assert ax.get_yscale() == "log"

    with_zero = intervals()
    with_zero.loc[0, "push intervals"] = 0.0
    draw_pushes_violin(with_zero, agg_axes(), "push intervals", n_points=5)
    with pytest.raises(ValueError, match="positive"):
        draw_pushes_violin(
            with_zero, agg_axes(), "push intervals", log_scale=True, n_points=5
        )


def test_raises_without_a_needed_column():
    with pytest.raises(KeyError, match="box"):
        draw_pushes_violin(
            intervals().drop(columns="box"), agg_axes(), "push intervals"
        )


def block_pushes():
    """Four pushes of one block, out of time order, at every box position."""
    return pd.DataFrame(
        {
            "subject": "viktor",
            "session": 20221011,
            "block": 3,
            "push times": [3.0, 1.0, 4.0, 2.0],
            "box position label": ["NW", "S", "S", "NE"],
            "box": pd.Categorical(["slow", "medium", "medium", "fast"], dtype=BOX),
            "reward outcomes": [False, True, True, False],
        }
    )


def test_raster_draws_each_push_on_its_row_and_joins_them_in_time_order():
    ax = agg_axes()
    boxes, outcomes = draw_pushes_raster(block_pushes(), ax)
    ax.figure.canvas.draw()

    labels = [label.get_text() for label in ax.get_yticklabels()]
    row = dict(zip(labels, ax.get_yticks()))
    assert row["NE"] > row["S"] > row["NW"]
    # Each push by time: its row, fill and outline. A rewarded push is filled.
    marks = {}
    for c in ax.collections:
        n = len(c.get_offsets())
        faces = np.broadcast_to(c.get_facecolors(), (n, 4))
        edges = np.broadcast_to(c.get_edgecolors(), (n, 4))
        for (x, y), face, edge in zip(c.get_offsets(), faces, edges):
            marks[x] = (y, to_hex(face), to_hex(edge))
    assert marks == {
        1.0: (row["S"], BOX_SHADE["medium"], BOX_SHADE["medium"]),
        2.0: (row["NE"], "#ffffff", BOX_SHADE["fast"]),
        3.0: (row["NW"], "#ffffff", BOX_SHADE["slow"]),
        4.0: (row["S"], BOX_SHADE["medium"], BOX_SHADE["medium"]),
    }
    [line] = ax.lines
    assert list(line.get_xdata()) == [1.0, 2.0, 3.0, 4.0]
    assert list(line.get_ydata()) == [row["S"], row["NE"], row["NW"], row["S"]]
    assert list(boxes) == BOX_LABELS
    assert outcomes[False].get_markerfacecolor() == "white"


def test_raster_raises_without_a_needed_column_or_for_two_blocks():
    with pytest.raises(KeyError, match="reward outcomes"):
        draw_pushes_raster(block_pushes().drop(columns="reward outcomes"), agg_axes())
    two_blocks = pd.concat([block_pushes(), block_pushes().assign(block=4)])
    with pytest.raises(ValueError, match="2 blocks"):
        draw_pushes_raster(two_blocks, agg_axes())


def mean_rates():
    """Mean rates with standard errors at three window centres for every box."""
    return pd.DataFrame(
        {
            "box": pd.Categorical(np.repeat(BOX_LABELS, 3), dtype=BOX),
            "window centre": [30.0, 40.0, 50.0] * 3,
            "push rate": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
            "push rate sem": 0.5,
            "reward rate": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5],
            "reward rate sem": 0.25,
        }
    )


def test_rates_draw_a_mean_line_over_a_standard_error_band_for_each_box():
    rows = mean_rates()
    ax = agg_axes()
    handles = draw_rates(rows.sample(frac=1, random_state=0), ax, "reward rate")

    lines = {(to_hex(line.get_color()), *line.get_ydata()) for line in ax.lines}
    assert lines == {
        (BOX_SHADE[box], *at_box["reward rate"])
        for box, at_box in rows.groupby("box", observed=True)
    }
    assert all(list(line.get_xdata()) == [30.0, 40.0, 50.0] for line in ax.lines)
    # Each line lies in a band one standard error wide on either side, in the fill.
    bands = {}
    for band in ax.collections:
        y = band.get_paths()[0].vertices[:, 1]
        bands[to_hex(band.get_facecolor()[0])] = (y.min(), y.max(), band.get_alpha())
    assert bands == {
        BOX_FILL["fast"]: (0.25, 1.75, BAND_ALPHA),
        BOX_FILL["medium"]: (1.75, 3.25, BAND_ALPHA),
        BOX_FILL["slow"]: (3.25, 4.75, BAND_ALPHA),
    }
    # The legend shows each box as its line alone.
    assert {box: to_hex(line.get_color()) for box, line in handles.items()} == BOX_SHADE


def test_rates_raise_without_a_needed_column_or_for_two_rows_at_a_window():
    with pytest.raises(KeyError, match="reward rate sem"):
        draw_rates(
            mean_rates().drop(columns="reward rate sem"), agg_axes(), "reward rate"
        )
    two_subjects = pd.concat([mean_rates(), mean_rates()])
    with pytest.raises(ValueError, match="more than one row"):
        draw_rates(two_subjects, agg_axes(), "push rate")
