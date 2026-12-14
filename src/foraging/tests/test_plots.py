"""`kernel_density` on a few values, and the draw functions on small made-up tables."""

import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PathCollection, PolyCollection
from matplotlib.colors import to_hex
from matplotlib.figure import Figure

from foraging.belief import PAIRS
from foraging.data import BOX, BOX_LABELS
from foraging.plots import (
    BAND_ALPHA,
    BANDWIDTH_SCALE,
    BOX_FILL,
    BOX_SHADE,
    PAIR_STYLE,
    REWARDED_TINT,
    SUBJECT_FILL,
    SUBJECT_SHADE,
    UNREWARDED_TINT,
    draw_belief_choices,
    draw_box_means,
    draw_matching,
    draw_mistaken_box_means,
    draw_pair_means,
    draw_probabilities,
    draw_push_outcomes,
    draw_pushes_raster,
    draw_pushes_violin,
    draw_reward_expectations,
    draw_reward_intervals,
    draw_subject_means,
    draw_subject_table,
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


def test_box_means_draw_a_mean_line_over_a_standard_error_band_for_each_box():
    rows = mean_rates()
    ax = agg_axes()
    handles = draw_box_means(rows.sample(frac=1, random_state=0), ax, "reward rate")

    lines = {(to_hex(line.get_color()), *line.get_ydata()) for line in ax.lines}
    assert lines == {
        (BOX_SHADE[box], *at_box["reward rate"])
        for box, at_box in rows.groupby("box", observed=True)
    }
    assert all(list(line.get_xdata()) == [30.0, 40.0, 50.0] for line in ax.lines)
    # Without dots, neither the lines nor the legend's lines have a marker.
    assert all(line.get_marker() == "None" for line in ax.lines)
    assert all(line.get_marker() == "None" for line in handles.values())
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


def test_box_means_raise_without_a_needed_column_or_for_two_rows_at_a_window():
    with pytest.raises(KeyError, match="reward rate sem"):
        draw_box_means(
            mean_rates().drop(columns="reward rate sem"), agg_axes(), "reward rate"
        )
    two_subjects = pd.concat([mean_rates(), mean_rates()])
    with pytest.raises(ValueError, match="more than one row"):
        draw_box_means(two_subjects, agg_axes(), "push rate")


def decided_pushes():
    """Pushes at every box with the reward interval that decided each."""
    return pd.DataFrame(
        {
            "box": pd.Categorical(["fast", "medium", "slow", "fast"], dtype=BOX),
            "reward intervals": [10.0, 20.0, 30.0, 40.0],
            "push intervals": [15.0, 5.0, 30.0, 200.0],
        }
    )


def test_reward_intervals_draw_every_push_over_the_two_outcome_triangles():
    rows = decided_pushes()
    ax = agg_axes()
    handles = draw_reward_intervals(rows, ax, limit=120)

    # Every push is a point in its box's shade, the one beyond the limit included.
    [points] = [c for c in ax.collections if isinstance(c, PathCollection)]
    drawn = {
        (x, y, to_hex(colour))
        for (x, y), colour in zip(points.get_offsets(), points.get_facecolors())
    }
    assert drawn == {
        (wait, interval, BOX_SHADE[box])
        for box, wait, interval in rows.itertuples(index=False)
    }
    # The square of the axes is split along a dashed line of unity: rewarded pushes
    # lie in the upper triangle and unrewarded ones in the lower.
    assert (ax.get_xlim(), ax.get_ylim()) == ((0, 120), (0, 120))
    [line] = ax.lines
    assert line.get_linestyle() == "--"
    assert [list(line.get_xdata()), list(line.get_ydata())] == [[0, 120], [0, 120]]
    triangles = {
        to_hex(patch.get_facecolor()): sorted(map(tuple, patch.get_xy()[:3]))
        for patch in ax.patches
    }
    assert triangles == {
        REWARDED_TINT: [(0, 0), (0, 120), (120, 120)],
        UNREWARDED_TINT: [(0, 0), (120, 0), (120, 120)],
    }
    assert {box: to_hex(h.get_color()) for box, h in handles.items()} == BOX_SHADE


def test_reward_intervals_raise_without_a_needed_column_or_for_a_missing_value():
    with pytest.raises(KeyError, match="reward intervals"):
        draw_reward_intervals(
            decided_pushes().drop(columns="reward intervals"), agg_axes(), limit=120
        )
    first_push = decided_pushes().assign(**{"reward intervals": [np.nan, 1, 2, 3]})
    with pytest.raises(ValueError, match="1 rows"):
        draw_reward_intervals(first_push, agg_axes(), limit=120)


def block_shares():
    """The shares of every box in two blocks, and their means over the blocks."""
    rows = pd.DataFrame(
        {
            "block": [1, 1, 1, 2, 2, 2],
            "box": pd.Categorical(BOX_LABELS * 2, dtype=BOX),
            "reward share": [0.5, 0.3, 0.2, 0.7, 0.3, 0.0],
            "push share": [0.4, 0.4, 0.2, 0.6, 0.2, 0.2],
            "programmed share": [0.5, 0.25, 0.25] * 2,
        }
    )
    shares = ["reward share", "push share", "programmed share"]
    return rows, rows.groupby("box", observed=True)[shares].mean().reset_index()


def test_matching_draws_the_blocks_their_means_and_the_programmed_shares():
    rows, means = block_shares()
    ax = agg_axes()
    boxes, programmed = draw_matching(rows, means.iloc[::-1], ax)

    def marks(collection):
        colours = collection.get_facecolors(), collection.get_edgecolors()
        return {
            (round(x, 9), round(y, 9), *(to_hex(c[i % len(c)]) for c in colours))
            for i, (x, y) in enumerate(collection.get_offsets())
        }

    cloud, diamonds, dots = ax.collections
    # Every block's box is a point at its reward share and its push share.
    assert {mark[:3] for mark in marks(cloud)} == {
        (x, y, BOX_SHADE[box])
        for box, x, y in rows[["box", "reward share", "push share"]].itertuples(
            index=False
        )
    }
    # Each box's programmed share is marked on the x axis.
    assert marks(diamonds) == {
        (0.5, 0.0, "#ffffff", BOX_SHADE["fast"]),
        (0.25, 0.0, "#ffffff", BOX_SHADE["medium"]),
        (0.25, 0.0, "#ffffff", BOX_SHADE["slow"]),
    }
    assert not diamonds.get_clip_on()
    assert {mark[:3] for mark in marks(dots)} == {
        (0.6, 0.5, BOX_SHADE["fast"]),
        (0.3, 0.3, BOX_SHADE["medium"]),
        (0.1, 0.2, BOX_SHADE["slow"]),
    }
    # A dashed line of unity, and a line through the means from fast to slow.
    unity, joined = ax.lines
    assert unity.get_linestyle() == "--"
    assert [list(unity.get_xdata()), list(unity.get_ydata())] == [[0, 1], [0, 1]]
    assert np.allclose(joined.get_xdata(), [0.6, 0.3, 0.1])
    assert np.allclose(joined.get_ydata(), [0.5, 0.3, 0.2])
    assert (ax.get_xlim(), ax.get_ylim()) == ((0, 1), (0, 1))
    assert {box: to_hex(h.get_color()) for box, h in boxes.items()} == BOX_SHADE
    assert programmed.get_marker() == "D"


def test_matching_raises_for_rows_or_means_it_cannot_draw():
    rows, means = block_shares()
    with pytest.raises(KeyError, match="push share"):
        draw_matching(rows.drop(columns="push share"), means, agg_axes())
    with pytest.raises(KeyError, match="programmed share"):
        draw_matching(rows, means.drop(columns="programmed share"), agg_axes())
    with pytest.raises(ValueError, match="more than one row"):
        draw_matching(rows, pd.concat([means, means]), agg_axes())


def test_matching_leaves_out_a_block_without_rewards():
    rows, means = block_shares()
    rows.loc[rows["block"] == 2, "reward share"] = np.nan
    ax = agg_axes()
    draw_matching(rows, means, ax)

    cloud = ax.collections[0]
    assert sorted(map(tuple, cloud.get_offsets())) == [
        (0.2, 0.2),
        (0.3, 0.4),
        (0.5, 0.4),
    ]


def probabilities():
    """A probability for every box at three times."""
    return pd.DataFrame(
        {
            "box": pd.Categorical(np.repeat(BOX_LABELS, 3), dtype=BOX),
            "time": [0.0, 5.0, 9.0] * 3,
            "available": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        }
    )


def test_probabilities_draw_a_line_for_each_box_between_0_and_1():
    rows = probabilities()
    ax = agg_axes()
    handles = draw_probabilities(rows.sample(frac=1, random_state=0), ax, "available")

    lines = {(to_hex(line.get_color()), *line.get_ydata()) for line in ax.lines}
    assert lines == {
        (BOX_SHADE[box], *at_box["available"])
        for box, at_box in rows.groupby("box", observed=True)
    }
    assert all(list(line.get_xdata()) == [0.0, 5.0, 9.0] for line in ax.lines)
    assert all(line.get_drawstyle() == "default" for line in ax.lines)
    assert ax.get_ylim() == (0, 1)
    assert {box: to_hex(line.get_color()) for box, line in handles.items()} == BOX_SHADE


def test_stepped_probabilities_hold_each_value_until_the_next():
    ax = agg_axes()
    draw_probabilities(probabilities(), ax, "available", stepped=True)

    assert all(line.get_drawstyle() == "steps-post" for line in ax.lines)


def test_probabilities_raise_for_a_missing_column_a_repeat_or_a_bad_value():
    with pytest.raises(KeyError, match="available"):
        draw_probabilities(
            probabilities().drop(columns="available"), agg_axes(), "available"
        )
    with pytest.raises(ValueError, match="more than one row"):
        draw_probabilities(
            pd.concat([probabilities(), probabilities()]), agg_axes(), "available"
        )
    with pytest.raises(ValueError, match="outside 0 to 1"):
        draw_probabilities(
            probabilities().assign(available=1.5), agg_axes(), "available"
        )


def test_push_outcomes_are_triangles_at_a_column_filled_if_rewarded():
    rows = pd.DataFrame(
        {
            "push times": [1.0, 2.0, 3.0],
            "box": pd.Categorical(["fast", "slow", "fast"], dtype=BOX),
            "reward outcomes": [True, False, False],
            "probability": [0.2, 0.5, 0.9],
        }
    )
    ax = agg_axes()
    draw_push_outcomes(rows, ax, "probability")

    unrewarded, rewarded = ax.collections
    assert unrewarded.get_offsets().tolist() == [[2.0, 0.5], [3.0, 0.9]]
    assert [to_hex(colour) for colour in unrewarded.get_facecolor()] == ["#ffffff"]
    assert [to_hex(colour) for colour in unrewarded.get_edgecolor()] == [
        BOX_SHADE["slow"],
        BOX_SHADE["fast"],
    ]
    assert rewarded.get_offsets().tolist() == [[1.0, 0.2]]
    assert [to_hex(colour) for colour in rewarded.get_facecolor()] == [
        BOX_SHADE["fast"]
    ]

    with pytest.raises(KeyError, match="probability"):
        draw_push_outcomes(rows.drop(columns="probability"), agg_axes(), "probability")


def subject_means():
    """A mean and its standard error for two subjects in two windows."""
    return pd.DataFrame(
        {
            "subject": ["dylan", "dylan", "viktor", "viktor"],
            "window centre": [30.0, 40.0, 30.0, 40.0],
            "entropy": [2.0, 1.5, 1.0, 0.5],
            "entropy sem": 0.25,
        }
    )


def test_subject_means_draw_a_line_over_a_band_for_each_subject():
    rows = subject_means()
    ax = agg_axes()
    handles = draw_subject_means(rows.sample(frac=1, random_state=0), ax, "entropy")

    lines = {(to_hex(line.get_color()), *line.get_ydata()) for line in ax.lines}
    assert lines == {
        (SUBJECT_SHADE["dylan"], 2.0, 1.5),
        (SUBJECT_SHADE["viktor"], 1.0, 0.5),
    }
    bands = {}
    for band in ax.collections:
        y = band.get_paths()[0].vertices[:, 1]
        bands[to_hex(band.get_facecolor()[0])] = (y.min(), y.max())
    assert bands == {
        SUBJECT_FILL["dylan"]: (1.25, 2.25),
        SUBJECT_FILL["viktor"]: (0.25, 1.25),
    }
    assert {subject: to_hex(line.get_color()) for subject, line in handles.items()} == {
        subject: SUBJECT_SHADE[subject] for subject in ["dylan", "viktor"]
    }


def test_subject_means_raise_for_a_missing_column_or_two_rows_at_a_window():
    with pytest.raises(KeyError, match="entropy sem"):
        draw_subject_means(
            subject_means().drop(columns="entropy sem"), agg_axes(), "entropy"
        )
    with pytest.raises(ValueError, match="more than one row"):
        draw_subject_means(
            pd.concat([subject_means(), subject_means()]), agg_axes(), "entropy"
        )


def pair_means(subject="marco"):
    """A mean and its standard error for every pair in two windows of one subject."""
    return pd.DataFrame(
        {
            "subject": subject,
            "window centre": [30.0, 40.0],
            "fast vs slow": [0.6, 0.9],
            "fast vs slow sem": 0.05,
            "fast vs medium": [0.5, 0.7],
            "fast vs medium sem": 0.05,
            "medium vs slow": [0.55, 0.8],
            "medium vs slow sem": 0.05,
        }
    )


def test_pair_means_draw_each_pair_in_its_style_and_the_subjects_colour():
    ax = agg_axes()
    handles = draw_pair_means(pair_means(), ax)

    assert all(to_hex(line.get_color()) == SUBJECT_SHADE["marco"] for line in ax.lines)
    drawn = {
        (line.get_marker(), line.get_linestyle()): list(line.get_ydata())
        for line in ax.lines
    }
    assert drawn == {
        ("x", "None"): [0.6, 0.9],
        ("o", "None"): [0.6, 0.9],
        ("None", "--"): [0.5, 0.7],
        ("None", ":"): [0.55, 0.8],
    }
    assert all(
        to_hex(band.get_facecolor()[0]) == SUBJECT_FILL["marco"]
        for band in ax.collections
    )
    assert list(handles) == list(PAIR_STYLE)
    assert set(PAIR_STYLE) == set(PAIRS)
    assert [line.get_marker() for line in handles["fast vs slow"]] == ["x", "o"]


def test_pair_means_raise_for_two_subjects_or_a_missing_column():
    with pytest.raises(ValueError, match="2 subjects"):
        draw_pair_means(pd.concat([pair_means(), pair_means("viktor")]), agg_axes())
    with pytest.raises(KeyError, match="medium vs slow sem"):
        draw_pair_means(pair_means().drop(columns="medium vs slow sem"), agg_axes())


def test_reward_expectations_are_open_circles_in_box_colours_on_unit_axes():
    rows = pd.DataFrame(
        {
            "box": pd.Categorical(["fast", "slow"], dtype=BOX),
            "believed reward probability": [0.2, 0.7],
            "reward probability": [0.4, 0.5],
        }
    )
    ax = agg_axes()
    handles = draw_reward_expectations(rows, ax)

    (points,) = ax.collections
    drawn = dict(
        zip(
            map(tuple, points.get_offsets().tolist()),
            map(to_hex, points.get_edgecolor()),
        )
    )
    assert drawn == {(0.2, 0.4): BOX_SHADE["fast"], (0.7, 0.5): BOX_SHADE["slow"]}
    assert len(points.get_facecolor()) == 0
    assert (ax.get_xlim(), ax.get_ylim()) == ((0, 1), (0, 1))
    assert {box: to_hex(line.get_color()) for box, line in handles.items()} == BOX_SHADE

    with pytest.raises(KeyError, match="reward probability"):
        draw_reward_expectations(rows.drop(columns="reward probability"), agg_axes())


def test_subject_table_has_a_row_per_subject_in_its_colours():
    rows = pd.DataFrame(
        {
            "subject": ["dylan", "viktor"],
            "% chose cue": ["36%", "46%"],
            "gap": ["0.07", "0.06"],
        }
    )
    ax = agg_axes()
    table = draw_subject_table(rows, ax)

    cells = table.get_celld()
    text = {place: cell.get_text().get_text() for place, cell in cells.items()}
    assert [text[0, column] for column in range(3)] == ["subject", "% chose cue", "gap"]
    assert [text[1, column] for column in range(3)] == ["D", "36%", "0.07"]
    assert [text[2, column] for column in range(3)] == ["V", "46%", "0.06"]
    assert to_hex(cells[1, 0].get_facecolor()) == SUBJECT_SHADE["dylan"]
    assert to_hex(cells[1, 1].get_facecolor()) == SUBJECT_FILL["dylan"]
    assert to_hex(cells[2, 2].get_facecolor()) == SUBJECT_FILL["viktor"]

    with pytest.raises(ValueError, match="more than one row"):
        draw_subject_table(pd.concat([rows, rows]), agg_axes())


def belief_choices():
    """A share pushed and its standard error for every believed box at two beliefs."""
    return pd.DataFrame(
        {
            "believed box": pd.Categorical(np.repeat(BOX_LABELS, 2), dtype=BOX),
            "belief": [0.25, 0.75] * 3,
            "pushed": [0.3, 0.5, 0.35, 0.3, 0.4, 0.25],
            "pushed sem": 0.05,
        }
    )


def test_belief_choices_draw_a_marked_line_over_a_band_for_each_believed_box():
    rows = belief_choices()
    ax = agg_axes()
    handles = draw_belief_choices(rows.sample(frac=1, random_state=0), ax)

    lines = {(to_hex(line.get_color()), *line.get_ydata()) for line in ax.lines}
    assert lines == {
        (BOX_SHADE["fast"], 0.3, 0.5),
        (BOX_SHADE["medium"], 0.35, 0.3),
        (BOX_SHADE["slow"], 0.4, 0.25),
    }
    assert all(list(line.get_xdata()) == [0.25, 0.75] for line in ax.lines)
    assert all(line.get_marker() == "o" for line in ax.lines)
    assert {to_hex(band.get_facecolor()[0]) for band in ax.collections} == set(
        BOX_FILL.values()
    )
    assert ax.get_xlim() == (0, 1)
    assert {box: to_hex(line.get_color()) for box, line in handles.items()} == BOX_SHADE


def test_belief_choices_raise_for_a_missing_column_or_two_rows_at_a_belief():
    with pytest.raises(KeyError, match="pushed sem"):
        draw_belief_choices(belief_choices().drop(columns="pushed sem"), agg_axes())
    with pytest.raises(ValueError, match="more than one row"):
        draw_belief_choices(pd.concat([belief_choices()] * 2), agg_axes())


def box_means():
    """A mean and its standard error for two boxes at two believed schedules."""
    return pd.DataFrame(
        {
            "box": pd.Categorical(["fast", "fast", "slow", "slow"], dtype=BOX),
            "believed schedule": [16.0, 18.0, 16.0, 18.0],
            "wait": [10.0, 12.0, 14.0, 15.0],
            "wait sem": 1.0,
        }
    )


def test_box_means_draw_a_marked_line_over_a_standard_error_band_for_each_box():
    rows = box_means()
    ax = agg_axes()
    handles = draw_box_means(
        rows.sample(frac=1, random_state=0),
        ax,
        "wait",
        x="believed schedule",
        dots=True,
    )

    lines = {(to_hex(line.get_color()), *line.get_ydata()) for line in ax.lines}
    assert lines == {(BOX_SHADE["fast"], 10.0, 12.0), (BOX_SHADE["slow"], 14.0, 15.0)}
    assert all(list(line.get_xdata()) == [16.0, 18.0] for line in ax.lines)
    assert all(line.get_marker() == "o" for line in ax.lines)
    assert all(line.get_marker() == "o" for line in handles.values())
    bands = {}
    for band in ax.collections:
        y = band.get_paths()[0].vertices[:, 1]
        bands[to_hex(band.get_facecolor()[0])] = (y.min(), y.max())
    assert bands == {BOX_FILL["fast"]: (9.0, 13.0), BOX_FILL["slow"]: (13.0, 16.0)}
    assert {box: to_hex(line.get_color()) for box, line in handles.items()} == BOX_SHADE


def test_box_means_raise_for_a_missing_column_or_two_rows_at_a_value():
    with pytest.raises(KeyError, match="wait sem"):
        draw_box_means(
            box_means().drop(columns="wait sem"),
            agg_axes(),
            "wait",
            x="believed schedule",
        )
    with pytest.raises(ValueError, match="more than one row"):
        draw_box_means(
            pd.concat([box_means()] * 2), agg_axes(), "wait", x="believed schedule"
        )


def mistaken_means():
    """A mean and its standard error for a box taken for each of the two others."""
    return pd.DataFrame(
        {
            "box": pd.Categorical(["fast"] * 4, dtype=BOX),
            "believed box": pd.Categorical(
                ["medium", "medium", "slow", "slow"], dtype=BOX
            ),
            "mistaken": [0.4, 0.6, 0.4, 0.6],
            "wait": [10.0, 12.0, 14.0, 15.0],
            "wait sem": 1.0,
        }
    )


def test_mistaken_box_means_draw_a_line_per_box_and_box_it_is_taken_for():
    ax = agg_axes()
    boxes, believed = draw_mistaken_box_means(
        mistaken_means().sample(frac=1, random_state=0), ax, "wait", x="mistaken"
    )

    assert all(to_hex(line.get_color()) == BOX_SHADE["fast"] for line in ax.lines)
    drawn = {line.get_linestyle(): list(line.get_ydata()) for line in ax.lines}
    assert drawn == {"--": [10.0, 12.0], ":": [14.0, 15.0]}
    assert all(list(line.get_xdata()) == [0.4, 0.6] for line in ax.lines)
    assert {box: to_hex(line.get_color()) for box, line in boxes.items()} == BOX_SHADE
    assert [line.get_linestyle() for line in believed.values()] == ["-", "--", ":"]

    with pytest.raises(ValueError, match="two rows"):
        draw_mistaken_box_means(
            pd.concat([mistaken_means()] * 2), agg_axes(), "wait", x="mistaken"
        )
    with pytest.raises(KeyError, match="believed box"):
        draw_mistaken_box_means(
            mistaken_means().drop(columns="believed box"),
            agg_axes(),
            "wait",
            x="mistaken",
        )
