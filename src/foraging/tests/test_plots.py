"""`kernel_density` on a few values, and `draw_pushes_violin` on small made-up tables."""

import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PathCollection, PolyCollection
from matplotlib.figure import Figure

from foraging.data import BOX, BOX_LABELS
from foraging.plots import BANDWIDTH_SCALE, draw_pushes_violin, kernel_density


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
