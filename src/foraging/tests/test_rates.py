"""`sliding_rates` on small made-up blocks whose counts can be checked by hand."""

import pandas as pd
import pytest

from foraging.data import BLOCK, BOX
from foraging.rates import sliding_rates


def block(number, duration, pushes):
    """Pushes of one block of dylan's session 20220104.

    Args:
        number: The block number.
        duration: The block's length, in seconds.
        pushes: A list of (time, box, rewarded).

    Returns:
        A table with one row per push.
    """
    times, boxes, rewarded = zip(*pushes)
    return pd.DataFrame(
        {
            "subject": "dylan",
            "session": 20220104,
            "block": number,
            "duration": duration,
            "push times": times,
            "box": pd.Categorical(boxes, dtype=BOX),
            "reward outcomes": rewarded,
        }
    )


def test_counts_pushes_and_rewards_per_second_at_each_box_with_pushes():
    # 10 s windows starting at 0, 5, 10 and 15 s fit in 25 s. A push at 10 s is in
    # the windows that start at 5 and 10 s, not in the one that ends at 10 s.
    pushes = [
        (1.0, "fast", True),
        (4.0, "fast", False),
        (10.0, "slow", False),
        (12.0, "fast", True),
    ]
    rates = sliding_rates(block(1, 25.0, pushes), width=10, step=5)

    assert list(rates) == [*BLOCK, "box", "window centre", "push rate", "reward rate"]
    assert rates["box"].dtype == BOX
    # A count in a 10 s window is a tenth as many per second. The block has no push
    # at the medium box, so that box has no rates.
    by_box = rates.groupby("box", observed=True)
    assert by_box["window centre"].apply(list).to_dict() == {
        "fast": [5.0, 10.0, 15.0, 20.0],
        "slow": [5.0, 10.0, 15.0, 20.0],
    }
    assert by_box["push rate"].apply(list).to_dict() == {
        "fast": [0.2, 0.1, 0.1, 0.0],
        "slow": [0.0, 0.1, 0.1, 0.0],
    }
    assert by_box["reward rate"].apply(list).to_dict() == {
        "fast": [0.1, 0.1, 0.1, 0.0],
        "slow": [0.0, 0.0, 0.0, 0.0],
    }


def test_a_block_contributes_only_the_windows_that_lie_inside_it():
    pushes = pd.concat(
        [
            block(1, 19.9, [(1.0, "fast", True)]),  # windows start at 0 and 5 s
            block(2, 9.0, [(1.0, "fast", True)]),  # shorter than one window
        ]
    )
    rates = sliding_rates(pushes, width=10, step=5)

    assert rates[BLOCK].drop_duplicates().values.tolist() == [["dylan", 20220104, 1]]
    assert rates["window centre"].unique().tolist() == [5.0, 10.0]


def test_each_block_is_counted_on_its_own():
    pushes = pd.concat(
        [
            block(1, 10.0, [(1.0, "fast", True)]),
            block(2, 10.0, [(2.0, "fast", False), (3.0, "fast", False)]),
        ]
    )
    rates = sliding_rates(pushes, width=10, step=5)

    assert rates["block"].tolist() == [1, 2]
    assert rates["push rate"].tolist() == [0.1, 0.2]
    assert rates["reward rate"].tolist() == [0.1, 0.0]


def test_the_default_window_is_60_s_moved_in_10_s_steps():
    rates = sliding_rates(block(1, 100.0, [(0.5, "medium", True)]))
    medium = rates[rates["box"] == "medium"]

    assert medium["window centre"].tolist() == [30.0, 40.0, 50.0, 60.0, 70.0]
    assert medium["push rate"].tolist() == [1 / 60, 0.0, 0.0, 0.0, 0.0]


def test_raises_for_a_push_outside_its_block():
    with pytest.raises(ValueError, match="1 pushes lie outside"):
        sliding_rates(block(1, 20.0, [(1.0, "fast", True), (21.0, "slow", False)]))
