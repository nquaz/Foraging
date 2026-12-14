"""The analysis functions on small made-up blocks whose counts can be checked by hand."""

import numpy as np
import pandas as pd
import pytest

from foraging.analysis import (
    box_returns,
    box_shares,
    means_by_range,
    means_over_blocks,
    sliding_means,
    sliding_rates,
)
from foraging.data import BLOCK, BOX, BOX_LABELS


def timed_block(number, duration, pushes):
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
    rates = sliding_rates(timed_block(1, 25.0, pushes), width=10, step=5)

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
            timed_block(1, 19.9, [(1.0, "fast", True)]),  # windows start at 0 and 5 s
            timed_block(2, 9.0, [(1.0, "fast", True)]),  # shorter than one window
        ]
    )
    rates = sliding_rates(pushes, width=10, step=5)

    assert rates[BLOCK].drop_duplicates().values.tolist() == [["dylan", 20220104, 1]]
    assert rates["window centre"].unique().tolist() == [5.0, 10.0]


def test_each_block_is_counted_on_its_own():
    pushes = pd.concat(
        [
            timed_block(1, 10.0, [(1.0, "fast", True)]),
            timed_block(2, 10.0, [(2.0, "fast", False), (3.0, "fast", False)]),
        ]
    )
    rates = sliding_rates(pushes, width=10, step=5)

    assert rates["block"].tolist() == [1, 2]
    assert rates["push rate"].tolist() == [0.1, 0.2]
    assert rates["reward rate"].tolist() == [0.1, 0.0]


def test_the_default_window_is_60_s_moved_in_10_s_steps():
    rates = sliding_rates(timed_block(1, 100.0, [(0.5, "medium", True)]))
    medium = rates[rates["box"] == "medium"]

    assert medium["window centre"].tolist() == [30.0, 40.0, 50.0, 60.0, 70.0]
    assert medium["push rate"].tolist() == [1 / 60, 0.0, 0.0, 0.0, 0.0]


def test_raises_for_a_push_outside_its_block():
    with pytest.raises(ValueError, match="1 pushes lie outside"):
        sliding_rates(
            timed_block(1, 20.0, [(1.0, "fast", True), (21.0, "slow", False)])
        )


def scheduled_block(number, schedules, pushes):
    """Pushes of one block of dylan's session 20220104.

    Args:
        number: The block number.
        schedules: The schedule of each box position.
        pushes: A list of (box, rewarded).

    Returns:
        A table with one row per push.
    """
    boxes, rewarded = zip(*pushes)
    return pd.DataFrame(
        {
            "subject": "dylan",
            "session": 20220104,
            "block": number,
            "assigned schedules": [schedules] * len(pushes),
            "box": pd.Categorical(boxes, dtype=BOX),
            "reward outcomes": rewarded,
        }
    )


def test_each_box_gets_its_share_of_the_pushes_and_rewards_of_its_block():
    first = [("fast", True)] * 3 + [("fast", False)] * 2
    first += [("medium", True), ("medium", False), ("medium", False)]
    first += [("slow", False), ("slow", False)]
    second = [("slow", True), ("fast", False), ("fast", False), ("fast", False)]
    pushes = pd.concat(
        [
            scheduled_block(1, (35.0, 15.0, 21.0), first),
            scheduled_block(2, (7.0, 14.0, 21.0), second),
        ]
    )
    before = pushes.copy()
    shares = box_shares(pushes)

    assert shares[BLOCK].drop_duplicates().values.tolist() == [
        ["dylan", 20220104, 1],
        ["dylan", 20220104, 2],
    ]
    assert shares["box"].tolist() == BOX_LABELS * 2
    assert shares["box"].dtype == BOX
    # A box has the schedule of its rank, wherever the box is.
    assert shares["schedule"].tolist() == [15.0, 21.0, 35.0, 7.0, 14.0, 21.0]
    assert shares["pushes"].tolist() == [5, 3, 2, 3, 0, 1]
    assert shares["rewards"].tolist() == [3, 1, 0, 0, 0, 1]
    # The medium box of block 2 was never pushed: its shares are 0.
    assert shares["push share"].tolist() == [0.5, 0.3, 0.2, 0.75, 0.0, 0.25]
    assert shares["reward share"].tolist() == [0.75, 0.25, 0.0, 0.0, 0.0, 1.0]
    # Schedules of 7, 14 and 21 s offer 6, 3 and 2 rewards in every 42 s.
    assert shares["programmed share"].iloc[3:].tolist() == pytest.approx(
        [6 / 11, 3 / 11, 2 / 11]
    )
    assert shares.groupby("block")["programmed share"].sum().tolist() == [1.0, 1.0]
    pd.testing.assert_frame_equal(pushes, before)  # the argument is not changed


def test_a_block_without_rewards_has_no_reward_shares():
    shares = box_shares(scheduled_block(1, (15.0, 21.0, 35.0), [("fast", False)] * 2))

    assert shares["push share"].tolist() == [1.0, 0.0, 0.0]
    assert shares["reward share"].isna().all()


def test_raises_for_a_block_without_one_schedule_per_box():
    with pytest.raises(ValueError, match="2 assigned schedules"):
        box_shares(scheduled_block(1, (15.0, 21.0), [("fast", True)]))


def measured_block(number, pushes):
    """Pushes of one block of dylan's session 20220104, each with a value.

    Args:
        number: The block number.
        pushes: A list of (time, value).

    Returns:
        A table with one row per push.
    """
    times, values = zip(*pushes)
    return pd.DataFrame(
        {
            "subject": "dylan",
            "session": 20220104,
            "block": number,
            "push times": times,
            "value": values,
        }
    )


def test_sliding_means_average_the_pushes_in_each_window_of_each_block():
    rows = pd.concat(
        [
            measured_block(1, [(1.0, 2.0), (4.0, 4.0), (12.0, 9.0)]),
            measured_block(2, [(6.0, 1.0)]),
        ]
    )

    means = sliding_means(rows, ["value"], end=20, width=10, step=5)

    assert list(means) == [*BLOCK, "window centre", "pushes", "value"]
    # The windows start at 0, 5 and 10 s. Block 1 has pushes in the first and the
    # last two, and block 2 only in those starting at 0 and 5 s.
    assert means["block"].tolist() == [1, 1, 1, 2, 2]
    assert means["window centre"].tolist() == [5.0, 10.0, 15.0, 5.0, 10.0]
    assert means["pushes"].tolist() == [2, 1, 1, 1, 1]
    assert means["value"].tolist() == [3.0, 9.0, 9.0, 1.0, 1.0]


def test_sliding_means_leave_out_a_push_after_the_last_window():
    means = sliding_means(
        measured_block(1, [(1.0, 2.0), (25.0, 7.0)]), ["value"], end=20, width=10
    )

    assert means["window centre"].tolist() == [5.0]
    assert means["value"].tolist() == [2.0]


def test_means_over_blocks_give_the_mean_and_its_standard_error():
    rows = pd.DataFrame(
        {
            "subject": ["dylan"] * 4 + ["marco"],
            "block": [1, 2, 1, 2, 1],
            "window centre": [5.0, 5.0, 10.0, 10.0, 5.0],
            "value": [1.0, 3.0, 4.0, 4.0, 7.0],
        }
    )

    means = means_over_blocks(rows, ["value"], by=["subject", "window centre"])

    assert list(means) == ["subject", "window centre", "value", "value sem"]
    assert means["subject"].tolist() == ["dylan", "dylan", "marco"]
    assert means["window centre"].tolist() == [5.0, 10.0, 5.0]
    assert means["value"].tolist() == [2.0, 4.0, 7.0]
    # The standard error of 1 and 3 is their standard deviation, 2 ** 0.5, over
    # 2 ** 0.5. Marco has one block in the window, so his has none.
    assert means["value sem"].iloc[:2].tolist() == pytest.approx([1.0, 0.0])
    assert np.isnan(means["value sem"].iloc[2])


def test_means_by_range_average_a_column_in_each_range_of_another():
    rows = pd.DataFrame(
        {
            "subject": "dylan",
            "believed": [15.0, 16.0, 16.5, 16.9, 17.0, 19.0, 14.0, 20.0],
            "wait": [1.0, 2.0, 3.0, 4.0, 10.0, 30.0, 99.0, 99.0],
        }
    )

    means = means_by_range(
        rows, "wait", over="believed", by=["subject"], edges=[15, 17, 19]
    )

    assert list(means) == ["subject", "believed", "wait", "wait sem", "rows"]
    # The ranges are 15 to 17, without 17, and 17 to 19, with 19. The values at
    # 14 and at 20 are outside them.
    assert means["believed"].tolist() == [16.0, 18.0]
    assert means["rows"].tolist() == [4, 2]
    assert means["wait"].tolist() == [2.5, 20.0]
    # The standard error of 10 and 30 is their standard deviation, 200 ** 0.5,
    # over 2 ** 0.5.
    assert means["wait sem"].iloc[1] == pytest.approx(10.0)


def test_means_by_range_give_a_share_for_a_column_of_true_and_false():
    rows = pd.DataFrame(
        {
            "subject": "dylan",
            "belief": [0.0, 0.09, 0.1, 0.95, 1.0],
            "pushed": [True, False, True, True, False],
        }
    )

    shares = means_by_range(
        rows, "pushed", over="belief", by=["subject"], edges=np.linspace(0, 1, 11)
    )

    assert shares["belief"].tolist() == pytest.approx([0.05, 0.15, 0.95])
    assert shares["pushed"].tolist() == [0.5, 1.0, 0.5]
    assert shares["pushed sem"].iloc[0] == pytest.approx(0.5)


def test_means_by_range_raise_for_edges_out_of_order_or_a_missing_value():
    rows = pd.DataFrame(
        {"subject": "dylan", "believed": [15.0, 16.0], "wait": [1.0, 2.0]}
    )

    with pytest.raises(ValueError, match="increasing"):
        means_by_range(rows, "wait", over="believed", by=["subject"], edges=[19, 17])
    with pytest.raises(ValueError, match="1 rows have no"):
        means_by_range(
            rows.assign(wait=[1.0, np.nan]),
            "wait",
            over="believed",
            by=["subject"],
            edges=[15, 17],
        )


def test_sliding_means_average_apart_the_sets_that_by_names():
    rows = measured_block(1, [(1.0, 2.0), (4.0, 4.0), (1.0, 10.0)]).assign(
        box=["fast", "fast", "slow"]
    )

    means = sliding_means(rows, ["value"], end=10, by=["box"], width=10)

    assert list(means) == [*BLOCK, "box", "window centre", "pushes", "value"]
    assert means["box"].tolist() == ["fast", "slow"]
    assert means["pushes"].tolist() == [2, 1]
    assert means["value"].tolist() == [3.0, 10.0]


def test_box_returns_are_the_switches_to_a_box_pushed_before():
    pushes = pd.DataFrame(
        {
            "push #": [1, 2, 3, 4, 5],
            "stay/switch": ["stay", "switch", "switch", "stay", "switch"],
            "push # by box": [1, 1, 2, 3, 2],
            "push intervals": [5.0, 8.0, 12.0, 1.0, 150.0],
        }
    )

    # Push 1 starts the block and push 2 is the first at its box. Push 4 is at
    # the same box as push 3.
    returns = box_returns(pushes)
    assert returns["push #"].tolist() == [3, 5]
    assert returns["time away"].tolist() == [12.0, 150.0]
    assert box_returns(pushes, longest=120)["push #"].tolist() == [3]
