"""`box_shares` on small made-up blocks whose counts can be checked by hand."""

import pandas as pd
import pytest

from foraging.data import BLOCK, BOX, BOX_LABELS
from foraging.shares import box_shares


def block(number, schedules, pushes):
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
        [block(1, (35.0, 15.0, 21.0), first), block(2, (7.0, 14.0, 21.0), second)]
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
    shares = box_shares(block(1, (15.0, 21.0, 35.0), [("fast", False)] * 2))

    assert shares["push share"].tolist() == [1.0, 0.0, 0.0]
    assert shares["reward share"].isna().all()


def test_raises_for_a_block_without_one_schedule_per_box():
    with pytest.raises(ValueError, match="2 assigned schedules"):
        box_shares(block(1, (15.0, 21.0), [("fast", True)]))
