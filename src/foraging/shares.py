"""Each box's share of a block's pushes and of its rewards."""

import pandas as pd

from foraging.data import BLOCK, BOX, BOX_LABELS


def box_shares(pushes):
    """Count each box's pushes and rewards in each block, as shares of the block's.

    Every block has a row for every box. A box without a push in `pushes` has 0
    pushes and 0 rewards, and so a share of 0. A block in which no push was rewarded
    has no reward shares: they are NaN.

    A box's programmed share is the share of the block's rewards that its schedule
    offers: one over its schedule, over the sum of that for the block's boxes.

    Args:
        pushes: One row per push, with the block identity columns and "box",
            "assigned schedules" and "reward outcomes".

    Returns:
        A new table with one row per block and box, sorted in that order. Its columns
        are the block identity columns, "box", "schedule" (the box's, in seconds),
        "pushes", "rewards" (the rewarded pushes), "push share" (the box's pushes
        over the block's), "reward share" (the box's rewards over the block's) and
        "programmed share".

    Raises:
        ValueError: If a block does not have one assigned schedule per box.
    """
    tables = []
    for key, block in pushes.groupby(BLOCK):
        # A box's label is the rank of its schedule, so the sorted schedules are in
        # the order of the labels.
        schedules = sorted(block["assigned schedules"].iloc[0])
        if len(schedules) != len(BOX_LABELS):
            raise ValueError(f"block {key} has {len(schedules)} assigned schedules")
        rewarded = block["reward outcomes"].astype(bool)
        n_pushes = [(block["box"] == box).sum() for box in BOX_LABELS]
        n_rewards = [(rewarded & (block["box"] == box)).sum() for box in BOX_LABELS]
        tables.append(
            pd.DataFrame(
                {
                    **dict(zip(BLOCK, key)),
                    "box": BOX_LABELS,
                    "schedule": schedules,
                    "pushes": n_pushes,
                    "rewards": n_rewards,
                }
            )
        )
    shares = pd.concat(tables, ignore_index=True).astype({"box": BOX})
    shares["offered"] = 1 / shares["schedule"]
    in_block = shares.groupby(BLOCK)[["pushes", "rewards", "offered"]].transform("sum")
    shares["push share"] = shares["pushes"] / in_block["pushes"]
    shares["reward share"] = shares["rewards"] / in_block["rewards"]
    shares["programmed share"] = shares.pop("offered") / in_block["offered"]
    return shares
