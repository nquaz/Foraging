"""Turn the pushes into the tables that the figures show.

Each function takes rows of `pushes` and returns a new table. The caller chooses the
rows and averages over blocks.
"""

import numpy as np
import pandas as pd

from foraging.data import BLOCK, BOX, BOX_LABELS


def sliding_rates(pushes, width=60.0, step=10.0):
    """Count the pushes and rewards at each box in a window sliding through each block.

    A window holds the pushes at or after its start and before its end. A block's
    first window starts at 0, and each next one starts `step` seconds later, as long
    as it ends no later than the block's `duration`: a block contributes only the
    windows that lie wholly inside it. The rates are per second of clock time, with
    no correction for pauses. A block gives a box rates only if `pushes` has a push
    at that box in the block. Such a box has rates of 0 in a window without pushes.

    Args:
        pushes: One row per push, with the block identity columns and "duration",
            "box", "push times" and "reward outcomes".
        width: The length of a window, in seconds.
        step: How far each window starts after the previous one, in seconds.

    Returns:
        A new table with one row per block, box and window, sorted in that order. Its
        columns are the block identity columns, "box", "window centre" (seconds
        since the start of the block), "push rate" (pushes per second) and "reward
        rate" (rewarded pushes per second).

    Raises:
        ValueError: If a push lies outside its block, before 0 or after its duration.
    """
    outside = (pushes["push times"] < 0) | (pushes["push times"] > pushes["duration"])
    if outside.any():
        raise ValueError(f"{outside.sum()} pushes lie outside their block")

    tables = []
    for key, block in pushes.groupby(BLOCK):
        n_windows = int((block["duration"].iloc[0] - width) // step) + 1
        starts = step * np.arange(max(n_windows, 0))
        for box, at_box in block.groupby("box", observed=True):
            times = at_box["push times"].to_numpy()
            # One row per window and one column per push at this box.
            inside = (times >= starts[:, None]) & (times < starts[:, None] + width)
            rewarded = inside[:, at_box["reward outcomes"].to_numpy(dtype=bool)]
            tables.append(
                pd.DataFrame(
                    {
                        **dict(zip(BLOCK, key)),
                        "box": box,
                        "window centre": starts + width / 2,
                        "push rate": inside.sum(axis=1) / width,
                        "reward rate": rewarded.sum(axis=1) / width,
                    }
                )
            )
    return pd.concat(tables, ignore_index=True).astype({"box": BOX})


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
