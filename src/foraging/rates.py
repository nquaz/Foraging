"""Push and reward rates at each box, in a window that slides through each block."""

import numpy as np
import pandas as pd

from foraging.data import BLOCK, BOX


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
