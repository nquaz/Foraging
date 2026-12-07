"""Load the Angelaki-lab foraging data into one flat table of box pushes.

Example:
    pushes, issues = load_data("data/experiments/angelaki")

`pushes` has one row per push, sorted by subject, session, block and time. `issues`
has one row per problem found in a block. Nothing is dropped or guessed silently:
every block in the files is either in `pushes` or listed in `issues` as skipped.

Each subject is two files: ``data_<subject>.mat`` (MATLAB v7.3, read with h5py) with
the push events and block parameters, and ``table_<subject>.xlsx`` with one row of
metadata per block. The sheet is the source of truth: every block parameter comes
from it, and the mat file's own schedules, kappa and shape only check it.

A block is skipped when the sheet has no row for it, when that row lacks schedules,
kappa or shape, or when the mat file's own record of one of them differs from the
sheet. It is also skipped when it has no pushes, no finite schedule for every box, a
push without a time, or per-box arrays whose lengths cannot be reconciled. A sheet
row with no block in the mat file is listed in `issues` with the status "missing".

`load_data` keeps every block it can load. `exclude` then applies the criteria that
decide which blocks and pushes go into an analysis:

    pushes, exclusions = exclude(pushes)

Columns of `pushes`
    Block identity      subject, session, block. A session is a date (YYYYMMDD) for
                        the monkeys and a participant number for "humans".
    Block conditions    stimulus reliability ("none" < "low" < "medium" < "high",
                        missing if kappa has no label), stimulus type, kappa (-1 if
                        no visual stimulus was shown), shape.
    Block description   assigned schedules (a tuple indexed by box position), n
                        boxes, n unique boxes, duration, weekday, eye tracking,
                        position tracking.
    Push                push times (seconds on the block's clock), box position,
                        box position label, box rank (0 = shortest schedule), box,
                        schedule, reward outcomes, reward intervals (the wait
                        that decided the push; see below).
    Derived from order  push #, push # by box, consecutive push intervals (since the
                        previous push in the block), push intervals (since the
                        previous push at the same box), prev box, stay/switch. A
                        first interval is the push time itself, and the first push
                        of a block counts as "stay".

Reward intervals
    A wait is drawn for a box when the block starts and again at every push of that
    box. A push is rewarded when the time since the previous push at its box is at
    least the wait drawn at that previous push. `reward intervals` holds that wait,
    from the file's rewardWaitTime, on the push it decides.

    A file stores a box's waits in the order they were drawn. Where it stores as
    many waits as pushes, the wait drawn at the block's start is not among them, so
    the first push at a box has NaN. Where it stores one more, the first is the wait
    drawn at the block's start and the first push has it. In the human files that
    first wait does not follow the rule: 38 of 126 first pushes were rewarded before
    the block had run that long, and the reason is not known. The last wait a box
    drew decides no push and is left out.
"""

from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

BLOCK = ["subject", "session", "block"]
BOX_LABELS = ["fast", "medium", "slow"]  # by rank of the box's schedule in its block
BOX_POSITIONS = ["S", "NE", "NW"]  # by box index in the data files
BOX = pd.CategoricalDtype(BOX_LABELS, ordered=True)
RELIABILITY = pd.CategoricalDtype(["none", "low", "medium", "high"], ordered=True)

# Kappa is recorded as -1 for blocks in which no visual stimulus was shown.
NO_STIMULUS_KAPPA = -1.0

# The reliability label of each kappa value, which differs by subject.
RELIABILITY_BY_KAPPA = {
    "dylan": {0.01: "low", 0.04: "low", 0.07: "high", 0.1: "high"},
    "marco": {0.01: "low", 0.1: "high", 0.2: "high"},
    "humans": {
        0.0: "low",
        0.02: "low",
        0.03: "medium",
        0.04: "medium",
        0.06: "medium",
        0.07: "high",
        0.08: "high",
        0.1: "high",
    },
    "viktor": {
        0.0: "low",
        0.01: "low",
        0.02: "low",
        0.03: "medium",
        0.04: "medium",
        0.05: "medium",
        0.07: "high",
        0.08: "high",
        0.1: "high",
        0.2: "high",
    },
}

COLUMNS = [
    *BLOCK,
    "push #",
    "stimulus reliability",
    "stimulus type",
    "kappa",
    "shape",
    "assigned schedules",
    "n boxes",
    "n unique boxes",
    "duration",
    "weekday",
    "eye tracking",
    "position tracking",
    "push times",
    "box position",
    "box position label",
    "box rank",
    "box",
    "schedule",
    "reward outcomes",
    "reward intervals",
    "push # by box",
    "consecutive push intervals",
    "push intervals",
    "prev box",
    "stay/switch",
]


class SkipBlock(Exception):
    """A block cannot be loaded. Raised with two arguments: problem and detail."""


def load_data(data_dir, subjects=None):
    """Load the subjects in a folder.

    Args:
        data_dir: Folder holding ``data_<subject>.mat`` and ``table_<subject>.xlsx``
            for each subject.
        subjects: Names of the subjects to load. Defaults to every subject with a
            mat file in the folder.

    Returns:
        A tuple (pushes, issues), as described in the module docstring.

    Raises:
        FileNotFoundError: If there is no subject to load.
    """
    data_dir = Path(data_dir)
    if subjects is None:
        subjects = sorted(
            path.stem.removeprefix("data_") for path in data_dir.glob("data_*.mat")
        )
    if not subjects:
        raise FileNotFoundError(f"no data_<subject>.mat files in {data_dir}")
    loaded = [
        _load_subject(data_dir / f"data_{s}.mat", data_dir / f"table_{s}.xlsx")
        for s in subjects
    ]
    pushes = pd.concat([pushes for pushes, _ in loaded], ignore_index=True)
    issues = pd.concat([issues for _, issues in loaded], ignore_index=True)
    return pushes, issues


def _load_subject(mat_path, table_path, subject=None):
    """Load one subject's mat file and metadata sheet.

    Args:
        mat_path: The subject's ``data_<subject>.mat``.
        table_path: The subject's ``table_<subject>.xlsx``.
        subject: The subject's name. Defaults to the name in the mat file's name.

    Returns:
        A tuple (pushes, issues), as described in the module docstring.

    Raises:
        ValueError: If the sheet has more than one row for a block, or if no block
            could be loaded.
    """
    mat_path = Path(mat_path)
    if subject is None:
        subject = mat_path.stem.removeprefix("data_")
    sheet = pd.read_excel(table_path).set_index(["sessionId", "blockId"])
    if not sheet.index.is_unique:
        raise ValueError(f"{table_path}: a block has more than one row")

    blocks, issues, in_mat = [], [], set()
    with h5py.File(mat_path, "r") as f:
        sessions = f["session"]
        for s in range(len(sessions["block"])):
            session, weekday = _session_id(f[sessions["id"][s, 0]])
            group = f[sessions["block"][s, 0]]
            # Files with a `blocks` entry keep the reward wait times there.
            cue_params = None
            if "blocks" in sessions:
                cue_params = f[sessions["blocks"][s, 0]]["params"]

            for b in range(len(group["events"])):
                key = {"subject": subject, "session": session, "block": b + 1}
                events = f[group["events"][b, 0]]
                params = f[group["params"][b, 0]]
                wait_source = params if cue_params is None else f[cue_params[b, 0]]
                in_sheet = (session, b + 1) in sheet.index
                in_mat.add((session, b + 1))
                try:
                    pushes, flags = _read_block(
                        subject,
                        events,
                        params,
                        wait_source.get("rewardWaitTime"),
                        sheet.loc[(session, b + 1)] if in_sheet else None,
                    )
                except SkipBlock as skip:
                    issues.append(_issue(key, "skipped", *skip.args))
                    continue
                issues += [_issue(key, "flagged", *flag) for flag in flags]
                blocks.append(pushes.assign(**key, weekday=weekday))

    for session, block in sheet.index.difference(list(in_mat)):
        key = {"subject": subject, "session": session, "block": block}
        issues.append(_issue(key, "missing", "sheet row has no block in mat file", ""))

    issues = (
        pd.DataFrame(issues, columns=[*BLOCK, "status", "problem", "detail"])
        .astype({"session": int, "block": int})
        .sort_values(BLOCK, kind="stable", ignore_index=True)
    )
    if not blocks:
        raise ValueError(f"{mat_path}: no block could be loaded\n{issues}")
    pushes = pd.concat(blocks, ignore_index=True).astype(
        {
            "box": BOX,
            "stimulus reliability": RELIABILITY,
            "eye tracking": "boolean",
            "position tracking": "boolean",
        }
    )
    return derive_columns(pushes)[COLUMNS], issues


def derive_columns(pushes):
    """Add the columns that depend on the order of pushes within a block.

    The columns describe what the subject did, so they are computed once, from every
    push of a block. Do not compute them again after `exclude`: an interval would
    then stretch across the pushes it removed.

    Args:
        pushes: One row per push, with the block identity, push and schedule columns.

    Returns:
        A new table sorted by block and push time, with the columns listed under
        "Derived from order" in the module docstring added or recomputed.
    """
    pushes = pushes.sort_values(
        [*BLOCK, "push times", "box position"], ignore_index=True
    )
    by_block = pushes.groupby(BLOCK, sort=False)
    by_box = pushes.groupby([*BLOCK, "box position"], sort=False)

    pushes["push #"] = by_block.cumcount() + 1
    pushes["push # by box"] = by_box.cumcount() + 1
    # A first interval has no previous push, so it is the push time itself.
    times = pushes["push times"]
    pushes["consecutive push intervals"] = by_block["push times"].diff().fillna(times)
    pushes["push intervals"] = by_box["push times"].diff().fillna(times)
    pushes["prev box"] = by_block["box"].shift()
    switched = by_block["box rank"].diff().fillna(0) != 0
    pushes["stay/switch"] = np.where(switched, "switch", "stay")
    return pushes


# A block needs at least this many pushes.
MIN_PUSHES = 10

# The schedules a block may have, in ascending order.
STANDARD_SCHEDULES = [(7.0, 14.0, 21.0), (15.0, 21.0, 35.0)]

# A push this many seconds or less after the previous push in its block is kept. A
# longer gap is a break from the task.
MAX_PUSH_INTERVAL = 60.0


def exclude(pushes, max_interval=MAX_PUSH_INTERVAL):
    """Remove the blocks and pushes that the exclusion criteria rule out.

    A block is removed when it has fewer than `MIN_PUSHES` pushes or when its
    schedules are not one of `STANDARD_SCHEDULES`. From the blocks that remain, a
    push is removed when it came more than `max_interval` seconds after the previous
    push in its block, or after the start of the block if it is the first push.

    The columns derived from push order are not recomputed, so the remaining rows
    describe the block as it was run: push numbers have gaps where pushes were
    removed, and an interval still counts from the removed push.

    Args:
        pushes: One row per push, as `load_data` returns it.
        max_interval: The longest consecutive push interval to keep, in seconds.

    Returns:
        A tuple (pushes, exclusions). `pushes` is a new table with the remaining
        rows. `exclusions` has one row per block and criterion, with the number of
        pushes removed. A push that fails several criteria is counted under the
        first of them, in the order above.
    """
    size = pushes.groupby(BLOCK, sort=False)["push times"].transform("size")
    standard = pushes["assigned schedules"].map(
        lambda schedules: tuple(sorted(schedules)) in STANDARD_SCHEDULES
    )
    criteria = {
        f"fewer than {MIN_PUSHES} pushes": size < MIN_PUSHES,
        "non-standard schedules": ~standard,
        f"push interval over {max_interval:g} s": (
            pushes["consecutive push intervals"] > max_interval
        ),
    }
    criterion = np.select(list(criteria.values()), list(criteria), default="")
    removed = pushes[BLOCK].assign(criterion=criterion)[criterion != ""]
    exclusions = (
        removed.groupby([*BLOCK, "criterion"]).size().reset_index(name="pushes removed")
    )
    return pushes[criterion == ""].reset_index(drop=True), exclusions


def _read_block(subject, events, params, wait_times, sheet_row):
    """Read one block.

    Args:
        subject: The subject's name.
        events: The block's events group in the mat file.
        params: The block's params group in the mat file.
        wait_times: The group of reward wait times per box, or None if the file has
            none.
        sheet_row: The block's row of the metadata sheet, or None if it has none.

    Returns:
        A tuple (pushes, flags): the block's pushes with its parameters on every row,
        and a list of (problem, detail) for what was flagged.

    Raises:
        SkipBlock: If the block cannot be loaded.
    """
    block, flags = _block_parameters(subject, events, params, sheet_row)
    pushes = _block_pushes(events, wait_times)

    schedules = np.array(block["assigned schedules"])
    ranks = np.argsort(np.argsort(schedules, kind="stable"))

    position = pushes["box position"].to_numpy()
    pushes["box position label"] = np.array(BOX_POSITIONS)[position]
    pushes["schedule"] = schedules[position]
    pushes["box rank"] = ranks[position]
    pushes["box"] = np.array(BOX_LABELS)[ranks[position]]
    for name, value in block.items():
        pushes[name] = [value] * len(pushes)  # a list, so that tuples stay whole
    return pushes, flags


def _block_parameters(subject, events, params, sheet_row):
    """Take a block's parameters from its row of the sheet.

    The mat file keeps its own schedules, kappa and shape, which are only checked
    against the sheet.

    Args:
        subject: The subject's name, which selects the reliability labels.
        events: The block's events group in the mat file.
        params: The block's params group in the mat file.
        sheet_row: The block's row of the metadata sheet, or None if it has none.

    Returns:
        A tuple (block, flags): the parameters by column name, and a list of
        (problem, detail) for what was flagged.

    Raises:
        SkipBlock: If the sheet has no row for the block, if the row lacks schedules,
            kappa or shape, if the mat file's record of one of them differs from the
            sheet, or if there is not a finite schedule for every box.
    """
    if sheet_row is None:
        raise SkipBlock("block not in metadata sheet", "")
    cells = sheet_row[["scheduleMean", "stimulusNoise", "GammaShape"]]
    if cells.isna().any():
        empty = ", ".join(cells.index[cells.isna()])
        raise SkipBlock("sheet row is incomplete", f"empty: {empty}")

    schedules = tuple(float(x) for x in str(sheet_row["scheduleMean"]).split(","))
    kappa = float(sheet_row["stimulusNoise"])
    shape = float(sheet_row["GammaShape"])
    # The mat file has one kappa per box and they must all be the sheet's.
    checks = {
        "schedules": (schedules, _array(params["schedules"])),
        "kappa": ((kappa,), np.unique(_array(params["kappa"]))),
        "shape": ((shape,), np.unique(_array(params["gammaShape"]))),
    }
    for name, (in_sheet, in_mat) in checks.items():
        in_mat = tuple(in_mat.tolist())
        if in_sheet != in_mat:
            raise SkipBlock(
                f"{name} differ between sheet and mat file",
                f"sheet {in_sheet}, mat file {in_mat}",
            )
    if len(schedules) != len(BOX_LABELS) or not np.isfinite(schedules).all():
        raise SkipBlock("no usable schedules", f"schedules {schedules}")

    flags = []
    if kappa == NO_STIMULUS_KAPPA:
        reliability = "none"
    else:
        reliability = RELIABILITY_BY_KAPPA.get(subject, {}).get(kappa)
    if reliability is None:
        flags.append(("kappa has no reliability label", f"kappa {kappa}"))

    start, end = "tStart", "tEnd"
    if "tStartBeh" in events:
        start, end = "tStartBeh", "tEndBeh"
    block = {
        "stimulus reliability": reliability,
        "stimulus type": sheet_row["stimulusCueType"],
        "kappa": kappa,
        "shape": int(shape),
        "assigned schedules": schedules,
        "n boxes": len(schedules),
        "n unique boxes": len(set(schedules)),
        "duration": float(_array(events[end])[0] - _array(events[start])[0]),
        "eye tracking": sheet_row["eyeTracking"],
        "position tracking": sheet_row["position/head variables"],
    }
    return block, flags


def _block_pushes(events, wait_times):
    """Read the time, box, outcome and reward wait time of every push in a block.

    Args:
        events: The block's events group in the mat file.
        wait_times: The group of reward wait times per box, or None if the file has
            none.

    Returns:
        A table with one row per push, in no particular order.

    Raises:
        SkipBlock: If the block has no pushes, a push without a time, or per-box
            arrays whose lengths cannot be reconciled.
    """
    per_box = []
    for position in range(len(BOX_LABELS)):
        box = f"box{position + 1}"
        times = _array(events["tPush"][box])
        outcomes = _array(events["pushLogical"][box]).astype(bool)
        if len(outcomes) != len(times):
            raise SkipBlock(
                "push times and outcomes differ in length",
                f"{box}: {len(times)} times, {len(outcomes)} outcomes",
            )
        if np.isnan(times).any():
            raise SkipBlock(
                "pushes without a time",
                f"{box}: {np.isnan(times).sum()} of {len(times)} pushes",
            )

        waits = np.full(len(times), np.nan)
        if wait_times is not None:
            waits = _array(wait_times[box])
            if len(waits) not in (len(times), len(times) + 1):
                raise SkipBlock(
                    "reward wait times do not match pushes",
                    f"{box}: {len(times)} pushes, {len(waits)} wait times",
                )
            # The waits are in the order they were drawn, and each decides the push
            # after its draw. With as many waits as pushes, the draw at the block's
            # start is not stored, so the first push has none.
            if len(waits) == len(times):
                waits = np.concatenate([[np.nan], waits])
            waits = waits[: len(times)]

        per_box.append(
            pd.DataFrame(
                {
                    "box position": position,
                    "push times": times,
                    "reward outcomes": outcomes,
                    "reward intervals": waits,
                }
            )
        )
    pushes = pd.concat(per_box, ignore_index=True)
    if pushes.empty:
        raise SkipBlock("no pushes", "")
    return pushes


def _session_id(dataset):
    """Read a session's id and weekday.

    Args:
        dataset: The session's id in the mat file. A dated session is stored as the
            text 'YYYYMMDD', a human participant as a number.

    Returns:
        A tuple (id, weekday). The id is an int. The weekday is one letter of
        "MTWRFSU", or None for a session stored as a number.
    """
    values = np.asarray(dataset).ravel()
    if dataset.attrs.get("MATLAB_class") == b"char":
        text = "".join(chr(code) for code in values)
        return int(text), "MTWRFSU"[datetime.strptime(text, "%Y%m%d").weekday()]
    return int(values[0]), None


def _array(dataset):
    """Read a MATLAB array as a flat numpy array.

    MATLAB v7.3 stores an empty array as its dimensions, marked by an attribute, so
    reading such a dataset directly returns those dimensions as if they were data.

    Args:
        dataset: An HDF5 dataset from a mat file.

    Returns:
        The values as a one-dimensional array, which is empty for an empty array.
    """
    if dataset.attrs.get("MATLAB_empty", 0):
        return np.empty(0)
    return np.asarray(dataset).ravel()


def _issue(key, status, problem, detail):
    """Build one row of `issues` for the block identified by `key`."""
    return {**key, "status": status, "problem": problem, "detail": detail}
