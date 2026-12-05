"""The rules `data.py` promises, checked on small files in the lab's layout."""

import h5py
import numpy as np
import pandas as pd
import pytest

from foraging.data import _load_subject, derive_columns, exclude, load_data

SCHEDULES = (15.0, 21.0, 35.0)
ONE_PUSH = [[(3.0, True)], [], []]
TWO_PUSHES = [[(3.0, True), (8.0, False)], [], []]


def a_block(pushes, kappa=0.1, schedules=SCHEDULES, waits=None):
    """Describe a block for `write_mat`.

    Args:
        pushes: One list of (time, rewarded) per box.
        kappa: The block's kappa.
        schedules: The schedule of each box.
        waits: One list of reward wait times per box. Defaults to one per push.

    Returns:
        The block as a dict.
    """
    if waits is None:
        waits = [[1.0] * len(box) for box in pushes]
    return {"pushes": pushes, "kappa": kappa, "schedules": schedules, "waits": waits}


def write_mat(path, sessions, human=False):
    """Write {session id: [blocks]} the way MATLAB v7.3 lays out the lab's files.

    Human files differ in three ways: numeric session ids, tStart/tEnd in place of
    tStartBeh/tEndBeh, and reward wait times under `session/blocks`.

    Args:
        path: Where to write the file.
        sessions: A dict from session id to its list of blocks from `a_block`.
        human: Whether to write the human layout.
    """

    def put(group, name, values):
        values = np.asarray(values, dtype=float)
        if values.size:
            group.create_dataset(name, data=values.reshape(-1, 1))
        else:  # MATLAB stores an empty array as its dimensions
            empty = group.create_dataset(name, data=np.zeros(2, dtype="uint64"))
            empty.attrs["MATLAB_empty"] = 1

    def references(group, name, targets):
        dataset = group.create_dataset(name, (len(targets), 1), dtype=h5py.ref_dtype)
        for i, target in enumerate(targets):
            dataset[i, 0] = target.ref

    with h5py.File(path, "w") as f:
        store = f.create_group("#refs#")
        ids, groups, cue_groups = [], [], []
        for s, (session, blocks) in enumerate(sessions.items()):
            if human:
                ids.append(store.create_dataset(f"id{s}", data=[[float(session)]]))
            else:
                codes = np.array([[ord(c)] for c in session], dtype="uint16")
                ids.append(store.create_dataset(f"id{s}", data=codes))
                ids[-1].attrs["MATLAB_class"] = np.bytes_("char")

            events, params, cue_params = [], [], []
            for b, block in enumerate(blocks):
                event = store.create_group(f"events{s}_{b}")
                param = store.create_group(f"params{s}_{b}")
                cue = store.create_group(f"cue{s}_{b}") if human else param
                for i, box in enumerate(block["pushes"], start=1):
                    put(event, f"tPush/box{i}", [time for time, _ in box])
                    put(event, f"pushLogical/box{i}", [rewarded for _, rewarded in box])
                    put(cue, f"rewardWaitTime/box{i}", block["waits"][i - 1])
                put(event, "tStart" if human else "tStartBeh", [0.0])
                put(event, "tEnd" if human else "tEndBeh", [420.0])
                put(param, "schedules", block["schedules"])
                put(param, "kappa", [block["kappa"]] * 3)
                put(param, "gammaShape", [1.0])
                events.append(event), params.append(param), cue_params.append(cue)

            groups.append(store.create_group(f"session{s}"))
            references(groups[-1], "events", events)
            references(groups[-1], "params", params)
            cue_groups.append(store.create_group(f"cues{s}"))
            references(cue_groups[-1], "params", cue_params)

        references(f, "session/id", ids)
        references(f, "session/block", groups)
        if human:
            references(f, "session/blocks", cue_groups)


def sheet_for(sessions):
    """Build the metadata sheet that agrees with `sessions`.

    Args:
        sessions: A dict from session id to its list of blocks from `a_block`.

    Returns:
        A DataFrame with one row per block, in the lab's sheet columns.
    """
    return pd.DataFrame(
        {
            "sessionId": int(session),
            "blockId": number,
            "scheduleMean": ",".join(f"{x:g}" for x in block["schedules"]),
            "GammaShape": 1,
            "stimulusNoise": block["kappa"],
            "stimulusCueType": "probability",
            "position/head variables": True,
            "eyeTracking": False,
        }
        for session, blocks in sessions.items()
        for number, block in enumerate(blocks, start=1)
    )


@pytest.fixture
def load(tmp_path):
    def load(sessions, subject="dylan", sheet=None, human=False):
        mat = tmp_path / f"data_{subject}.mat"
        table = tmp_path / f"table_{subject}.xlsx"
        write_mat(mat, sessions, human=human)
        (sheet_for(sessions) if sheet is None else sheet).to_excel(table, index=False)
        return _load_subject(mat, table)

    return load


def test_pushes_are_ordered_numbered_and_labelled(load):
    pushes = [[(2.0, True), (9.0, False)], [(5.0, False)], []]
    block = a_block(pushes, schedules=(35.0, 15.0, 21.0))
    pushes, issues = load({"20220104": [block]})

    assert issues.empty
    assert len(pushes) == 3  # the box that was never pushed adds no rows
    assert pushes["push times"].tolist() == [2.0, 5.0, 9.0]
    assert pushes["push #"].tolist() == [1, 2, 3]
    assert pushes["box"].tolist() == ["slow", "fast", "slow"]
    assert pushes["consecutive push intervals"].tolist() == [2.0, 3.0, 4.0]
    assert pushes["push intervals"].tolist() == [2.0, 5.0, 7.0]
    assert pushes["stay/switch"].tolist() == ["stay", "switch", "switch"]
    assert pushes["prev box"].isna().tolist() == [True, False, False]
    assert pushes["weekday"].iloc[0] == "T"  # 4 January 2022 was a Tuesday


def test_reliability_is_a_label_none_or_missing_and_never_inherited(load):
    blocks = [a_block(ONE_PUSH, kappa=k) for k in (0.1, -1.0, 0.5)]
    pushes, issues = load({"20220104": blocks})

    assert pushes["stimulus reliability"].tolist()[:2] == ["high", "none"]
    assert pd.isna(pushes["stimulus reliability"].iloc[2])
    assert issues[["block", "status", "problem"]].values.tolist() == [
        [3, "flagged", "kappa has no reliability label"]
    ]


def test_block_missing_from_sheet_is_skipped(load):
    sessions = {"20220104": [a_block(ONE_PUSH), a_block(ONE_PUSH, kappa=0.01)]}
    pushes, issues = load(sessions, sheet=sheet_for(sessions).iloc[:1])

    assert pushes["block"].unique().tolist() == [1]
    assert issues[["block", "status", "problem"]].values.tolist() == [
        [2, "skipped", "block not in metadata sheet"]
    ]


def test_block_that_disagrees_with_the_sheet_is_skipped(load):
    blocks = [
        a_block(ONE_PUSH),
        a_block(ONE_PUSH, schedules=(15.0, 21.0, 235.0)),
        a_block(ONE_PUSH, kappa=0.04),
        a_block(ONE_PUSH),
    ]
    sessions = {"20220104": blocks}
    sheet = sheet_for(sessions)
    sheet.loc[1, "scheduleMean"] = "15,21,35"
    sheet.loc[2, "stimulusNoise"] = 0.1
    sheet.loc[3, "GammaShape"] = 2
    pushes, issues = load(sessions, sheet=sheet)

    assert pushes["block"].unique().tolist() == [1]
    assert issues[["block", "status", "problem"]].values.tolist() == [
        [2, "skipped", "schedules differ between sheet and mat file"],
        [3, "skipped", "kappa differ between sheet and mat file"],
        [4, "skipped", "shape differ between sheet and mat file"],
    ]


def test_sheet_row_without_a_block_in_the_mat_file_is_listed(load):
    sessions = {"20220104": [a_block(ONE_PUSH), a_block(ONE_PUSH)]}
    sheet = sheet_for(sessions)
    pushes, issues = load({"20220104": sessions["20220104"][:1]}, sheet=sheet)

    assert pushes["block"].unique().tolist() == [1]
    assert issues[["block", "status", "problem"]].values.tolist() == [
        [2, "missing", "sheet row has no block in mat file"]
    ]


def test_blocks_that_cannot_be_loaded_are_skipped_and_listed(load):
    blocks = [
        a_block(ONE_PUSH),
        a_block([[], [], []]),
        a_block(ONE_PUSH, schedules=(np.nan, 1.0, 0.0)),
        a_block(TWO_PUSHES, waits=[[1.0], [], []]),
        a_block(ONE_PUSH, schedules=(15.0, 21.0)),
    ]
    sessions = {"20220104": blocks}
    sheet = sheet_for(sessions)
    sheet.loc[2, "scheduleMean"] = np.nan  # the sheet has no schedules for block 3
    pushes, issues = load(sessions, sheet=sheet)

    assert pushes["block"].unique().tolist() == [1]
    assert issues[["block", "status", "problem"]].values.tolist() == [
        [2, "skipped", "no pushes"],
        [3, "skipped", "sheet row is incomplete"],
        [4, "skipped", "reward wait times do not match pushes"],
        [5, "skipped", "no usable schedules"],
    ]


def test_a_wait_time_goes_to_the_next_push_at_its_box(load):
    # As many wait times as pushes: each was drawn at its push and decides the next.
    pushes = [[(2.0, True), (9.0, False)], [(5.0, False), (7.0, True)], []]
    block = a_block(pushes, waits=[[4.0, 6.0], [1.0, 3.0], []])
    pushes, issues = load({"20220104": [block]})

    assert issues.empty
    assert pushes["box position"].tolist() == [0, 1, 1, 0]
    # The first push at a box has no wait time, and the last draw decides no push.
    assert pushes["reward intervals"].isna().tolist() == [True, True, False, False]
    assert pushes["reward intervals"].tolist()[2:] == [1.0, 4.0]


def test_a_stored_block_start_wait_time_decides_the_first_push(load):
    # One more wait time than pushes: the first was drawn when the block started.
    block = a_block(TWO_PUSHES, waits=[[4.0, 6.0, 99.0], [7.0], []])
    pushes, issues = load({"20220104": [block]})

    assert issues.empty
    assert pushes["reward intervals"].tolist() == [4.0, 6.0]


def test_human_files_are_read_in_their_own_layout(load):
    sessions = {1: [a_block(ONE_PUSH, kappa=0.03, waits=[[1.0, 2.0], [3.0], [3.0]])]}
    pushes, issues = load(sessions, subject="humans", human=True)
    push = pushes.iloc[0]

    assert issues.empty
    assert (push["session"], push["weekday"]) == (1, None)
    assert push["stimulus reliability"] == "medium"
    assert (push["duration"], push["reward intervals"]) == (420.0, 1.0)


def test_derive_columns_renumbers_after_pushes_are_removed(load):
    block = a_block([[(2.0, True), (9.0, False)], [(5.0, False)], []])
    pushes, _ = load({"20220104": [block]})
    kept = derive_columns(pushes[pushes["push times"] != 5.0])

    assert kept["push #"].tolist() == [1, 2]
    assert kept["consecutive push intervals"].tolist() == [2.0, 7.0]
    assert kept["stay/switch"].tolist() == ["stay", "stay"]


def test_exclude_removes_blocks_and_pushes_and_lists_them(load):
    steady = [(float(t), False) for t in range(5, 60, 5)]  # 11 pushes, 5 s apart
    after_a_break = [(200.0, False), (205.0, False)]
    blocks = [
        a_block([steady + after_a_break, [], []]),
        a_block(ONE_PUSH),
        a_block([steady, [], []], schedules=(21.0, 30.0, 15.0)),
        a_block([steady, [], []], schedules=(21.0, 7.0, 14.0)),
    ]
    loaded, _ = load({"20220104": blocks})
    kept, exclusions = exclude(loaded)

    assert kept.groupby("block").size().to_dict() == {1: 12, 4: 11}
    # Nothing is renumbered: push 12 of block 1, which followed the break, is gone.
    assert kept.loc[kept["block"] == 1, "push #"].tolist() == [*range(1, 12), 13]
    assert exclusions[["block", "criterion", "pushes removed"]].values.tolist() == [
        [1, "push interval over 60 s", 1],
        [2, "fewer than 10 pushes", 1],
        [3, "non-standard schedules", 11],
    ]
    assert len(loaded) == 36  # the argument is not changed

    kept, exclusions = exclude(loaded, max_interval=300)
    assert kept.groupby("block").size().to_dict() == {1: 13, 4: 11}
    assert exclusions["block"].tolist() == [2, 3]


def test_load_data_reads_the_subjects_in_a_folder(tmp_path):
    sessions = {"20220104": [a_block(ONE_PUSH)]}
    for subject in ("marco", "dylan"):
        write_mat(tmp_path / f"data_{subject}.mat", sessions)
        sheet_for(sessions).to_excel(tmp_path / f"table_{subject}.xlsx", index=False)

    pushes, issues = load_data(tmp_path)
    assert pushes["subject"].tolist() == ["dylan", "marco"]
    assert issues.empty

    only_marco, _ = load_data(tmp_path, subjects=["marco"])
    assert only_marco["subject"].tolist() == ["marco"]

    with pytest.raises(FileNotFoundError):
        load_data(tmp_path / "nowhere")
