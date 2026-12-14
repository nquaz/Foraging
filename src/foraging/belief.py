"""Beliefs about a block's hidden state, updated by Bayes' rule on what was observed.

A `Belief` is a probability for each of a finite list of possibilities. It knows
nothing about the task. The functions below it apply it to the task: an ideal
observer who knows a block's schedules and shape, but not which box position has
which schedule, and who sees the outcome of every push it is given.

An assignment is one way of giving the block's schedules to its box positions: a
tuple of schedules indexed by box position, like the `assigned schedules` of
`pushes`. The observer's belief about the block is a `Belief` over its assignments.

Whether a reward is waiting at a box position is not stored. Under an assignment it
depends only on the time since that position was last pushed, so its probability is
computed from a belief over assignments when asked for.
"""

from itertools import combinations, permutations, product

import numpy as np
import pandas as pd
from scipy.stats import gamma

from foraging.data import BLOCK, BOX, BOX_LABELS, BOX_POSITIONS


class Belief:
    """A probability for each of a finite list of possibilities.

    Attributes:
        possibilities: The possibilities, as a list.
        probabilities: The probability of each, as an array in the same order.
    """

    def __init__(self, possibilities, probabilities):
        """Make a belief from its possibilities and their probabilities.

        Args:
            possibilities: The possibilities. Each must be hashable, and none may
                repeat.
            probabilities: The probability of each, in the same order.

        Raises:
            ValueError: If the two differ in length, a possibility repeats, a
                probability is negative, or the probabilities do not sum to 1.
        """
        self.possibilities = list(possibilities)
        self.probabilities = np.array(probabilities, dtype=float)
        if len(self.possibilities) != len(self.probabilities):
            raise ValueError(
                f"{len(self.possibilities)} possibilities but "
                f"{len(self.probabilities)} probabilities"
            )
        if len(set(self.possibilities)) != len(self.possibilities):
            raise ValueError("a possibility repeats")
        if (self.probabilities < 0).any():
            raise ValueError("a probability is negative")
        if not np.isclose(self.probabilities.sum(), 1):
            raise ValueError(f"probabilities sum to {self.probabilities.sum():g}")

    @classmethod
    def uniform(cls, possibilities):
        """Make the belief that gives every possibility the same probability.

        Args:
            possibilities: The possibilities.

        Returns:
            The belief.
        """
        possibilities = list(possibilities)
        return cls(possibilities, np.full(len(possibilities), 1 / len(possibilities)))

    def probability(self, possibility):
        """Give the probability of one possibility.

        Args:
            possibility: One of the belief's possibilities.

        Returns:
            Its probability.

        Raises:
            ValueError: If it is not one of the belief's possibilities.
        """
        return float(self.probabilities[self.possibilities.index(possibility)])

    def sample(self, n, rng):
        """Draw possibilities at random, each with its probability.

        Args:
            n: How many to draw.
            rng: A `numpy.random.Generator`.

        Returns:
            A list of `n` possibilities, drawn independently.
        """
        drawn = rng.choice(len(self.possibilities), size=n, p=self.probabilities)
        return [self.possibilities[i] for i in drawn]

    def update(self, likelihoods):
        """Apply Bayes' rule for one piece of evidence.

        Each possibility's new probability is its old one times how likely the
        evidence is under it, divided by the sum of those products.

        Args:
            likelihoods: The probability of the evidence under each possibility, in
                the order of `possibilities`.

        Returns:
            A new belief over the same possibilities.

        Raises:
            ValueError: If the evidence has probability 0 under the belief, so that
                Bayes' rule has no answer.
        """
        weights = self.probabilities * np.asarray(likelihoods, dtype=float)
        if weights.sum() == 0:
            raise ValueError("the evidence has probability 0 under the belief")
        return Belief(self.possibilities, weights / weights.sum())


def reward_probability(waited, schedule, shape):
    """Give the probability that a reward is waiting at a box.

    The wait a box draws at each push has a gamma distribution with the box's shape
    and with its schedule as the mean. A reward is waiting once that wait has
    passed, so the probability is the distribution's cumulative probability at the
    time waited. This is also the probability that a push after that time is
    rewarded. The cap on the waits in the data files is left out: the subject does
    not know of it.

    Args:
        waited: Seconds since the box's last push, or since the block started.
        schedule: The box's mean time to reward, in seconds.
        shape: The gamma shape. With 1 the result is 1 - exp(-waited / schedule).

    Returns:
        The probability, as an array when an argument is one.
    """
    return gamma.cdf(waited, shape, scale=np.asarray(schedule) / shape)


def box_by_position(assignment):
    """Label each box position by the rank of the schedule an assignment gives it.

    Args:
        assignment: A tuple of schedules indexed by box position.

    Returns:
        A list of box labels indexed by box position, "fast" for the shortest
        schedule. Equal schedules are ranked in the order of their positions, as
        `load_data` ranks them.
    """
    ranks = np.argsort(np.argsort(assignment, kind="stable"), kind="stable")
    return [BOX_LABELS[rank] for rank in ranks]


def assignments(schedules):
    """List every way of giving a block's schedules to its box positions.

    Args:
        schedules: The block's schedules, one per box position.

    Returns:
        A sorted list of tuples of schedules indexed by box position, without
        repeats.
    """
    return sorted(set(permutations(schedules)))


def assignment_beliefs(pushes):
    """Follow an ideal observer's belief about each block's assignment, push by push.

    The observer knows the block's schedules and shape. It starts each block giving
    every assignment the same probability, and applies Bayes' rule at each push: a
    push after waiting `push intervals` seconds is rewarded with the
    `reward_probability` of the schedule that the assignment gives the pushed box
    position. Only the pushes in `pushes` are evidence.

    The push intervals must be the ones `load_data` computed from every push the
    subject made, which `exclude` leaves as they are: the time a box really waited
    does not change when a push is set aside.

    Args:
        pushes: One row per push, with the block identity columns and "push #",
            "push times", "push intervals", "box position", "reward outcomes",
            "assigned schedules" and "shape".

    Returns:
        A new table with one row per block, push and assignment, sorted by block
        and push time. Its columns are the block identity columns, "push #", "push
        times", one column per box position ("S", "NE", "NW") with the schedule the
        assignment gives it, "true assignment" (whether the block used it),
        "before" (the assignment's probability just before the push) and "after"
        (just after). The first push's "before" is the starting belief, and each
        later one is the previous push's "after".

    Raises:
        ValueError: If a push's outcome has probability 0 under the belief before
            it.
    """
    tables = []
    for key, block in pushes.groupby(BLOCK):
        block = block.sort_values("push times", kind="stable")
        true = tuple(block["assigned schedules"].iloc[0])
        possible = assignments(true)
        # One row per push and one column per assignment: the schedule that the
        # assignment gives the pushed position, then how likely the outcome is.
        pushed = np.array(possible)[:, block["box position"].to_numpy()].T
        p_reward = reward_probability(
            block["push intervals"].to_numpy()[:, None],
            pushed,
            block["shape"].to_numpy()[:, None],
        )
        rewarded = block["reward outcomes"].to_numpy(dtype=bool)[:, None]
        likelihoods = np.where(rewarded, p_reward, 1 - p_reward)

        belief = Belief.uniform(possible)
        before, after = [], []
        for number, likelihood in zip(block["push #"], likelihoods):
            before.append(belief.probabilities)
            try:
                belief = belief.update(likelihood)
            except ValueError as error:
                raise ValueError(f"block {key}, push {number}: {error}") from error
            after.append(belief.probabilities)

        n_pushes, n_possible = len(block), len(possible)
        tables.append(
            pd.DataFrame(
                {
                    **dict(zip(BLOCK, key)),
                    "push #": np.repeat(block["push #"].to_numpy(), n_possible),
                    "push times": np.repeat(block["push times"].to_numpy(), n_possible),
                    **dict(zip(BOX_POSITIONS, np.tile(possible, (n_pushes, 1)).T)),
                    "true assignment": np.tile(
                        [assignment == true for assignment in possible], n_pushes
                    ),
                    "before": np.concatenate(before),
                    "after": np.concatenate(after),
                }
            )
        )
    return pd.concat(tables, ignore_index=True)


def belief_measures(beliefs):
    """Summarise the belief at each push in three numbers.

    The probability of the true assignment and the entropy describe the belief just
    after the push. The entropy is that of the belief over the assignments, in
    bits: it is log2 of their number when all are equally likely and 0 when one is
    certain. The information gain is what the push taught the observer: the
    Kullback-Leibler divergence of the belief after the push from the belief before
    it, in bits, which is the sum over the assignments of
    after * log2(after / before). It is 0 for a push that leaves the belief as it
    was, and never negative. An assignment with a probability of 0 adds nothing to
    either sum.

    Args:
        beliefs: The table from `assignment_beliefs`.

    Returns:
        A new table with one row per block and push, sorted by block and push time.
        Its columns are the block identity columns, "push #", "push times", "true
        probability", "entropy" and "information gain".
    """
    before, after = beliefs["before"].to_numpy(), beliefs["after"].to_numpy()
    held = after > 0
    # Where `after` is 0 the logarithms are not needed, and are left at 0.
    log_after = np.log2(after, out=np.zeros_like(after), where=held)
    log_before = np.log2(before, out=np.zeros_like(before), where=held)
    terms = beliefs[[*BLOCK, "push #", "push times"]].assign(
        **{
            "true probability": after * beliefs["true assignment"],
            "entropy": -after * log_after,
            "information gain": after * (log_after - log_before),
        }
    )
    return (
        terms.groupby([*BLOCK, "push #", "push times"])
        .sum()
        .reset_index()
        .sort_values([*BLOCK, "push times"], kind="stable")
        .reset_index(drop=True)
    )


def identity_beliefs(beliefs):
    """Give the probability that each box is taken for the box it is, per push.

    The fast box is identified under an assignment when the assignment gives the
    position that really has the fastest schedule that schedule, and likewise the
    medium and the slow box. The probability is the sum over those assignments of
    their probability just after the push. With three schedules it is one third
    when the observer knows nothing and 1 when it is sure of the box.

    Args:
        beliefs: The table from `assignment_beliefs`.

    Returns:
        A new table with one row per block, push and box, sorted by block, push
        time and box. Its columns are the block identity columns, "push #", "push
        times", "box" (the label the box really has) and "identified" (the
        probability).
    """
    push = [*BLOCK, "push #", "push times"]
    tables = []
    for _, block in beliefs.groupby(BLOCK):
        true = block.loc[block["true assignment"], BOX_POSITIONS].iloc[0]
        for position, box in zip(BOX_POSITIONS, box_by_position(tuple(true))):
            given = block["after"] * (block[position] == true[position])
            tables.append(
                block[push]
                .assign(box=box, identified=given)
                .groupby([*push, "box"])["identified"]
                .sum()
                .reset_index()
            )
    return (
        pd.concat(tables, ignore_index=True)
        .astype({"box": BOX})
        .sort_values([*BLOCK, "push times", "box"], kind="stable")
        .reset_index(drop=True)
    )


# The pairs of boxes, named by their labels, as in "fast vs slow".
PAIRS = [f"{first} vs {second}" for first, second in combinations(BOX_LABELS, 2)]


def order_beliefs(beliefs):
    """Give the probability that each pair of boxes is in its true order, per push.

    A pair is in its true order under an assignment when the assignment gives the
    box that really has the shorter schedule the shorter of the two schedules. The
    probability is the sum over those assignments of their probability just after
    the push. It is one half when the observer knows nothing about the pair and 1
    when it is sure. All three pairs are in order only under the true assignment.

    Args:
        beliefs: The table from `assignment_beliefs`.

    Returns:
        A new table with one row per block and push, sorted by block and push time.
        Its columns are the block identity columns, "push #", "push times" and one
        column per pair of `PAIRS`.
    """
    tables = []
    for _, block in beliefs.groupby(BLOCK):
        true = block.loc[block["true assignment"], BOX_POSITIONS].iloc[0]
        # The box positions from the one that really is fast to the slow one.
        labels = box_by_position(tuple(true))
        by_rank = [BOX_POSITIONS[labels.index(box)] for box in BOX_LABELS]
        in_order = {
            pair: block["after"] * (block[shorter] < block[longer])
            for pair, (shorter, longer) in zip(PAIRS, combinations(by_rank, 2))
        }
        tables.append(
            block[[*BLOCK, "push #", "push times"]]
            .assign(**in_order)
            .groupby([*BLOCK, "push #", "push times"])
            .sum()
            .reset_index()
            .sort_values("push times", kind="stable")
        )
    return pd.concat(tables, ignore_index=True)


def schedule_beliefs(beliefs):
    """Give the probability that each box position has each schedule, push by push.

    A position has a schedule under some assignments and not others, so the
    probability is the sum over the assignments that give it that schedule.

    Args:
        beliefs: The table from `assignment_beliefs`.

    Returns:
        A new table with one row per block, push, box position and schedule, sorted
        by block, push time, box position and schedule. Its columns are the block
        identity columns, "push #", "push times", "box position label", "box" (the
        position's label by the rank of the schedule it really has), "schedule",
        "before" and "after". For each push and position, "before" and "after" each
        sum to 1 over the schedules.
    """
    push = [*BLOCK, "push #", "push times"]
    long = beliefs.melt(
        id_vars=[*push, "true assignment", "before", "after"],
        value_vars=BOX_POSITIONS,
        var_name="box position label",
        value_name="schedule",
    )
    # Each position's label, from the schedule the block's own assignment gives it.
    true = beliefs[beliefs["true assignment"]].drop_duplicates(BLOCK)
    true = pd.DataFrame(
        {
            **{
                name: np.repeat(true[name].to_numpy(), len(BOX_POSITIONS))
                for name in BLOCK
            },
            "box position label": BOX_POSITIONS * len(true),
            "box": [
                box
                for assignment in true[BOX_POSITIONS].itertuples(index=False)
                for box in box_by_position(tuple(assignment))
            ],
        }
    ).astype({"box": BOX})

    position = long["box position label"].map(BOX_POSITIONS.index)
    summed = (
        long.assign(position=position)
        .groupby([*push, "position", "box position label", "schedule"])[
            ["before", "after"]
        ]
        .sum()
        .reset_index()
        .sort_values([*BLOCK, "push times", "position", "schedule"], kind="stable")
        .drop(columns="position")
    )
    labelled = summed.merge(
        true[[*BLOCK, "box position label", "box"]], on=[*BLOCK, "box position label"]
    )
    return labelled[
        [*push, "box position label", "box", "schedule", "before", "after"]
    ].reset_index(drop=True)


def believed_schedules(beliefs):
    """Give the schedule the observer expects of each box position, push by push.

    The believed schedule of a position is the mean of the block's schedules by the
    probability, just before the push, that the position has each. It is the
    shortest schedule when the observer is sure the position is the fast box, the
    longest when it is sure it is the slow one, and in between when it is unsure.

    Args:
        beliefs: The table from `assignment_beliefs`.

    Returns:
        A new table with one row per block, push and box position, sorted in that
        order by push time. Its columns are the block identity columns, "push #",
        "push times", "box position label", "box" (the label the position really
        has) and "believed schedule" (in seconds).
    """
    rows = schedule_beliefs(beliefs)
    at_a_push = [*BLOCK, "push #", "push times", "box position label", "box"]
    return (
        rows.assign(**{"believed schedule": rows["before"] * rows["schedule"]})
        .groupby(at_a_push, sort=False, observed=True)["believed schedule"]
        .sum()
        .reset_index()
    )


def choice_beliefs(beliefs, pushes):
    """Pair what the observer believed of each box with whether it was pushed next.

    Just before a push, the observer gives each box position a probability of
    having each of the block's schedules. Naming a schedule by its rank, these are
    its beliefs that the position is the fast, the medium and the slow box. Each
    is set beside whether the subject then pushed that position.

    Args:
        beliefs: The table from `assignment_beliefs`.
        pushes: The pushes it was made from, with the block identity columns,
            "push #" and "box".

    Returns:
        A new table with one row per block, push, box position and believed box,
        sorted in that order by push time. Its columns are the block identity
        columns, "push #", "push times", "box position label", "box" (the label
        the position really has), "believed box" (the label the belief is about),
        "belief" (its probability just before the push) and "pushed" (whether the
        push was at this position). Of a push's rows, three have "pushed" set: the
        pushed position's.

    Raises:
        ValueError: If a push of `beliefs` is not in `pushes`.
    """
    push = [*BLOCK, "push #"]
    rows = schedule_beliefs(beliefs)
    # A position's rows are sorted by schedule, so they run from fast to slow.
    rank = rows.groupby([*push, "box position label"], sort=False).cumcount()
    rows = rows.assign(**{"believed box": np.array(BOX_LABELS)[rank]}).astype(
        {"believed box": BOX}
    )
    rows = rows.merge(
        pushes[[*push, "box"]].rename(columns={"box": "pushed box"}),
        on=push,
        how="left",
        validate="m:1",
    )
    if rows["pushed box"].isna().any():
        raise ValueError("a push of the beliefs is not in the pushes")
    rows = rows.assign(
        belief=rows["before"],
        pushed=rows["box"].astype(str) == rows["pushed box"].astype(str),
    )
    return rows[
        [
            *push,
            "push times",
            "box position label",
            "box",
            "believed box",
            "belief",
            "pushed",
        ]
    ]


def reward_expectations(beliefs, pushes):
    """Compare the reward probability the observer expects at a push with the real one.

    The real reward probability of a push is the `reward_probability` of the time
    its box had waited under the schedule the box really has. The visual cue shows
    this value. The believed one is that probability averaged over the schedules
    the observer thinks the box may have, by their probabilities just before the
    push. The two differ only when the observer is unsure of, or wrong about, the
    pushed box's schedule.

    The mistaken schedule is the wrong schedule the observer finds most likely for
    the pushed box just before the push, and the mistaken probability is how likely
    it finds it. A push with a high mistaken probability is one where the observer
    is confidently wrong about the box.

    Args:
        beliefs: The table from `assignment_beliefs`.
        pushes: The pushes it was made from, with the block identity columns and
            "push #", "box position", "box", "schedule", "shape", "push intervals"
            and "reward outcomes".

    Returns:
        A new table with one row per block and push, sorted by block and push time.
        Its columns are the block identity columns, "push #", "push times", "box",
        "reward outcomes", "reward probability", "believed reward probability",
        "mistaken schedule" and "mistaken probability".

    Raises:
        ValueError: If a push of `beliefs` is not in `pushes`.
    """
    push = [*BLOCK, "push #"]
    described = [*push, "box position", "box", "schedule", "shape", "push intervals"]
    rows = beliefs.merge(
        pushes[[*described, "reward outcomes"]], on=push, how="left", validate="m:1"
    )
    if rows["box position"].isna().any():
        raise ValueError("a push of the beliefs is not in the pushes")

    # The schedule each assignment gives the pushed position.
    given = rows[BOX_POSITIONS].to_numpy()[
        np.arange(len(rows)), rows["box position"].to_numpy(dtype=int)
    ]
    waiting = reward_probability(rows["push intervals"], given, rows["shape"])
    rows = rows.assign(given=given, believed=rows["before"] * waiting)

    per_push = rows.groupby(push, sort=False)
    expected = per_push[["push times", "box", "reward outcomes"]].first()
    pushed = per_push[["push intervals", "schedule", "shape"]].first()
    expected["reward probability"] = reward_probability(
        pushed["push intervals"], pushed["schedule"], pushed["shape"]
    )
    expected["believed reward probability"] = per_push["believed"].sum()
    # The probability of each wrong schedule for the pushed box, and the largest.
    wrong = (
        rows[rows["given"] != rows["schedule"]]
        .groupby([*push, "given"], sort=False)["before"]
        .sum()
        .reset_index()
        .sort_values("before", kind="stable")
        .drop_duplicates(push, keep="last")
        .set_index(push)
    )
    expected["mistaken schedule"] = wrong["given"]
    expected["mistaken probability"] = wrong["before"]
    return (
        expected.reset_index()
        .sort_values([*BLOCK, "push times"], kind="stable")
        .reset_index(drop=True)
    )


def _by_push(block):
    """Lay one block's beliefs out with a row per push and a column per assignment.

    Args:
        block: The rows of `assignment_beliefs` for one block, in the order that
            function returns them.

    Returns:
        A tuple (possible, numbers, times, before, after). `possible` has a row per
        assignment with the schedule it gives each box position. `numbers` and
        `times` are the pushes' "push #" and "push times". `before` and `after`
        have a row per push and a column per assignment.
    """
    block = block.sort_values("push times", kind="stable")
    possible = block.drop_duplicates(BOX_POSITIONS)[BOX_POSITIONS].to_numpy()
    n_possible = len(possible)
    return (
        possible,
        block["push #"].to_numpy()[::n_possible],
        block["push times"].to_numpy()[::n_possible],
        block["before"].to_numpy().reshape(-1, n_possible),
        block["after"].to_numpy().reshape(-1, n_possible),
    )


def _waited(made, times, counting_a_push_then):
    """Give how long each box position had waited at each of some times.

    Args:
        made: Every push made in one block, with "push times" and "box position".
        times: The times, in seconds on the block's clock.
        counting_a_push_then: Whether a push made exactly at a time has already
            restarted its box's wait.

    Returns:
        An array with a row per time and a column per box position: the seconds
        since the position's last push, or since the block started.
    """
    waited = np.empty((len(times), len(BOX_POSITIONS)))
    for position in range(len(BOX_POSITIONS)):
        at_position = np.sort(
            made.loc[made["box position"] == position, "push times"].to_numpy()
        )
        earlier = np.searchsorted(
            at_position, times, side="right" if counting_a_push_then else "left"
        )
        waited[:, position] = times - np.concatenate([[0.0], at_position])[earlier]
    return waited


def _believed(held, waited, possible, shape):
    """Average each position's reward probability over the assignments.

    Args:
        held: The belief at each time: a row per time, a column per assignment.
        waited: The array from `_waited` for the same times.
        possible: The schedule each assignment gives each position.
        shape: The gamma shape of the block's schedules.

    Returns:
        An array with a row per time and a column per box position.
    """
    under = reward_probability(waited[:, None, :], possible[None, :, :], shape)
    return (held[:, :, None] * under).sum(axis=1)


def _best(probabilities):
    """Find each row's largest probability, unless two share it.

    Args:
        probabilities: An array with a row per push and a column per position.

    Returns:
        The index of each row's largest value, or -1 where the two largest are
        equal, so that no position is the best.
    """
    ordered = np.sort(probabilities, axis=1)
    tied = np.isclose(ordered[:, -1], ordered[:, -2], rtol=0, atol=1e-12)
    return np.where(tied, -1, probabilities.argmax(axis=1))


def best_boxes(beliefs, made):
    """Find the box most likely to pay just before each push, really and as believed.

    Just before a push, every box position has waited some time since its last
    push. Its real reward probability is the `reward_probability` of that time
    under the schedule it really has, which is what the visual cue shows. Its
    believed one is that probability averaged over the observer's belief just
    before the push. The real best box is the position with the highest real
    probability, and the believed best the one with the highest believed
    probability. Where two positions share the highest, as two boxes do that the
    observer cannot yet tell apart, there is no best box and it is missing.

    Where the two differ, each side has a gap: how much better its own best box
    looks to it than the other side's best box. The real gap is the real
    probability of the real best minus that of the believed best. The believed
    gap is the believed probability of the believed best minus that of the real
    best. Both are 0 where the two agree and missing where either has no best.

    Args:
        beliefs: The table from `assignment_beliefs`, with its rows in the order
            that function returns them.
        made: One row per push made in its blocks, including the ones left out of
            `beliefs`, with the block identity columns and "push #", "push times",
            "box position", "box position label", "stay/switch", "assigned
            schedules" and "shape". Any push restarts a box's wait.

    Returns:
        A new table with one row per block and push of `beliefs`, sorted by block
        and push time. Its columns are the block identity columns, "push #", "push
        times", "stay/switch", "pushed", "real best" and "believed best" (box
        position labels), "real gap" and "believed gap".

    Raises:
        KeyError: If a block or a push of `beliefs` is not in `made`.
    """
    made_by_block = dict(tuple(made.groupby(BLOCK)))
    labels = np.array([*BOX_POSITIONS, None], dtype=object)
    tables = []
    for key, block in beliefs.groupby(BLOCK):
        of_block = made_by_block[key]
        true = np.array(of_block["assigned schedules"].iloc[0], dtype=float)
        shape = of_block["shape"].iloc[0]
        possible, numbers, times, before, _ = _by_push(block)

        # A push at one of these times is the push being decided, so it has not
        # restarted its box's wait yet.
        waited = _waited(of_block, times, counting_a_push_then=False)
        real = reward_probability(waited, true, shape)
        believed = _believed(before, waited, possible, shape)
        real_best, believed_best = _best(real), _best(believed)
        row = np.arange(len(times))
        unknown = (real_best == -1) | (believed_best == -1)
        described = of_block.set_index("push #").loc[numbers]
        tables.append(
            pd.DataFrame(
                {
                    **dict(zip(BLOCK, key)),
                    "push #": numbers,
                    "push times": times,
                    "stay/switch": described["stay/switch"].to_numpy(),
                    "pushed": described["box position label"].to_numpy(),
                    "real best": labels[real_best],
                    "believed best": labels[believed_best],
                    "real gap": np.where(
                        unknown, np.nan, real[row, real_best] - real[row, believed_best]
                    ),
                    "believed gap": np.where(
                        unknown,
                        np.nan,
                        believed[row, believed_best] - believed[row, real_best],
                    ),
                }
            )
        )
    return pd.concat(tables, ignore_index=True)


def best_box_disagreements(best):
    """Say which side the subject went with where the two best boxes differ.

    A disagreement is a push at which the subject switched boxes and the real best
    box and the believed best box are two different boxes. A push at the same box
    again is left out: that box had just been emptied and is neither side's best.
    So is a push at which either side has no best box.

    The gap is how much better the chosen box was than the other side's best box,
    by the side the subject went with: the real gap where it chose the real best
    box and the believed gap where it chose the believed best. It is missing where
    the subject chose the third box.

    Args:
        best: The table from `best_boxes`.

    Returns:
        A new table with one row per disagreement, in the order of `best`. Its
        columns are the block identity columns, "push #", "push times", "chose
        real" and "chose believed" (whether the pushed box was that side's best)
        and "gap".
    """
    differ = (
        (best["stay/switch"] == "switch")
        & best["real best"].notna()
        & best["believed best"].notna()
        & (best["real best"] != best["believed best"])
    )
    rows = best[differ]
    chose_real = rows["pushed"] == rows["real best"]
    chose_believed = rows["pushed"] == rows["believed best"]
    gap = np.select(
        [chose_real, chose_believed],
        [rows["real gap"], rows["believed gap"]],
        default=np.nan,
    )
    return rows[[*BLOCK, "push #", "push times"]].assign(
        **{"chose real": chose_real, "chose believed": chose_believed, "gap": gap}
    )


def availability_belief(belief, waited, shape):
    """Extend a belief over assignments to whether a reward waits at each position.

    Under an assignment, each box position has a reward waiting with its
    `reward_probability`, independently of the others. The result is the joint
    belief: it can be asked for the probability of an assignment together with a
    pattern of waiting rewards, and sampled for both.

    Args:
        belief: A `Belief` over assignments.
        waited: Seconds since each box position's last push, or since the block
            started, indexed by box position.
        shape: The gamma shape of the block's schedules.

    Returns:
        A `Belief` whose possibilities are pairs (assignment, available), where
        `available` is a tuple of booleans indexed by box position.
    """
    possibilities, probabilities = [], []
    for assignment, probability in zip(belief.possibilities, belief.probabilities):
        waiting = reward_probability(waited, assignment, shape)
        for available in product([False, True], repeat=len(assignment)):
            possibilities.append((assignment, available))
            probabilities.append(
                probability * np.where(available, waiting, 1 - waiting).prod()
            )
    return Belief(possibilities, probabilities)


def reward_availability(beliefs, pushes, times):
    """Give the observer's probability that a reward waits at each box, over time.

    At each time the observer holds the belief left by the last push of `beliefs`
    at or before it, or the starting belief before the first. Each box position's
    probability is its `reward_probability` for the time since its last push,
    averaged over the assignments by their probabilities.

    The time since a position's last push is counted from `pushes`, which should
    hold every push the subject made, including those left out of `beliefs` as
    evidence: a push restarts the box's wait whether or not it is counted.

    Args:
        beliefs: The table from `assignment_beliefs`, with its rows in the order
            that function returns them.
        pushes: One row per push made in the blocks of `beliefs`, with the block
            identity columns and "push times", "box position", "assigned schedules"
            and "shape".
        times: The times to evaluate, in seconds on the block's clock.

    Returns:
        A new table with one row per block, time and box position, sorted in that
        order. Its columns are the block identity columns, "time", "box position
        label", "box", "schedule" and "reward available" (the probability).

    Raises:
        KeyError: If a block of `beliefs` has no pushes in `pushes`.
    """
    times = np.asarray(times, dtype=float)
    by_block = dict(tuple(pushes.groupby(BLOCK)))
    tables = []
    for key, block in beliefs.groupby(BLOCK):
        made = by_block[key]
        true = tuple(made["assigned schedules"].iloc[0])
        shape = made["shape"].iloc[0]

        possible, _, counted, before, after = _by_push(block)
        # The belief at each time: row 0 is the starting belief.
        held = np.vstack([before[:1], after])[
            np.searchsorted(counted, times, side="right")
        ]
        waited = _waited(made, times, counting_a_push_then=True)
        available = _believed(held, waited, possible, shape)

        boxes = box_by_position(true)
        for position, label in enumerate(BOX_POSITIONS):
            tables.append(
                pd.DataFrame(
                    {
                        **dict(zip(BLOCK, key)),
                        "time": times,
                        "box position label": label,
                        "box": boxes[position],
                        "schedule": true[position],
                        "reward available": available[:, position],
                    }
                )
            )
    table = pd.concat(tables, ignore_index=True).astype({"box": BOX})
    position = table["box position label"].map(BOX_POSITIONS.index)
    return (
        table.assign(position=position)
        .sort_values([*BLOCK, "time", "position"], kind="stable")
        .drop(columns="position")
        .reset_index(drop=True)
    )
