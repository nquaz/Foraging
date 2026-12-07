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

        # One row per push and one column per assignment, in the block's order.
        block = block.sort_values("push times", kind="stable")
        possible = block.drop_duplicates(BOX_POSITIONS)[BOX_POSITIONS].to_numpy()
        n_possible = len(possible)
        after = block["after"].to_numpy().reshape(-1, n_possible)
        start = block["before"].to_numpy()[:n_possible]
        counted = block["push times"].to_numpy()[::n_possible]
        # The belief at each time: row 0 is the starting belief.
        held = np.vstack([start, after])[np.searchsorted(counted, times, side="right")]

        boxes = box_by_position(true)
        for position, label in enumerate(BOX_POSITIONS):
            at_position = np.sort(
                made.loc[made["box position"] == position, "push times"].to_numpy()
            )
            # The last push at this position at or before each time, or the start.
            last = np.concatenate([[0.0], at_position])[
                np.searchsorted(at_position, times, side="right")
            ]
            waiting = reward_probability(
                (times - last)[:, None], possible[:, position], shape
            )
            tables.append(
                pd.DataFrame(
                    {
                        **dict(zip(BLOCK, key)),
                        "time": times,
                        "box position label": label,
                        "box": boxes[position],
                        "schedule": true[position],
                        "reward available": (held * waiting).sum(axis=1),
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
