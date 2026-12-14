"""`Belief` and the task's beliefs on cases whose probabilities can be worked by hand."""

import numpy as np
import pandas as pd
import pytest

from foraging.belief import (
    PAIRS,
    Belief,
    assignment_beliefs,
    assignments,
    availability_belief,
    belief_measures,
    believed_schedules,
    best_box_disagreements,
    best_boxes,
    choice_beliefs,
    identity_beliefs,
    order_beliefs,
    reward_availability,
    reward_expectations,
    reward_probability,
    schedule_beliefs,
)
from foraging.data import BLOCK, BOX, BOX_LABELS, BOX_POSITIONS

SCHEDULES = (15.0, 21.0, 35.0)


def block(number, pushes, schedules=SCHEDULES, shape=1):
    """Pushes of one block of dylan's session 20220104.

    Args:
        number: The block number.
        pushes: A list of (time, box position, wait since the box's last push,
            rewarded).
        schedules: The schedule of each box position.
        shape: The gamma shape of the schedules.

    Returns:
        A table with one row per push.
    """
    times, positions, waits, rewarded = zip(*pushes)
    return pd.DataFrame(
        {
            "subject": "dylan",
            "session": 20220104,
            "block": number,
            "assigned schedules": [schedules] * len(pushes),
            "shape": shape,
            "push #": range(1, len(pushes) + 1),
            "push times": times,
            "push intervals": waits,
            "box position": positions,
            "box position label": [BOX_POSITIONS[i] for i in positions],
            "box": [
                BOX_LABELS[sorted(schedules).index(schedules[i])] for i in positions
            ],
            "schedule": [schedules[i] for i in positions],
            "reward outcomes": rewarded,
        }
    )


def test_a_belief_gives_the_probability_of_a_possibility():
    belief = Belief(["a", "b", "c"], [0.5, 0.3, 0.2])

    assert belief.probability("b") == 0.3
    with pytest.raises(ValueError):
        belief.probability("d")


def test_a_uniform_belief_gives_every_possibility_the_same_probability():
    assert Belief.uniform("abcd").probabilities.tolist() == [0.25] * 4


@pytest.mark.parametrize(
    "possibilities, probabilities",
    [
        (["a", "b"], [1.0]),
        (["a", "a"], [0.5, 0.5]),
        (["a", "b"], [1.5, -0.5]),
        (["a", "b"], [0.5, 0.6]),
    ],
)
def test_a_belief_refuses_what_is_not_a_distribution(possibilities, probabilities):
    with pytest.raises(ValueError):
        Belief(possibilities, probabilities)


def test_update_applies_bayes_rule_and_leaves_the_prior_alone():
    prior = Belief(["a", "b"], [0.5, 0.5])

    # 0.5 * 0.2 = 0.1 and 0.5 * 0.6 = 0.3, which sum to 0.4.
    posterior = prior.update([0.2, 0.6])

    assert posterior.probabilities == pytest.approx([0.25, 0.75])
    assert posterior.possibilities == ["a", "b"]
    assert prior.probabilities.tolist() == [0.5, 0.5]


def test_update_raises_for_evidence_that_the_belief_rules_out():
    with pytest.raises(ValueError, match="probability 0"):
        Belief(["a", "b"], [1.0, 0.0]).update([0.0, 0.5])


def test_samples_come_with_the_beliefs_probabilities_and_repeat_with_the_seed():
    belief = Belief(["a", "b", "c"], [0.5, 0.3, 0.2])

    samples = belief.sample(20_000, np.random.default_rng(0))

    share = pd.Series(samples).value_counts(normalize=True)
    assert share[["a", "b", "c"]].tolist() == pytest.approx([0.5, 0.3, 0.2], abs=0.01)
    assert samples == belief.sample(20_000, np.random.default_rng(0))


def test_reward_probability_is_the_gamma_cumulative_probability():
    # Shape 1 is exponential.
    assert reward_probability(10.0, 15.0, 1) == pytest.approx(1 - np.exp(-10 / 15))
    # Shape 2 with mean 20 has scale 10: 1 - exp(-x / 10) * (1 + x / 10).
    assert reward_probability(10.0, 20.0, 2) == pytest.approx(1 - 2 * np.exp(-1))
    assert reward_probability(0.0, 15.0, 1) == 0


def test_assignments_are_the_distinct_orders_of_the_schedules():
    assert len(assignments(SCHEDULES)) == 6
    assert assignments((7.0, 7.0, 21.0)) == [
        (7.0, 7.0, 21.0),
        (7.0, 21.0, 7.0),
        (21.0, 7.0, 7.0),
    ]


def test_a_rewarded_push_favours_a_fast_schedule_at_the_pushed_position():
    beliefs = assignment_beliefs(block(1, [(10.0, 0, 10.0, True)]))

    assert list(beliefs) == [
        *BLOCK,
        "push #",
        "push times",
        *BOX_POSITIONS,
        "true assignment",
        "before",
        "after",
    ]
    assert len(beliefs) == 6
    assert beliefs["before"].tolist() == pytest.approx([1 / 6] * 6)
    # The push was at S, so each assignment is weighed by the reward probability
    # of the schedule it gives S.
    weight = 1 - np.exp(-10 / beliefs["S"])
    assert beliefs["after"].tolist() == pytest.approx((weight / weight.sum()).tolist())
    used = beliefs[beliefs["true assignment"]]
    assert used[BOX_POSITIONS].values.tolist() == [list(SCHEDULES)]


def test_an_unrewarded_push_favours_a_slow_schedule_and_builds_on_the_last_push():
    pushes = block(1, [(10.0, 0, 10.0, True), (14.0, 1, 14.0, False)])

    beliefs = assignment_beliefs(pushes)

    first, second = beliefs[beliefs["push #"] == 1], beliefs[beliefs["push #"] == 2]
    assert second["before"].tolist() == first["after"].tolist()
    # The second push was at NE and went unrewarded after 14 s.
    weight = first["after"].to_numpy() * np.exp(-14 / second["NE"].to_numpy())
    assert second["after"].tolist() == pytest.approx((weight / weight.sum()).tolist())
    sums = beliefs.groupby("push #")[["before", "after"]].sum()
    assert sums.to_numpy().ravel().tolist() == pytest.approx([1, 1, 1, 1])


def test_each_block_starts_from_the_same_belief():
    pushes = pd.concat(
        [block(1, [(10.0, 0, 10.0, True)]), block(2, [(5.0, 2, 5.0, False)])]
    )

    beliefs = assignment_beliefs(pushes)

    assert beliefs["block"].tolist() == [1] * 6 + [2] * 6
    assert beliefs["before"].tolist() == pytest.approx([1 / 6] * 12)


def test_an_impossible_outcome_raises_with_the_block_and_push():
    # A reward with no wait has probability 0 under every assignment.
    with pytest.raises(ValueError, match="push 1"):
        assignment_beliefs(block(1, [(0.0, 0, 0.0, True)]))


def test_schedule_beliefs_sum_the_assignments_that_give_a_position_a_schedule():
    beliefs = assignment_beliefs(block(1, [(10.0, 0, 10.0, True)]))

    by_schedule = schedule_beliefs(beliefs)

    assert list(by_schedule) == [
        *BLOCK,
        "push #",
        "push times",
        "box position label",
        "box",
        "schedule",
        "before",
        "after",
    ]
    assert by_schedule["box position label"].tolist() == [
        position for position in BOX_POSITIONS for _ in range(3)
    ]
    assert by_schedule["schedule"].tolist() == list(SCHEDULES) * 3
    # S really has the 15 s schedule, NE the 21 s one and NW the 35 s one.
    assert by_schedule["box"].tolist() == ["fast"] * 3 + ["medium"] * 3 + ["slow"] * 3
    assert by_schedule["before"].tolist() == pytest.approx([1 / 3] * 9)
    # Two of the six assignments give S the 15 s schedule.
    fast_at_s = beliefs.loc[beliefs["S"] == 15.0, "after"].sum()
    assert by_schedule["after"].iloc[0] == pytest.approx(fast_at_s)
    sums = by_schedule.groupby("box position label")["after"].sum()
    assert sums.tolist() == pytest.approx([1, 1, 1])


def test_availability_belief_joins_assignments_with_waiting_rewards():
    belief = Belief([(15.0, 35.0), (35.0, 15.0)], [0.8, 0.2])

    joint = availability_belief(belief, waited=[10.0, 20.0], shape=1)

    assert len(joint.possibilities) == 8
    # Under the first assignment, the first position has schedule 15 and has
    # waited 10 s, and the second has schedule 35 and has waited 20 s.
    first, second = 1 - np.exp(-10 / 15), 1 - np.exp(-20 / 35)
    assert joint.probability(((15.0, 35.0), (True, False))) == pytest.approx(
        0.8 * first * (1 - second)
    )
    # The assignments keep their probabilities.
    kept = sum(
        probability
        for (assignment, _), probability in zip(
            joint.possibilities, joint.probabilities
        )
        if assignment == (15.0, 35.0)
    )
    assert kept == pytest.approx(0.8)


def test_reward_availability_averages_over_the_assignments_held_at_each_time():
    pushes = block(1, [(10.0, 0, 10.0, True)])
    beliefs = assignment_beliefs(pushes)

    available = reward_availability(beliefs, pushes, times=[6.0, 10.0, 16.0])

    assert list(available) == [
        *BLOCK,
        "time",
        "box position label",
        "box",
        "schedule",
        "reward available",
    ]
    assert available["box position label"].tolist() == BOX_POSITIONS * 3
    assert available["box"].tolist() == ["fast", "medium", "slow"] * 3
    by_time = available.groupby("time")["reward available"].apply(list)
    # Before the push every position is equally likely to have each schedule.
    start = np.mean([1 - np.exp(-6 / schedule) for schedule in SCHEDULES])
    assert by_time[6.0] == pytest.approx([start] * 3)
    # The push empties S at 10 s.
    assert by_time[10.0][0] == 0
    # Afterwards S has waited 6 s, under the belief the push left.
    after = beliefs["after"] * (1 - np.exp(-6 / beliefs["S"]))
    assert by_time[16.0][0] == pytest.approx(after.sum())


def test_a_push_left_out_of_the_evidence_still_restarts_the_wait():
    made = block(1, [(10.0, 0, 10.0, True), (70.0, 1, 70.0, False)])
    beliefs = assignment_beliefs(made.iloc[:1])

    available = reward_availability(beliefs, made, times=[75.0])

    # NE was pushed at 70 s, so it has waited 5 s, but the belief is the one the
    # first push left.
    expected = (beliefs["after"] * (1 - np.exp(-5 / beliefs["NE"]))).sum()
    assert available["reward available"].tolist()[1] == pytest.approx(expected)


def test_reward_availability_agrees_with_the_joint_availability_belief():
    pushes = block(1, [(10.0, 0, 10.0, True), (14.0, 1, 14.0, False)])
    beliefs = assignment_beliefs(pushes)

    available = reward_availability(beliefs, pushes, times=[20.0])

    # At 20 s the observer holds the belief the second push left, S has waited
    # 10 s, NE 6 s, and NW 20 s since the block started.
    last = beliefs[beliefs["push #"] == 2]
    held = Belief(
        [tuple(row) for row in last[BOX_POSITIONS].to_numpy().tolist()], last["after"]
    )
    joint = availability_belief(held, waited=[10.0, 6.0, 20.0], shape=1)
    # A position's probability is the sum over the joint possibilities in which a
    # reward waits there.
    summed = [
        sum(
            probability
            for (_, waiting), probability in zip(
                joint.possibilities, joint.probabilities
            )
            if waiting[position]
        )
        for position in range(len(BOX_POSITIONS))
    ]
    assert available["reward available"].tolist() == pytest.approx(summed)


def test_belief_measures_describe_each_push_in_bits():
    pushes = block(1, [(10.0, 0, 10.0, True), (14.0, 1, 14.0, False)])
    beliefs = assignment_beliefs(pushes)

    measures = belief_measures(beliefs)

    assert list(measures) == [
        *BLOCK,
        "push #",
        "push times",
        "true probability",
        "entropy",
        "information gain",
    ]
    assert measures["push #"].tolist() == [1, 2]
    for (_, of_push), (_, measured) in zip(
        beliefs.groupby("push #"), measures.iterrows()
    ):
        before, after = of_push["before"].to_numpy(), of_push["after"].to_numpy()
        true = of_push.loc[of_push["true assignment"], "after"].item()
        assert measured["true probability"] == pytest.approx(true)
        assert measured["entropy"] == pytest.approx(-(after * np.log2(after)).sum())
        assert measured["information gain"] == pytest.approx(
            (after * np.log2(after / before)).sum()
        )
    assert (measures["information gain"] > 0).all()


def test_belief_measures_at_the_extremes():
    beliefs = pd.DataFrame(
        {
            "subject": "dylan",
            "session": 20220104,
            "block": 1,
            "push #": [1, 1, 2, 2],
            "push times": [1.0, 1.0, 2.0, 2.0],
            "true assignment": [True, False, True, False],
            # The first push leaves the belief as it was, at one bit of entropy.
            # The second makes the true assignment certain, which gains that bit.
            "before": [0.5, 0.5, 0.5, 0.5],
            "after": [0.5, 0.5, 1.0, 0.0],
        }
    )

    measures = belief_measures(beliefs)

    assert measures["true probability"].tolist() == [0.5, 1.0]
    assert measures["entropy"].tolist() == [1.0, 0.0]
    assert measures["information gain"].tolist() == [0.0, 1.0]


def test_order_beliefs_sum_the_assignments_with_a_pair_in_its_true_order():
    # NW really has the fast schedule, S the medium one and NE the slow one.
    pushes = block(
        1, [(10.0, 2, 10.0, True), (14.0, 1, 14.0, False)], schedules=(21.0, 35.0, 15.0)
    )
    beliefs = assignment_beliefs(pushes)

    orders = order_beliefs(beliefs)

    assert PAIRS == ["fast vs medium", "fast vs slow", "medium vs slow"]
    assert list(orders) == [*BLOCK, "push #", "push times", *PAIRS]
    assert orders["push #"].tolist() == [1, 2]
    last = beliefs[beliefs["push #"] == 2]
    expected = [
        last.loc[last["NW"] < last["S"], "after"].sum(),
        last.loc[last["NW"] < last["NE"], "after"].sum(),
        last.loc[last["S"] < last["NE"], "after"].sum(),
    ]
    assert orders.loc[1, PAIRS].tolist() == pytest.approx(expected)
    # A reward at the fast box and none at the slow one both favour their order.
    assert (orders.loc[1, ["fast vs medium", "fast vs slow"]] > 0.5).all()


def test_order_beliefs_are_one_half_for_a_belief_that_knows_nothing():
    beliefs = assignment_beliefs(block(1, [(10.0, 0, 10.0, True)]))
    beliefs["after"] = beliefs["before"]

    assert order_beliefs(beliefs)[PAIRS].values.tolist() == [pytest.approx([0.5] * 3)]


def test_reward_expectations_compare_the_believed_probability_with_the_real_one():
    pushes = block(1, [(10.0, 0, 10.0, True), (30.0, 0, 20.0, False)])
    beliefs = assignment_beliefs(pushes)

    expected = reward_expectations(beliefs, pushes)

    assert list(expected) == [
        *BLOCK,
        "push #",
        "push times",
        "box",
        "reward outcomes",
        "reward probability",
        "believed reward probability",
        "mistaken schedule",
        "mistaken probability",
    ]
    assert expected["box"].tolist() == ["fast", "fast"]
    assert expected["reward outcomes"].tolist() == [True, False]
    # S really has the 15 s schedule, and had waited 10 s and then 20 s.
    assert expected["reward probability"].tolist() == pytest.approx(
        [1 - np.exp(-10 / 15), 1 - np.exp(-20 / 15)]
    )
    # Before the first push every schedule is equally likely at S.
    start = np.mean([1 - np.exp(-10 / schedule) for schedule in SCHEDULES])
    assert expected["believed reward probability"].iloc[0] == pytest.approx(start)
    assert expected["mistaken probability"].iloc[0] == pytest.approx(1 / 3)
    # Before the second, the belief is the one the first push left.
    second = beliefs[beliefs["push #"] == 2]
    believed = (second["before"] * (1 - np.exp(-20 / second["S"]))).sum()
    assert expected["believed reward probability"].iloc[1] == pytest.approx(believed)
    # The reward made the 21 s schedule the likelier of the two wrong ones.
    by_schedule = second.groupby("S")["before"].sum()
    assert expected["mistaken schedule"].iloc[1] == 21.0
    assert expected["mistaken probability"].iloc[1] == pytest.approx(by_schedule[21.0])


def test_reward_expectations_raise_for_a_push_that_is_not_in_the_pushes():
    pushes = block(1, [(10.0, 0, 10.0, True), (30.0, 0, 20.0, False)])

    with pytest.raises(ValueError, match="not in the pushes"):
        reward_expectations(assignment_beliefs(pushes), pushes.iloc[:1])


def test_best_boxes_compare_the_real_and_the_believed_best_before_each_push():
    pushes = block(
        1, [(10.0, 0, 10.0, True), (30.0, 1, 30.0, False), (40.0, 2, 40.0, True)]
    ).assign(**{"stay/switch": ["stay", "switch", "switch"]})
    beliefs = assignment_beliefs(pushes)

    best = best_boxes(beliefs, pushes)

    assert list(best) == [
        *BLOCK,
        "push #",
        "push times",
        "stay/switch",
        "pushed",
        "real best",
        "believed best",
        "real gap",
        "believed gap",
    ]
    assert best["pushed"].tolist() == ["S", "NE", "NW"]
    assert best["stay/switch"].tolist() == ["stay", "switch", "switch"]
    # Before the first push every position has waited 10 s and the belief knows
    # nothing, so it finds them equal and has no best box, while S really has the
    # shortest schedule.
    assert best.loc[0, "real best"] == "S"
    assert pd.isna(best.loc[0, "believed best"])
    assert np.isnan(best.loc[0, "real gap"]) and np.isnan(best.loc[0, "believed gap"])
    # Before the third push S has waited 30 s, NE 10 s and NW 40 s.
    waited = np.array([30.0, 10.0, 40.0])
    real = 1 - np.exp(-waited / np.array(SCHEDULES))
    third = beliefs[beliefs["push #"] == 3]
    believed = np.array(
        [
            (third["before"] * (1 - np.exp(-wait / third[position]))).sum()
            for wait, position in zip(waited, BOX_POSITIONS)
        ]
    )
    real_best, believed_best = real.argmax(), believed.argmax()
    assert best.loc[2, "real best"] == BOX_POSITIONS[real_best]
    assert best.loc[2, "believed best"] == BOX_POSITIONS[believed_best]
    assert best.loc[2, "real gap"] == pytest.approx(
        real[real_best] - real[believed_best]
    )
    assert best.loc[2, "believed gap"] == pytest.approx(
        believed[believed_best] - believed[real_best]
    )
    # The two disagree here: S is really the best, and NW is believed to be.
    assert (real_best, believed_best) == (0, 2)
    assert best.loc[2, "real gap"] > 0 and best.loc[2, "believed gap"] > 0


def test_best_boxes_count_the_wait_from_every_push_made():
    made = block(
        1, [(10.0, 0, 10.0, True), (70.0, 0, 60.0, False), (75.0, 1, 75.0, True)]
    ).assign(**{"stay/switch": ["stay", "stay", "switch"]})
    kept = made.iloc[[0, 2]]

    best = best_boxes(assignment_beliefs(kept), made)

    # Before the push at 75 s, S was last pushed at 70 s, by the push left out.
    # It has waited 5 s, so it is neither side's best.
    assert best["push #"].tolist() == [1, 3]
    assert best.loc[1, "real best"] != "S"
    assert best.loc[1, "believed best"] != "S"


def test_choice_beliefs_pair_each_belief_about_a_box_with_whether_it_was_pushed():
    # NE really has the fast schedule, S the medium one and NW the slow one.
    pushes = block(
        1, [(10.0, 1, 10.0, True), (14.0, 2, 14.0, False)], schedules=(21.0, 15.0, 35.0)
    )
    beliefs = assignment_beliefs(pushes)

    choices = choice_beliefs(beliefs, pushes)

    assert list(choices) == [
        *BLOCK,
        "push #",
        "push times",
        "box position label",
        "box",
        "believed box",
        "belief",
        "pushed",
    ]
    assert len(choices) == 2 * 3 * 3
    first, second = choices[choices["push #"] == 1], choices[choices["push #"] == 2]
    assert first["box position label"].tolist() == [
        position for position in BOX_POSITIONS for _ in range(3)
    ]
    assert first["believed box"].tolist() == BOX_LABELS * 3
    assert first["box"].tolist() == ["medium"] * 3 + ["fast"] * 3 + ["slow"] * 3
    # Before the first push the observer knows nothing. The push was at NE.
    assert first["belief"].tolist() == pytest.approx([1 / 3] * 9)
    assert first["pushed"].tolist() == [False] * 3 + [True] * 3 + [False] * 3
    # Before the second, at NW, the belief is the one the first push left.
    left = beliefs[beliefs["push #"] == 2]
    fast_at_ne = left.loc[left["NE"] == 15.0, "before"].sum()
    at_ne = second[second["box position label"] == "NE"]
    assert at_ne["belief"].iloc[0] == pytest.approx(fast_at_ne)
    assert at_ne["belief"].sum() == pytest.approx(1)
    assert second["pushed"].tolist() == [False] * 6 + [True] * 3


def test_choice_beliefs_raise_for_a_push_that_is_not_in_the_pushes():
    pushes = block(1, [(10.0, 0, 10.0, True), (30.0, 0, 20.0, False)])

    with pytest.raises(ValueError, match="not in the pushes"):
        choice_beliefs(assignment_beliefs(pushes), pushes.iloc[:1])


def test_best_box_disagreements_keep_the_switches_where_the_two_bests_differ():
    best = pd.DataFrame(
        {
            "subject": "dylan",
            "session": 20220104,
            "block": 1,
            "push #": range(1, 7),
            "push times": [5.0, 10.0, 15.0, 20.0, 25.0, 30.0],
            "stay/switch": ["switch", "switch", "switch", "stay", "switch", "switch"],
            "pushed": ["S", "NE", "NW", "S", "S", "S"],
            "real best": ["S", "S", "S", "S", "S", "S"],
            "believed best": ["NE", "NE", "NE", "NE", "S", None],
            "real gap": [0.1, 0.2, 0.3, 0.4, 0.0, np.nan],
            "believed gap": [0.01, 0.02, 0.03, 0.04, 0.0, np.nan],
        }
    )

    disagreements = best_box_disagreements(best)

    assert list(disagreements) == [
        *BLOCK,
        "push #",
        "push times",
        "chose real",
        "chose believed",
        "gap",
    ]
    # Push 4 repeats a box, at push 5 the two agree, and at push 6 the belief has
    # no best box.
    assert disagreements["push #"].tolist() == [1, 2, 3]
    assert disagreements["chose real"].tolist() == [True, False, False]
    assert disagreements["chose believed"].tolist() == [False, True, False]
    # The gap is the real one, then the believed one, then none for the third box.
    assert disagreements["gap"].tolist()[:2] == [0.1, 0.02]
    assert np.isnan(disagreements["gap"].iloc[2])


def test_identity_beliefs_sum_the_assignments_that_give_a_box_its_own_schedule():
    # NW really has the fast schedule, S the medium one and NE the slow one.
    pushes = block(
        1, [(10.0, 2, 10.0, True), (14.0, 1, 14.0, False)], schedules=(21.0, 35.0, 15.0)
    )
    beliefs = assignment_beliefs(pushes)

    identified = identity_beliefs(beliefs)

    assert list(identified) == [*BLOCK, "push #", "push times", "box", "identified"]
    assert identified["push #"].tolist() == [1] * 3 + [2] * 3
    assert identified["box"].tolist() == BOX_LABELS * 2
    assert identified["box"].dtype == BOX
    last = beliefs[beliefs["push #"] == 2]
    expected = [
        last.loc[last["NW"] == 15.0, "after"].sum(),
        last.loc[last["S"] == 21.0, "after"].sum(),
        last.loc[last["NE"] == 35.0, "after"].sum(),
    ]
    after_second = identified[identified["push #"] == 2].set_index("box")["identified"]
    assert after_second.tolist() == pytest.approx(expected)
    # A reward at the fast box and none at the slow one both help to place them.
    assert (after_second[["fast", "slow"]] > 1 / 3).all()


def test_identity_beliefs_are_one_third_for_a_belief_that_knows_nothing():
    beliefs = assignment_beliefs(block(1, [(10.0, 0, 10.0, True)]))
    beliefs["after"] = beliefs["before"]

    assert identity_beliefs(beliefs)["identified"].tolist() == pytest.approx(
        [1 / 3] * 3
    )


def test_believed_schedules_are_the_schedules_averaged_by_the_belief():
    # NE really has the fast schedule, S the medium one and NW the slow one.
    pushes = block(
        1, [(10.0, 1, 10.0, True), (14.0, 2, 14.0, False)], schedules=(21.0, 15.0, 35.0)
    )
    beliefs = assignment_beliefs(pushes)

    believed = believed_schedules(beliefs)

    assert list(believed) == [
        *BLOCK,
        "push #",
        "push times",
        "box position label",
        "box",
        "believed schedule",
    ]
    assert believed["push #"].tolist() == [1] * 3 + [2] * 3
    assert believed["box position label"].tolist() == BOX_POSITIONS * 2
    assert believed["box"].tolist() == ["medium", "fast", "slow"] * 2
    # Before the first push every schedule is equally likely at every position.
    assert believed["believed schedule"].iloc[:3].tolist() == pytest.approx(
        [(15 + 21 + 35) / 3] * 3
    )
    # Before the second, the reward at NE has made a short schedule likelier
    # there.
    left = beliefs[beliefs["push #"] == 2]
    at_ne = (left["before"] * left["NE"]).sum()
    assert believed["believed schedule"].iloc[4] == pytest.approx(at_ne)
    assert at_ne < (15 + 21 + 35) / 3
