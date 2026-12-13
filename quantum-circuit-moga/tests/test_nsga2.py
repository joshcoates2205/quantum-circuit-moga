import itertools
import math
import random

import pytest

from nsga2 import crowding_distance, dominates, non_dominated_sorting

# Objective vectors are (fidelity, size_term): fidelity is maximised, size_term is minimised.


# --- Dominance -------------------------------------------------------------------

@pytest.mark.parametrize("a,b,expected", [
    ((0.9, 5), (0.8, 5), True),    # higher fidelity, same size
    ((0.9, 5), (0.9, 8), True),    # same fidelity, smaller size
    ((0.9, 5), (0.8, 8), True),    # better on both
    ((0.9, 5), (0.9, 5), False),   # identical: neither dominates
    ((0.9, 8), (0.8, 5), False),   # a trade-off: neither dominates
    ((0.8, 5), (0.9, 8), False),
])
def test_dominates(a, b, expected):
    assert dominates(a, b) is expected


def test_dominance_is_never_mutual():
    points = [(random.random(), random.randint(1, 20)) for _ in range(40)]
    for a, b in itertools.product(points, repeat=2):
        assert not (dominates(a, b) and dominates(b, a))


# --- Non-dominated sorting -------------------------------------------------------

def test_sorting_finds_the_expected_fronts():
    fits = [
        (0.9, 2),   # 0  front 0
        (0.5, 1),   # 1  front 0
        (0.8, 3),   # 2  front 1 (dominated by 0)
        (0.4, 2),   # 3  front 1 (dominated by 1)
        (0.3, 4),   # 4  front 2
    ]
    fronts = non_dominated_sorting(list(range(len(fits))), fits)
    assert [sorted(f) for f in fronts] == [[0, 1], [2, 3], [4]]


def test_every_individual_appears_in_exactly_one_front():
    for _ in range(20):
        fits = [(random.random(), random.randint(1, 30)) for _ in range(60)]
        fronts = non_dominated_sorting(list(range(len(fits))), fits)
        flat = [i for front in fronts for i in front]
        assert sorted(flat) == list(range(len(fits)))


def test_no_one_in_a_front_dominates_anyone_else_in_it():
    fits = [(random.random(), random.randint(1, 30)) for _ in range(60)]
    for front in non_dominated_sorting(list(range(len(fits))), fits):
        for i, j in itertools.permutations(front, 2):
            assert not dominates(fits[i], fits[j])


def test_each_later_front_is_dominated_by_an_earlier_one():
    fits = [(random.random(), random.randint(1, 30)) for _ in range(60)]
    fronts = non_dominated_sorting(list(range(len(fits))), fits)
    for k in range(1, len(fronts)):
        for j in fronts[k]:
            assert any(dominates(fits[i], fits[j]) for i in fronts[k - 1])


def test_identical_individuals_share_the_first_front():
    fits = [(0.7, 4)] * 5
    assert non_dominated_sorting(list(range(5)), fits) == [[0, 1, 2, 3, 4]]


# --- Crowding distance -----------------------------------------------------------

def test_boundary_points_get_infinite_crowding_distance():
    fits = [(0.1, 1), (0.4, 3), (0.6, 5), (0.9, 8)]
    d = crowding_distance(fits)
    assert math.isinf(d[0]) and math.isinf(d[3])
    assert all(math.isfinite(x) for x in d[1:3])


def test_crowding_distance_matches_a_hand_calculation():
    fits = [(0.0, 0), (0.25, 2), (0.5, 4), (1.0, 10)]
    d = crowding_distance(fits)
    # Point 1: fidelity span (0.5 - 0.0) / 1.0 + size span (4 - 0) / 10 = 0.9
    # Point 2: fidelity span (1.0 - 0.25) / 1.0 + size span (10 - 2) / 10 = 1.55
    assert d[1] == pytest.approx(0.9)
    assert d[2] == pytest.approx(1.55)


def test_isolated_points_score_higher_than_crowded_ones():
    fits = [(0.0, 0), (0.10, 1), (0.11, 1.1), (0.12, 1.2), (0.7, 7), (1.0, 10)]
    d = crowding_distance(fits)
    assert d[4] > d[2]


def test_constant_objective_does_not_divide_by_zero():
    d = crowding_distance([(0.5, 3), (0.5, 3), (0.5, 3)])
    assert all(not math.isnan(x) for x in d)


# --- Objective encoding used in moga.py ------------------------------------------

def moga_objectives(fidelity, size, max_size, fid_weight=1, size_weight=1):
    """The objective vector moga.py builds for each individual before NSGA-II sorting."""
    return (fidelity * fid_weight, 1 - (size / max_size) + size_weight)


@pytest.mark.xfail(strict=True, reason=(
    "Known issue: moga.py encodes size as 1 - size/max_size + 1 (bigger = smaller circuit), "
    "but dominates() minimises the second objective, so at equal fidelity NSGA-II "
    "favours the larger circuit. Fix by passing size/max_size directly."
))
def test_smaller_circuit_wins_at_equal_fidelity():
    small = moga_objectives(fidelity=0.8, size=5, max_size=20)
    large = moga_objectives(fidelity=0.8, size=20, max_size=20)
    assert dominates(small, large)
