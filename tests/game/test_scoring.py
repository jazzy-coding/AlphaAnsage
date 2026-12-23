"""Unit tests for alphaansage.game.scoring.

An exact bid scores 20 plus 10 per trick taken, so an exact zero bid scores 20.
A missed bid loses 10 per trick of difference, whether the player took too many
tricks or too few.
"""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from alphaansage.game.cards import DECK
from alphaansage.game.scoring import round_score

MAX_HAND = len(DECK) // 3  # The largest hand: the final round with 3 players.

counts = st.integers(0, MAX_HAND)


# --------------------------------------------------------------- exact bids
@pytest.mark.parametrize(
    ("bid", "expected"),
    [
        pytest.param(0, 20, id="zero"),
        pytest.param(1, 30, id="one"),
        pytest.param(2, 40, id="two"),
        pytest.param(5, 70, id="five"),
        pytest.param(MAX_HAND, 220, id="max-hand"),
    ],
)
def test_exact_bid(bid: int, expected: int) -> None:
    assert round_score(bid, bid) == expected


@given(counts)
def test_exact_bid_scores_20_plus_10_per_trick(tricks: int) -> None:
    assert round_score(tricks, tricks) == 20 + 10 * tricks


@given(counts)
def test_exact_bid_is_positive(tricks: int) -> None:
    assert round_score(tricks, tricks) > 0


# --------------------------------------------------------------- missed bids
@pytest.mark.parametrize(
    ("bid", "tricks_taken", "expected"),
    [
        # Took fewer tricks than bid.
        pytest.param(1, 0, -10, id="under-by-one"),
        pytest.param(3, 1, -20, id="under-by-two"),
        pytest.param(5, 0, -50, id="took-none"),
        # Took more tricks than bid.
        pytest.param(0, 1, -10, id="zero-bid-took-one"),
        pytest.param(0, 3, -30, id="zero-bid-took-three"),
        pytest.param(2, 5, -30, id="over-by-three"),
        pytest.param(0, MAX_HAND, -10 * MAX_HAND, id="zero-bid-took-all"),
        pytest.param(MAX_HAND, 0, -10 * MAX_HAND, id="max-bid-took-none"),
    ],
)
def test_missed_bid(bid: int, tricks_taken: int, expected: int) -> None:
    assert round_score(bid, tricks_taken) == expected


@given(counts, counts)
def test_missed_bid_loses_10_per_trick_of_difference(bid: int, tricks_taken: int) -> None:
    if bid != tricks_taken:
        assert round_score(bid, tricks_taken) == -10 * abs(bid - tricks_taken)


@given(counts, counts)
def test_missed_bid_is_negative(bid: int, tricks_taken: int) -> None:
    if bid != tricks_taken:
        assert round_score(bid, tricks_taken) < 0


@given(counts, counts)
def test_over_and_under_by_the_same_amount_score_the_same(bid: int, tricks_taken: int) -> None:
    assert round_score(bid, tricks_taken) == round_score(tricks_taken, bid)


@given(counts, counts)
def test_score_is_a_multiple_of_10(bid: int, tricks_taken: int) -> None:
    assert round_score(bid, tricks_taken) % 10 == 0


@given(counts, counts)
def test_exact_bid_beats_any_miss(bid: int, tricks_taken: int) -> None:
    if bid != tricks_taken:
        assert round_score(bid, bid) > round_score(bid, tricks_taken)


# --------------------------------------------------------------- bad input
@pytest.mark.parametrize(
    ("bid", "tricks_taken"),
    [
        pytest.param(-1, 0, id="negative-bid"),
        pytest.param(-5, 3, id="very-negative-bid"),
    ],
)
def test_negative_bid_raises(bid: int, tricks_taken: int) -> None:
    with pytest.raises(ValueError, match="bid"):
        round_score(bid, tricks_taken)


@pytest.mark.parametrize(
    ("bid", "tricks_taken"),
    [
        pytest.param(0, -1, id="negative-tricks"),
        pytest.param(3, -5, id="very-negative-tricks"),
    ],
)
def test_negative_tricks_taken_raises(bid: int, tricks_taken: int) -> None:
    with pytest.raises(ValueError, match="trick"):
        round_score(bid, tricks_taken)
