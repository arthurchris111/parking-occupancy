import numpy as np

from core.gaps import guess_free_spaces


def row(xs, y=100, w=40, h=60):
    """Car boxes in one horizontal row, one per left edge in xs."""
    return np.array([[x, y, x + w, y + h] for x in xs], np.float32)


def test_one_missing_car_gives_one_guess_in_the_hole():
    cars = row([0, 50, 100, 200, 250])          # spacing 50, hole at x=150
    g = guess_free_spaces(cars)
    assert len(g) == 1
    assert np.allclose(g[0], [150, 100, 190, 160])


def test_two_missing_cars_give_two_guesses():
    cars = row([0, 50, 100, 250, 300])          # holes at 150 and 200
    g = guess_free_spaces(cars)
    assert sorted(g[:, 0].round().tolist()) == [150, 200]


def test_full_row_gives_no_guess():
    assert len(guess_free_spaces(row([0, 50, 100, 150, 200]))) == 0


def test_a_hole_wider_than_a_few_spaces_is_not_guessed():
    # 6 spaces missing: more likely a road or a path than free spaces
    assert len(guess_free_spaces(row([0, 50, 100, 450, 500, 550]))) == 0


def test_too_few_cars_to_measure_spacing():
    assert len(guess_free_spaces(row([0, 100]))) == 0


def test_cars_in_two_rows_are_not_linked_across_rows():
    top, bottom = row([0, 50, 100, 150], y=0), row([0, 50, 100, 150], y=200)
    assert len(guess_free_spaces(np.vstack([top, bottom]))) == 0


def test_empty_input():
    assert guess_free_spaces(np.zeros((0, 4))).shape == (0, 4)
