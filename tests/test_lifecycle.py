from fraudops.lifecycle import training_window

R = {"window_days": 7, "valid_last_days": 2}


def test_window_is_the_last_labelled_days():
    assert training_window(21, R) == [15, 16, 17, 18, 19, 20, 21]
    assert training_window(21, R | {"excluded_days": []}) == training_window(21, R)


def test_days_declared_wrong_are_replaced_by_older_ones():
    assert training_window(21, R | {"excluded_days": [18, 19]}) == [13, 14, 15, 16, 17, 20, 21]
