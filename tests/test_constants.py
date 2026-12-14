from mtfsolarnet import constants


def test_thresholds_are_the_four_spec_values():
    assert constants.THRESHOLDS_G == (50, 100, 250, 500)


def test_split_years_do_not_overlap():
    spans = sorted(constants.SPLIT_YEARS.values())
    for (_, end_a), (start_b, _) in zip(spans, spans[1:]):
        assert end_a < start_b
