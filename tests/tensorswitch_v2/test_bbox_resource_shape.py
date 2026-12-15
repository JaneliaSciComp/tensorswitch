"""--submit sizes its job from the subvolume a --bbox cuts: channels the box does not cut are written too, so a 2-channel volume is twice the work of its box."""
from tensorswitch_v2.__main__ import _shape_after_bbox


def test_a_box_over_a_3d_volume_is_the_box():
    assert _shape_after_bbox((100, 200, 300), ["z", "y", "x"], (10, 20, 30)) == ((10, 20, 30), ["z", "y", "x"])


def test_a_singleton_channel_or_time_point_is_squeezed_as_before():
    assert _shape_after_bbox((1, 100, 200, 300), ["c", "z", "y", "x"], (10, 20, 30)) == ((10, 20, 30), ["z", "y", "x"])
    assert _shape_after_bbox((1, 1, 100, 200, 300), ["t", "c", "z", "y", "x"], (10, 20, 30)) == ((10, 20, 30), ["z", "y", "x"])


def test_channels_above_one_stay_in_the_estimate():
    assert _shape_after_bbox((1, 2, 4182, 5823, 30168), ["t", "c", "z", "y", "x"], (4182, 5823, 30168)) == ((2, 4182, 5823, 30168), ["c", "z", "y", "x"])
    assert _shape_after_bbox((3, 2, 100, 200, 300), ["t", "c", "z", "y", "x"], (10, 20, 30)) == ((3, 2, 10, 20, 30), ["t", "c", "z", "y", "x"])


def test_a_box_that_names_every_axis_or_an_unlabelled_source_is_handled():
    assert _shape_after_bbox((2, 100, 200, 300), None, (2, 10, 20, 30)) == ((2, 10, 20, 30), None)
    assert _shape_after_bbox((1, 2, 100, 200, 300), None, (10, 20, 30)) == ((2, 10, 20, 30), None)


def test_a_4d_volume_with_two_channels_keeps_both():
    assert _shape_after_bbox((2, 100, 200, 300), ["c", "z", "y", "x"], (10, 20, 30)) == ((2, 10, 20, 30), ["c", "z", "y", "x"])
