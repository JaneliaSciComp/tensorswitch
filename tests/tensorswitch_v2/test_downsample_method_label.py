"""`--downsample_method auto` is `mode` for data declared a label, whatever the path says (Dec 14 2026: `male_cns.zarr` has no label word and got `mean`, which blends ids)."""
from tensorswitch_v2.utils.pyramid_utils import resolve_downsample_method as resolve


def test_auto_is_mode_when_the_data_is_declared_a_label_whatever_the_path_says():
    assert resolve("auto", "/groups/lab/predictions/male_cns.zarr", True) == "mode"
    assert resolve("auto", "/groups/lab/predictions/male_cns.zarr/s0", True) == "mode"


def test_auto_still_reads_the_path_when_nothing_is_declared():
    assert resolve("auto", "/groups/lab/predictions/male_cns.zarr") == "mean"
    assert resolve("auto", "/groups/lab/crop.zarr/labels/lab1") == "mode"
    assert resolve("auto", "/x/seg/volume.zarr", False) == "mode"


def test_an_explicit_method_is_never_overridden_by_the_label_flag():
    assert resolve("mean", "/x/male_cns.zarr", True) == "mean"
    assert resolve("mode", "/x/male_cns.zarr", False) == "mode"
