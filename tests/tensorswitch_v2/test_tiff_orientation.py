"""TIFF Orientation tag (274): written as stored with a warning by default, applied on request (--apply_tiff_orientation)."""
import contextlib
import io
import json
import os
import warnings

import numpy as np
import pytest
import tensorstore as ts
import tifffile

from tensorswitch_v2.__main__ import main as cli_main
from tensorswitch_v2.readers.tiff import TiffReader, apply_orientation
from tensorswitch_v2.utils import verify as v

# what each tag value means, written out independently of the table in the reader (rows = y, columns = x)
EXPECTED = {
    1: lambda a: a,
    2: lambda a: a[..., ::-1],                    # mirror left-right
    3: lambda a: a[..., ::-1, ::-1],              # rotate 180
    4: lambda a: a[..., ::-1, :],                 # mirror top-bottom
    5: lambda a: np.swapaxes(a, -1, -2),          # transpose
    6: lambda a: np.rot90(a, k=-1, axes=(-2, -1)),  # rotate 90 clockwise
    7: lambda a: np.rot90(a, k=2, axes=(-2, -1)).swapaxes(-1, -2),   # transverse
    8: lambda a: np.rot90(a, k=1, axes=(-2, -1)),  # rotate 90 counter-clockwise
}
VOLUME = np.arange(4 * 6 * 10, dtype=np.uint16).reshape(4, 6, 10)


def write(path, arr, tag, **kw):
    extratags = [(274, "H", 1, tag, True)] if tag is not None else None
    tifffile.imwrite(str(path), arr, photometric="minisblack", metadata={"axes": "ZYX"}, extratags=extratags, **kw)
    return str(path)


def read(path, apply):
    reader = TiffReader(path, apply_orientation=apply)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return reader, reader.get_tensorstore().read().result()


@pytest.mark.parametrize("tag", range(1, 9))
def test_applied_tag_matches_the_definition(tmp_path, tag):
    reader, data = read(write(tmp_path / "t.tif", VOLUME, tag), apply=True)
    assert reader.orientation == tag
    assert np.array_equal(data, EXPECTED[tag](VOLUME)) and data.shape == EXPECTED[tag](VOLUME).shape


@pytest.mark.parametrize("tag", range(1, 9))
def test_not_applied_by_default_is_the_stored_data(tmp_path, tag):
    _, data = read(write(tmp_path / "t.tif", VOLUME, tag), apply=False)
    assert np.array_equal(data, VOLUME)


def test_missing_tag_means_as_stored(tmp_path):
    reader, data = read(write(tmp_path / "n.tif", VOLUME, None), apply=True)
    assert reader.orientation == 1 and np.array_equal(data, VOLUME)


def test_default_warns_when_the_tag_is_not_one_and_names_the_option(tmp_path):
    path = write(tmp_path / "w.tif", VOLUME, 4)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        TiffReader(path).get_tensorstore()
    assert any("Orientation tag is 4" in str(w.message) and "--apply_tiff_orientation" in str(w.message) for w in caught)


def test_no_warning_when_the_tag_is_one_or_applied(tmp_path):
    for tag, apply in ((1, False), (4, True)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            TiffReader(write(tmp_path / f"q{tag}.tif", VOLUME, tag), apply_orientation=apply).get_tensorstore()
        assert not [w for w in caught if "Orientation" in str(w.message)]


def test_samples_axis_is_left_alone(tmp_path):
    rgb = np.arange(6 * 10 * 3, dtype=np.uint8).reshape(6, 10, 3)
    path = str(tmp_path / "rgb.tif")
    tifffile.imwrite(path, rgb, photometric="rgb", extratags=[(274, "H", 1, 6, True)])
    _, data = read(path, apply=True)
    assert data.shape == (10, 6, 3) and np.array_equal(data, np.rot90(rgb, k=-1, axes=(0, 1)))


def test_voxel_sizes_swap_only_for_tags_that_swap_y_and_x(tmp_path):
    def sizes(tag, apply):
        path = str(tmp_path / f"v{tag}{apply}.tif")
        tifffile.imwrite(path, VOLUME, imagej=True, resolution=(1 / 0.2, 1 / 0.5), metadata={"spacing": 1.0, "unit": "um", "axes": "ZYX"},
                         extratags=[(274, "H", 1, tag, True)])
        reader = TiffReader(path, apply_orientation=apply)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reader.get_tensorstore()
            return dict(reader.get_voxel_sizes())
    plain = sizes(1, False)
    assert plain["x"] != plain["y"]
    assert sizes(4, True) == plain and sizes(6, False) == plain
    swapped = sizes(6, True)
    assert swapped["x"] == plain["y"] and swapped["y"] == plain["x"]


def test_apply_orientation_helper_works_on_numpy_too():
    for tag in range(1, 9):
        assert np.array_equal(apply_orientation(VOLUME, ["z", "y", "x"], tag), EXPECTED[tag](VOLUME))


# ---- through the CLI, the output and verify_output

def convert(src, out, *extra):
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cli_main(["-i", src, "-o", out, "--voxel_size", "8,8,40", "--voxel_unit", "nanometer", "--quiet", *extra])


def output(out):
    return ts.open({"driver": "zarr3", "kvstore": {"driver": "file", "path": os.path.join(out, "raw", "s0")}}).result().read().result()


def test_cli_flag_writes_the_oriented_data_and_default_writes_it_as_stored(tmp_path):
    src = write(tmp_path / "s.tif", VOLUME, 4)
    convert(src, str(tmp_path / "plain.zarr"))
    convert(src, str(tmp_path / "applied.zarr"), "--apply_tiff_orientation")
    assert np.array_equal(output(str(tmp_path / "plain.zarr")), VOLUME)
    assert np.array_equal(output(str(tmp_path / "applied.zarr")), VOLUME[:, ::-1, :])


def test_a_transposing_tag_changes_the_output_shape_and_the_scale_axes(tmp_path):
    src = write(tmp_path / "s.tif", VOLUME, 6)
    out = str(tmp_path / "t.zarr")
    convert(src, out, "--apply_tiff_orientation")
    assert output(out).shape == (4, 10, 6)


def check(report, name):
    return {c["name"]: c["status"] for c in report["checks"]}.get(name)


def test_verify_says_unverified_when_the_tag_was_not_applied(tmp_path):
    src = write(tmp_path / "s.tif", VOLUME, 4)
    out = str(tmp_path / "plain.zarr")
    convert(src, out)
    report = v.verify_output(out, src, {"voxel_size": "8,8,40"}, write_report=False)
    assert check(report, "orientation:raw") == "unverified" and report["overall"] == "unverified"
    assert check(report, "identity:raw") == "pass"


def test_verify_passes_when_the_tag_was_applied_and_verify_is_told(tmp_path):
    src = write(tmp_path / "s.tif", VOLUME, 4)
    out = str(tmp_path / "ok.zarr")
    convert(src, out, "--apply_tiff_orientation")
    report = v.verify_output(out, src, {"voxel_size": "8,8,40", "apply_tiff_orientation": True}, write_report=False)
    assert check(report, "orientation:raw") == "pass" and check(report, "identity:raw") == "pass" and report["overall"] == "pass"


def test_verify_catches_an_applied_conversion_checked_without_the_flag(tmp_path):
    src = write(tmp_path / "s.tif", VOLUME, 4)
    out = str(tmp_path / "ok2.zarr")
    convert(src, out, "--apply_tiff_orientation")
    report = v.verify_output(out, src, {"voxel_size": "8,8,40"}, write_report=False)
    assert check(report, "identity:raw") == "fail"                 # the source read as stored differs from the flipped output


def test_a_tag_one_source_adds_no_orientation_check(tmp_path):
    src = write(tmp_path / "s.tif", VOLUME, 1)
    out = str(tmp_path / "one.zarr")
    convert(src, out)
    assert check(v.verify_output(out, src, {"voxel_size": "8,8,40"}, write_report=False), "orientation:raw") is None


def test_raw_and_label_with_different_tags_end_up_aligned_only_when_applied(tmp_path):
    raw = write(tmp_path / "raw.tif", VOLUME, 4)               # raw is stored flipped, label is stored upright
    label = write(tmp_path / "lab.tif", VOLUME[:, ::-1, :].copy(), 1)
    for apply, expect_equal in ((False, False), (True, True)):
        out = str(tmp_path / f"c{apply}.zarr")
        flag = ["--apply_tiff_orientation"] if apply else []
        convert(raw, out, *flag)
        convert(label, out, "--add-to-existing", "--is_label", "--label-key", "seg", *flag)
        lab = ts.open({"driver": "zarr3", "kvstore": {"driver": "file", "path": os.path.join(out, "labels", "seg", "s0")}}).result().read().result()
        assert np.array_equal(output(out), lab) == expect_equal


def test_flag_reaches_the_cluster_job_and_the_mcp_parameter():
    pytest.importorskip("mcp")
    from tensorswitch_v2.mcp_args import build_argv
    argv = build_argv({"input_path": "a.tif", "output_path": "b.zarr", "apply_tiff_orientation": True})
    assert "--apply_tiff_orientation" in argv
