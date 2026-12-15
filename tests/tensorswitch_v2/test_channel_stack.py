"""
--channel-files / --channel-pattern: one single-channel source per channel of one volume becomes one c,z,y,x array.

The channels may be any format TensorSwitch reads; they must agree on shape, dtype, axes and voxel size (0.5%), otherwise the conversion
stops and names the file. A channel is never skipped, padded or guessed.
"""

import json
import os

import numpy as np
import pytest
import tensorstore as ts

tifffile = pytest.importorskip("tifffile")
from tensorswitch_v2.__main__ import main as cli_main
from tensorswitch_v2.readers.channel_stack import ChannelStackError, ChannelStackReader, expand_channel_pattern

SHAPE = (5, 24, 32)


def write_tif(path, array, xy_um=0.05344, z_um=0.05345):
    tifffile.imwrite(path, array, imagej=True, resolution=(1 / xy_um, 1 / xy_um), metadata={"spacing": z_um, "unit": "um", "axes": "ZYX"})


@pytest.fixture
def channels(tmp_path):
    rng = np.random.default_rng(1)
    arrays = [rng.integers(0, 60000, SHAPE, dtype=np.uint16) for _ in range(3)]
    paths = []
    for i, a in enumerate(arrays):
        d = tmp_path / f"Channel_{i}"
        d.mkdir()
        p = str(d / "Acquisition.tif")
        write_tif(p, a)
        paths.append(p)
    return arrays, paths


def test_the_channels_become_one_array_with_a_leading_c_axis_and_the_same_voxels(channels):
    arrays, paths = channels
    reader = ChannelStackReader(paths)
    store = reader.get_tensorstore()
    assert tuple(store.domain.labels) == ("c", "z", "y", "x") and store.shape == (3, *SHAPE)
    assert np.array_equal(store.read().result(), np.stack(arrays))
    vs = reader.get_voxel_sizes()
    assert vs["x"] == pytest.approx(53.44, rel=1e-3) and vs["z"] == pytest.approx(53.45, rel=1e-3)
    assert reader.get_metadata()["channel_files"] == paths


def test_a_difference_between_channels_stops_the_stack_and_names_the_file(tmp_path, channels):
    arrays, paths = channels
    bad_shape, bad_dtype, bad_voxel = (str(tmp_path / n) for n in ("shape.tif", "dtype.tif", "voxel.tif"))
    write_tif(bad_shape, np.zeros((6, 24, 32), np.uint16))
    write_tif(bad_dtype, arrays[0].astype(np.uint8))
    write_tif(bad_voxel, arrays[0], xy_um=0.0540)                                          # 1.0% off
    for bad, word in ((bad_shape, "shape differs"), (bad_dtype, "dtype differs"), (bad_voxel, "voxel size x differs")):
        with pytest.raises(ChannelStackError) as e:
            ChannelStackReader([paths[0], bad]).get_tensorstore()
        assert word in str(e.value) and bad in str(e.value)


def test_a_voxel_size_within_half_a_percent_is_accepted(tmp_path, channels):
    arrays, paths = channels
    near = str(tmp_path / "near.tif")
    write_tif(near, arrays[0], xy_um=0.05344 * 1.003, z_um=0.05345 * 0.997)
    assert ChannelStackReader([paths[0], near]).get_tensorstore().shape == (2, *SHAPE)


def test_a_source_that_already_has_a_channel_axis_is_refused(tmp_path):
    p = str(tmp_path / "multi.tif")
    tifffile.imwrite(p, np.zeros((5, 2, 8, 8), np.uint16), imagej=True, metadata={"axes": "ZCYX"})
    with pytest.raises(ChannelStackError, match="already has a channel axis"):
        ChannelStackReader([p, p]).get_tensorstore()


def test_one_source_or_wrong_name_count_is_refused(channels):
    _, paths = channels
    with pytest.raises(ChannelStackError, match="at least two"):
        ChannelStackReader(paths[:1])
    with pytest.raises(ChannelStackError, match="channel names"):
        ChannelStackReader(paths, channel_names=["a", "b"])


def test_the_pattern_counts_from_zero_and_never_skips_a_channel(tmp_path, channels):
    _, paths = channels
    pattern = str(tmp_path / "Channel_{c}" / "Acquisition.tif")
    assert expand_channel_pattern(pattern) == paths
    os.rename(paths[1], paths[1] + ".gone")                                                 # channel 1 missing, channel 2 present
    with pytest.raises(ChannelStackError, match="channel 1 is missing"):
        expand_channel_pattern(pattern)
    with pytest.raises(ChannelStackError, match="placeholder"):
        expand_channel_pattern(str(tmp_path / "x.tif"))
    with pytest.raises(ChannelStackError, match="no file for channel 0"):
        expand_channel_pattern(str(tmp_path / "Nope_{c}.tif"))


def test_the_command_line_writes_one_zarr_with_every_channel(tmp_path, channels):
    arrays, paths = channels
    out = str(tmp_path / "out.zarr")
    cli_main(["--channel-files", *paths, "-o", out, "--quiet"])
    meta = json.load(open(os.path.join(out, "raw", "zarr.json")))["attributes"]["ome"]["multiscales"][0]
    assert [a["name"] for a in meta["axes"]] == ["c", "z", "y", "x"]
    store = ts.open({"driver": "zarr3", "kvstore": {"driver": "file", "path": os.path.join(out, "raw", "s0")}}).result()
    assert store.shape == (3, *SHAPE)
    assert np.array_equal(store.read().result(), np.stack(arrays))


def test_the_pattern_works_on_the_command_line_and_input_cannot_be_combined(tmp_path, channels):
    arrays, paths = channels
    out = str(tmp_path / "out2.zarr")
    cli_main(["--channel-pattern", str(tmp_path / "Channel_{c}" / "Acquisition.tif"), "-o", out, "--quiet"])
    assert ts.open({"driver": "zarr3", "kvstore": {"driver": "file", "path": os.path.join(out, "raw", "s0")}}).result().shape == (3, *SHAPE)
    with pytest.raises(ValueError, match="replace -i"):
        cli_main(["--channel-files", *paths, "-i", paths[0], "-o", str(tmp_path / "x.zarr"), "--quiet"])
    with pytest.raises(ValueError, match="at least two"):
        cli_main(["--channel-files", paths[0], "-o", str(tmp_path / "y.zarr"), "--quiet"])
    with pytest.raises(ValueError, match="needs --channel-files"):
        cli_main(["-i", paths[0], "--channel-names", "a", "-o", str(tmp_path / "z.zarr"), "--quiet"])


def test_channels_of_different_formats_stack_and_the_names_reach_the_output(tmp_path, channels):
    arrays, paths = channels
    as_zarr = str(tmp_path / "ch1.zarr")
    cli_main(["-i", paths[1], "-o", as_zarr, "--no-nested-structure", "--quiet"])                    # channel 1 as a zarr array, channel 0 stays a TIFF
    reader = ChannelStackReader([paths[0], os.path.join(as_zarr, "s0")])
    assert np.array_equal(reader.get_tensorstore().read().result(), np.stack(arrays[:2]))
    out = str(tmp_path / "named.zarr")
    cli_main(["--channel-files", *paths, "--channel-names", "red", "green", "blue", "-o", out, "--quiet"])
    omero = json.load(open(os.path.join(out, "raw", "zarr.json")))["attributes"]["ome"]["omero"]
    assert [c["label"] for c in omero["channels"]] == ["red", "green", "blue"]


def test_the_job_a_submit_starts_gets_the_channels_and_never_input_as_well(tmp_path, channels):
    """--submit re-invokes tensorswitch_v2 on the node: the command it builds must itself be valid (the channels, not -i as well)."""
    import shlex
    import subprocess
    from unittest import mock
    from tensorswitch_v2.__main__ import _resolve_channel_args, parse_args
    arrays, paths = channels
    seen = []

    def fake_run(cmd, *a, **k):
        seen.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="Job <4242> is submitted.", stderr="")

    with mock.patch("subprocess.run", side_effect=fake_run):
        cli_main(["--channel-files", *paths, "--channel-names", "a", "b", "c", "-o", str(tmp_path / "s.zarr"), "--submit", "-P", "miaai",
                  "--cores", "2", "--memory", "8", "--wall_time", "1:00", "--quiet"])
    bsub = next(c for c in seen if c and c[0] == "bsub")
    inner = shlex.split(bsub[bsub.index("-c") + 1])
    start = inner.index("tensorswitch_v2") + 1                                                       # after `... python -m tensorswitch_v2`
    assert "--input" not in inner and inner.count("--channel-files") == 1 and "--channel-names" in inner
    args = parse_args(inner[start:])
    _resolve_channel_args(args)                                                                      # the re-invoked command is valid on its own
    assert args.channel_files == paths and args.channel_names == ["a", "b", "c"] and args.input == paths[0]


# ---------------- the MCP tools ----------------
def test_the_mcp_arguments_carry_the_channels_and_split_paths_only_on_semicolons_and_new_lines():
    from tensorswitch_v2.mcp_args import build_argv
    argv = build_argv({"input_path": "", "output_path": "/o.zarr", "channel_files": "/a b/c0,1.tif;/a b/c1.tif\n/a b/c2.tif", "channel_names": "red cells; green"})
    assert argv[argv.index("--channel-files") + 1:argv.index("--channel-files") + 4] == ["/a b/c0,1.tif", "/a b/c1.tif", "/a b/c2.tif"]
    assert argv[argv.index("--channel-names") + 1:argv.index("--channel-names") + 3] == ["red cells", "green"] and "-i" not in argv
    assert "--channel-pattern" in build_argv({"channel_pattern": "/x/Channel_{c}/a.tif"}) and "--channel-files" not in build_argv({"channel_files": ""})


def test_the_mcp_convert_stacks_the_channels_and_refuses_input_path_next_to_them(tmp_path, channels):
    import json as _json
    pytest.importorskip("mcp")
    from tensorswitch_v2 import mcp_server as m
    arrays, paths = channels
    out = str(tmp_path / "mcp_out.zarr")
    done = _json.loads(m.convert(input_path="", output_path=out, channel_files=";".join(paths), channel_names="a;b;c"))
    assert done.get("status") == "success", done
    got = ts.open({"driver": "zarr3", "kvstore": {"driver": "file", "path": os.path.join(out, "raw", "s0")}}).result()
    assert got.shape == (3, *SHAPE) and np.array_equal(got.read().result(), np.stack(arrays))
    both = _json.loads(m.convert(input_path=paths[0], output_path=str(tmp_path / "x.zarr"), channel_files=";".join(paths)))
    assert both["error"] == "validation_error" and "replace each other" in both["message"]
    bad = _json.loads(m.convert(input_path="", output_path=str(tmp_path / "y.zarr"), channel_pattern=str(tmp_path / "Nope_{c}.tif")))
    assert bad["error"] == "validation_error" and "channel 0" in bad["message"]
    names_only = _json.loads(m.convert(input_path=paths[0], output_path=str(tmp_path / "z.zarr"), channel_names="a;b"))
    assert names_only["error"] == "validation_error"


def test_a_form_field_with_the_files_separated_by_semicolons_is_the_list(tmp_path, channels):
    """The Fileglancer app has one text field per option: `a.tif;b.tif` (or one path per line) is the channel list, `x;y;z` the names."""
    arrays, paths = channels
    out = str(tmp_path / "form.zarr")
    cli_main(["--channel-files", ";".join(paths), "--channel-names", "red;green;blue", "-o", out, "--quiet"])
    omero = json.load(open(os.path.join(out, "raw", "zarr.json")))["attributes"]["ome"]["omero"]
    assert [c["label"] for c in omero["channels"]] == ["red", "green", "blue"]
    store = ts.open({"driver": "zarr3", "kvstore": {"driver": "file", "path": os.path.join(out, "raw", "s0")}}).result()
    assert store.shape == (3, *SHAPE)
    out2 = str(tmp_path / "form2.zarr")
    cli_main(["--channel-files", "\n".join(paths), "-o", out2, "--quiet"])                                   # one path per line works too
    assert ts.open({"driver": "zarr3", "kvstore": {"driver": "file", "path": os.path.join(out2, "raw", "s0")}}).result().shape == (3, *SHAPE)
