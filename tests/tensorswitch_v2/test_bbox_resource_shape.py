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


def _bdv(root, channels):
    """A BigStitcher-style 5D t, c, z, y, x zarr3 source: the arrays are named dim_4..dim_0 (generic), only the parent group names the axes."""
    import json
    import os

    import numpy as np
    import tensorstore as ts
    group = os.path.join(root, "fused.ome.zarr")
    os.makedirs(group, exist_ok=True)
    axes = [{"name": "t", "type": "time"}, {"name": "c", "type": "channel"}] + [{"name": n, "type": "space", "unit": "micrometer"} for n in "zyx"]
    json.dump({"zarr_format": 3, "node_type": "group", "attributes": {"ome": {"version": "0.5", "multiscales": [{"axes": axes, "datasets": [
        {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 0.05, 0.05, 0.05]}]}]}]}}}, open(os.path.join(group, "zarr.json"), "w"))
    a = ts.open({"driver": "zarr3", "kvstore": {"driver": "file", "path": os.path.join(group, "0")}, "create": True, "delete_existing": True,
                 "metadata": {"shape": [1, channels, 16, 24, 32], "data_type": "uint16", "dimension_names": ["dim_4", "dim_3", "dim_2", "dim_1", "dim_0"], "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 1, 8, 8, 8]}},
                              "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}, {"name": "zstd", "configuration": {"level": 1}}]}}).result()
    a.write(np.ones((1, channels, 16, 24, 32), np.uint16)).result()
    return os.path.join(group, "0")


def test_a_source_with_synthetic_labels_gets_its_channels_counted_as_channels(tmp_path, capsys):
    """#565: TensorStore labels a BigStitcher fusion dim_0..dim_4, so the estimate counted the 2 channels as space and sized the job at half."""
    import subprocess
    from unittest import mock

    from tensorswitch_v2.__main__ import _get_input_metadata, parse_args, submit_job
    shards = {}
    for ch in (1, 2):
        src = _bdv(str(tmp_path / f"c{ch}"), ch)
        args = parse_args(["--input", src, "--output", str(tmp_path / f"o{ch}.zarr"), "--bbox", "0,0,0,16,24,32", "--bbox_axes", "2,3,4", "--squeeze_singleton_axes",
                           "--shard_shape", "8,8,8", "--chunk_shape", "4,4,4", "--submit", "-P", "proj"])
        assert _get_input_metadata(args)[2] == ["t", "c", "z", "y", "x"]                                   # the real names, not dim_0..dim_4
        done = subprocess.CompletedProcess([], 0, stdout="Job <7> is submitted.", stderr="")
        with mock.patch("subprocess.run", return_value=done):
            submit_job(args)
        out = capsys.readouterr().out
        shards[ch] = int(out.split("total shards:")[1].split()[0])
    assert shards[1] == 2 * 3 * 4 and shards[2] == 2 * shards[1]                                         # two channels = twice the shards
