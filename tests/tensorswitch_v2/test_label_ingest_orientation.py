"""
--output-offset (sparse label ingest) must honor --axes_order / --input_axes, and must refuse
source-side flags it cannot apply instead of silently ignoring them.

The branch writes the whole source at the offset and bypasses the standard converter, so these
flags used to be dropped silently: a Paintera N5 export stored x,y,z was written untransposed
into a z,y,x container, with the right ids but the wrong layout.
"""

import os
from types import SimpleNamespace

import numpy as np
import pytest
import tensorstore as ts

from tensorswitch_v2.api import Readers
from tensorswitch_v2.utils.label_ingest import check_offset_flags_supported, crop_label_source, orient_label_source

tifffile = pytest.importorskip("tifffile")
from tensorswitch_v2.__main__ import main as cli_main


def _labeled(arr, names):
    t = ts.array(arr)
    return t[ts.d[:].label[tuple(names)]]


class TestOrientLabelSource:
    def test_transposes_xyz_to_zyx(self):
        a = np.arange(24, dtype=np.uint32).reshape(2, 3, 4)  # x=2, y=3, z=4
        out = orient_label_source(_labeled(a, "xyz"), axes_order=["z", "y", "x"])
        assert out.shape == (4, 3, 2)
        assert np.array_equal(out.read().result(), a.transpose(2, 1, 0))

    def test_already_in_order_is_unchanged(self):
        a = np.zeros((4, 3, 2), np.uint8)
        src = _labeled(a, "zyx")
        assert orient_label_source(src, axes_order=["z", "y", "x"]).shape == (4, 3, 2)

    def test_no_axes_order_is_a_no_op(self):
        src = _labeled(np.zeros((2, 3, 4), np.uint8), "xyz")
        assert orient_label_source(src).shape == (2, 3, 4)

    def test_non_spatial_axis_stays_in_place(self):
        a = np.arange(48, dtype=np.uint8).reshape(2, 2, 3, 4)  # c, x, y, z
        out = orient_label_source(_labeled(a, "cxyz"), axes_order=["z", "y", "x"])
        assert out.shape == (2, 4, 3, 2)
        assert np.array_equal(out.read().result(), a.transpose(0, 3, 2, 1))

    def test_input_axes_names_an_unlabeled_source(self):
        a = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)
        out = orient_label_source(ts.array(a), axes_order=["z", "y", "x"], input_axes="xyz")
        assert np.array_equal(out.read().result(), a.transpose(2, 1, 0))

    def test_input_axes_renames_labeled_axes(self):
        a = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)
        out = orient_label_source(_labeled(a, "zyx"), axes_order=["z", "y", "x"], input_axes="xyz")
        assert np.array_equal(out.read().result(), a.transpose(2, 1, 0))

    def test_unlabeled_source_without_input_axes_is_an_error(self):
        with pytest.raises(ValueError, match="named source axes"):
            orient_label_source(ts.array(np.zeros((2, 3, 4), np.uint8)), axes_order=["z", "y", "x"])

    def test_axes_order_that_does_not_match_is_an_error(self):
        with pytest.raises(ValueError, match="does not match"):
            orient_label_source(_labeled(np.zeros((2, 3), np.uint8), "xy"), axes_order=["z", "y", "x"])


class TestUnsupportedFlags:
    def test_refused(self):
        with pytest.raises(ValueError, match="--squeeze_singleton_axes"):
            check_offset_flags_supported(SimpleNamespace(squeeze_singleton_axes=True))

    def test_bbox_is_applied_not_refused(self):
        check_offset_flags_supported(SimpleNamespace(bbox="0,0,0,2,2,2", bbox_axes="0,1,2", squeeze_singleton_axes=False))

    def test_none_given_is_fine(self):
        check_offset_flags_supported(SimpleNamespace(bbox=None, bbox_axes=None, squeeze_singleton_axes=False))


def _n5_export(path, arr_xyz):
    """An N5 array stored x,y,z the way a Paintera export is (dimensions in x,y,z order)."""
    s = ts.open({"driver": "n5", "kvstore": {"driver": "file", "path": path},
                 "metadata": {"dimensions": list(arr_xyz.shape), "blockSize": list(arr_xyz.shape),
                              "dataType": "uint8", "compression": {"type": "raw"}}},
                create=True).result()
    s.write(arr_xyz).result()


class TestEndToEnd:
    def _container(self, temp_dir, zyx_shape):
        raw = os.path.join(temp_dir, "raw.tif")
        tifffile.imwrite(raw, np.full(zyx_shape, 5, np.uint8), metadata={"axes": "ZYX"})
        out = os.path.join(temp_dir, "c.zarr")
        cli_main(["-i", raw, "-o", out, "--output_format", "zarr3", "--voxel_size", "1,2,3"])
        return out

    def test_n5_export_is_written_z_y_x(self, temp_dir):
        x, y, z = 6, 5, 4
        src = np.zeros((x, y, z), np.uint8)
        src[1, 2, 3] = 7
        src[5, 0, 0] = 9
        export = os.path.join(temp_dir, "export.n5")
        _n5_export(export, src)
        out = self._container(temp_dir, (z, y, x))
        cli_main(["-i", export, "-o", out, "--output_format", "zarr3", "--add-to-existing", "--is_label",
                  "--label-key", "seg", "--input_axes", "xyz", "--axes_order", "zyx",
                  "--output-offset", "0", "0", "0", "--target-shape", str(z), str(y), str(x),
                  "--voxel_size", "1,2,3"])
        got = np.asarray(Readers.auto_detect(os.path.join(out, "labels", "seg", "s0")).get_tensorstore().read().result())
        assert got.shape == (z, y, x)
        assert got[3, 2, 1] == 7 and got[0, 0, 5] == 9
        assert np.array_equal(got, src.transpose(2, 1, 0))

    def test_offset_places_the_oriented_block(self, temp_dir):
        x, y, z = 3, 2, 2
        src = np.ones((x, y, z), np.uint8)
        export = os.path.join(temp_dir, "export.n5")
        _n5_export(export, src)
        out = self._container(temp_dir, (6, 5, 7))
        cli_main(["-i", export, "-o", out, "--output_format", "zarr3", "--add-to-existing", "--is_label",
                  "--label-key", "seg", "--input_axes", "xyz", "--axes_order", "zyx",
                  "--output-offset", "1", "2", "3", "--target-shape", "6", "5", "7", "--voxel_size", "1,2,3"])
        got = np.asarray(Readers.auto_detect(os.path.join(out, "labels", "seg", "s0")).get_tensorstore().read().result())
        assert got.shape == (6, 5, 7)
        assert got[1:3, 2:4, 3:6].all() and got.sum() == src.size  # z 2, y 2, x 3 block, nothing else

    def test_a_bbox_that_leaves_the_source_is_an_error_not_clipped(self, temp_dir):
        src = np.ones((3, 2, 2), np.uint8)
        export = os.path.join(temp_dir, "export.n5")
        _n5_export(export, src)
        out = self._container(temp_dir, (6, 5, 7))
        with pytest.raises(ValueError, match="leaves the source"):
            cli_main(["-i", export, "-o", out, "--output_format", "zarr3", "--add-to-existing", "--is_label",
                      "--label-key", "seg", "--bbox", "0,0,0,9,2,2", "--output-offset", "0", "0", "0",
                      "--target-shape", "6", "5", "7", "--voxel_size", "1,2,3"])


class TestThroughMcp:
    """MCP convert runs the same code, so it gets the same orientation and the same refusal."""

    def test_convert_orients_an_n5_export(self, temp_dir):
        import json
        pytest.importorskip("mcp")
        from tensorswitch_v2 import mcp_server as m

        x, y, z = 6, 5, 4
        src = np.zeros((x, y, z), np.uint8)
        src[1, 2, 3] = 7
        export = os.path.join(temp_dir, "export.n5")
        _n5_export(export, src)
        raw = os.path.join(temp_dir, "raw.tif")
        tifffile.imwrite(raw, np.full((z, y, x), 5, np.uint8), metadata={"axes": "ZYX"})
        out = os.path.join(temp_dir, "c.zarr")
        assert json.loads(m.convert(raw, out, voxel_size="1,2,3")).get("status") == "success"
        res = json.loads(m.convert(export, out, voxel_size="1,2,3", is_label=True, data_type="labels",
                                   label_key="seg", add_to_existing=True, input_axes="xyz", axes_order="zyx",
                                   output_offset="0,0,0", target_shape=f"{z},{y},{x}"))
        assert res.get("status") == "success", res
        got = np.asarray(Readers.auto_detect(os.path.join(out, "labels", "seg", "s0")).get_tensorstore().read().result())
        assert np.array_equal(got, src.transpose(2, 1, 0))


class TestLabelArrayAxisNames:
    """The label's s0 array carries the container's axis names, so a container stored x,y,z is not mistaken for z,y,x."""

    def _container(self, tmp_path, names):
        import json
        root = tmp_path / "crop.zarr"
        (root / "labels").mkdir(parents=True)
        ms = {"axes": [{"name": n, "type": "space", "unit": "nanometer"} for n in names],
              "datasets": [{"path": "s0", "coordinateTransformations": [{"type": "scale", "scale": [8.0, 8.0, 40.0]}]}]}
        (root / "zarr.json").write_text(json.dumps({"zarr_format": 3, "node_type": "group",
                                                   "attributes": {"ome": {"version": "0.5", "multiscales": [ms]}}}))
        return str(root)

    def _ingest(self, container, shape):
        from tensorswitch_v2.utils.label_ingest import ingest_label_at_offset
        ingest_label_at_offset(source_ts=ts.array(np.ones((2, 3, 4), np.uint64)), target_container=container, label_tmp_key="l.tmp",
                               offset=[1, 1, 1], target_shape=list(shape), chunk_shape=(4, 4, 4), dtype="uint64", compression="zstd")
        import json
        return json.load(open(os.path.join(container, "labels", "l.tmp", "s0", "zarr.json")))

    def test_an_xyz_container_gives_xyz_names(self, tmp_path):
        meta = self._ingest(self._container(tmp_path, "xyz"), (8, 6, 5))
        assert meta["dimension_names"] == ["x", "y", "z"] and meta["shape"] == [8, 6, 5]

    def test_a_zyx_container_gives_zyx_names(self, tmp_path):
        meta = self._ingest(self._container(tmp_path, "zyx"), (5, 6, 8))
        assert meta["dimension_names"] == ["z", "y", "x"]


class TestCropLabelSource:
    """`--bbox` with `--output-offset`: one timepoint of a (t, c, x, y, z) source goes to its place in a time-series label."""

    def test_crop_keeps_the_rank_and_takes_the_named_block(self):
        a = np.arange(5 * 1 * 4 * 3 * 2, dtype=np.uint32).reshape(5, 1, 4, 3, 2)
        out = crop_label_source(ts.array(a), (3, 0, 0, 0, 0), (1, 1, 4, 3, 2))
        assert out.shape == (1, 1, 4, 3, 2) and np.array_equal(out.read().result(), a[3:4])

    def test_bbox_axes_leave_the_other_axes_whole(self):
        a = np.arange(5 * 1 * 4 * 3 * 2, dtype=np.uint32).reshape(5, 1, 4, 3, 2)
        out = crop_label_source(ts.array(a), (1, 1), (2, 2), bbox_axes=(2, 3))
        assert out.shape == (5, 1, 2, 2, 2) and np.array_equal(out.read().result(), a[:, :, 1:3, 1:3, :])

    def test_a_bbox_with_the_wrong_number_of_values_or_outside_the_source_is_refused(self):
        a = ts.array(np.zeros((5, 1, 4, 3, 2), np.uint8))
        with pytest.raises(ValueError, match="one per axis"):
            crop_label_source(a, (0, 0, 0), (1, 1, 1))
        with pytest.raises(ValueError, match="leaves the source"):
            crop_label_source(a, (4, 0, 0, 0, 0), (2, 1, 4, 3, 2))
        with pytest.raises(ValueError, match="does not fit"):
            crop_label_source(a, (0, 0), (1, 1), bbox_axes=(2, 9))


class TestTimepointOfAFiveDimensionalPrediction:
    def _setup(self, temp_dir, fmt):
        import json
        shape = (6, 1, 10, 8, 4)                                      # t, c, x, y, z
        rng = np.random.default_rng(3)
        data = (rng.integers(1, 9, size=shape) + 100 * np.arange(6).reshape(-1, 1, 1, 1, 1)).astype(np.uint32)
        pred = os.path.join(temp_dir, "pred.zarr", "labels", "p")
        os.makedirs(os.path.join(pred, "s0"))
        names = ["t", "c", "x", "y", "z"]
        ts.open({"driver": "zarr3", "kvstore": {"driver": "file", "path": os.path.join(pred, "s0")},
                 "metadata": {"shape": list(shape), "data_type": "uint32", "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 1, 8, 8, 4]}},
                              "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}, {"name": "zstd", "configuration": {"level": 3}}],
                              "dimension_names": names}, "create": True}).result()[...].write(data).result()
        ms = {"axes": [{"name": n, "type": "time" if n == "t" else "channel" if n == "c" else "space"} for n in names],
              "datasets": [{"path": "s0", "coordinateTransformations": [{"type": "scale", "scale": [1.0, 1.0, 108.0, 108.0, 200.0]}]}]}
        json.dump({"zarr_format": 3, "node_type": "group", "attributes": {"ome": {"version": "0.5", "multiscales": [ms]}}}, open(os.path.join(pred, "zarr.json"), "w"))
        crop = os.path.join(temp_dir, "crop.zarr")
        os.makedirs(os.path.join(crop, "raw", "s0"))
        os.makedirs(os.path.join(crop, "labels"))
        for g in ("", "raw", "labels"):
            json.dump({"zarr_format": 2}, open(os.path.join(crop, g, ".zgroup"), "w"))
        json.dump({"multiscales": [dict(ms, version="0.4")]}, open(os.path.join(crop, "raw", ".zattrs"), "w"))
        json.dump({"multiscales": [dict(ms, version="0.4")]}, open(os.path.join(crop, ".zattrs"), "w"))
        ts.open({"driver": "zarr", "kvstore": {"driver": "file", "path": os.path.join(crop, "raw", "s0")},
                 "metadata": {"shape": list(shape[:1]) + [2] + list(shape[2:]), "dtype": "<u2", "chunks": [1, 1, 8, 8, 4], "compressor": {"id": "zstd", "level": 3}}, "create": True}).result()
        return pred, crop, data

    def test_one_timepoint_lands_at_its_place_in_a_zarr2_time_series_label_and_the_rest_stays_empty(self, temp_dir):
        pred, crop, data = self._setup(temp_dir, 2)
        cli_main(["-i", os.path.join(pred, "s0"), "-o", crop, "--add-to-existing", "--is_label", "--label-key", "p_t3", "--dtype", "uint32",
                  "--bbox", "3,0,0,0,0,1,1,10,8,4", "--output-offset", "3", "0", "0", "0", "0", "--target-shape", "6", "1", "10", "8", "4",
                  "--voxel_size", "108,108,200", "--voxel_unit", "nanometer"])
        lab = ts.open({"driver": "zarr", "kvstore": {"driver": "file", "path": os.path.join(crop, "labels", "p_t3", "s0")}}).result()
        got = lab.read().result()
        assert list(got.shape) == [6, 1, 10, 8, 4] and np.array_equal(got[3], data[3])
        assert all(not got[t].any() for t in range(6) if t != 3)
