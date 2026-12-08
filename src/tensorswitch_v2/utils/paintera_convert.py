"""Crop one bbox of a label array and convert it to a Paintera N5 with the Java helper `paintera-convert` (hand-off to proofreaders).

The helper has no crop option and reads position from the source array blindly, in X,Y,Z, whatever the array's own axis order is
(mia_annotation#1138: a z,y,x offset swapped Z and X and was invisible on isotropic data). So this module
  1. reads the label array's geometry BY AXIS NAME (the parent group's OME multiscales: names, scale and translation in nm),
  2. writes the bbox as a small standalone zarr3 array whose flat `offset`/`voxel_size` block is X,Y,Z,
  3. runs the helper with `--dataset-resolution` and `--dataset-offset` given explicitly, in X,Y,Z,
  4. checks the finished N5 against an offset computed independently from the geometry (per axis), not against the input.
Nothing here reimplements Paintera's index structures; the helper writes them.
"""
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field

DEFAULT_HELPER = "/groups/scicompsoft/home/chend/tools/paintera-conversion-helper"
MIN_HELPER = (1, 3, 1)                       # --slice-positions and the to-paintera fixes need 1.3.1 or newer
BLOCK = (32, 32, 32)
SCALES = ((2, 2, 2), (2, 2, 2))              # three levels, s0-s2 (the JJ procedure)


class PainteraConvertError(Exception):
    def __init__(self, code, message):
        super().__init__(f"{code}: {message}")
        self.code, self.message = code, message


@dataclass
class Geometry:
    """A label array's place in the world, by axis name (nm)."""
    array_dir: str
    axes: list                                # the SPATIAL axes in storage order, e.g. ['z', 'y', 'x'] or ['x', 'y', 'z']
    shape: list                               # the spatial shape, in `axes` order
    dtype: str
    scale_nm: dict = field(default_factory=dict)
    translation_nm: dict = field(default_factory=dict)
    fixed: dict = field(default_factory=dict)             # a time or channel axis of the stored array and the one index taken from it, e.g. {'t': 40, 'c': 0}
    full_axes: list = field(default_factory=list)         # every stored axis (spatial and t, c) in storage order; empty for a plain 3D array
    driver: str = "zarr3"                                 # the tensorstore driver that opens the array: zarr3 or zarr (zarr 2)


def _read(path):
    with open(path) as f:
        return json.load(f)


def _array_meta(array_dir):
    """(shape, dtype name, driver, group attributes) of a zarr3 or zarr2 array and its parent group."""
    group_dir, name = os.path.split(array_dir)
    zj = os.path.join(array_dir, "zarr.json")
    if os.path.isfile(zj):
        arr = _read(zj)
        if arr.get("node_type") != "array":
            raise PainteraConvertError("source_not_an_array", f"{array_dir} is not a zarr array")
        gj = os.path.join(group_dir, "zarr.json")
        if not os.path.isfile(gj):
            raise PainteraConvertError("geometry_unknown", f"{group_dir} has no zarr.json with OME multiscales")
        return list(arr["shape"]), arr["data_type"], "zarr3", _read(gj).get("attributes", {})
    za = os.path.join(array_dir, ".zarray")
    if os.path.isfile(za):
        arr = _read(za)
        ga = os.path.join(group_dir, ".zattrs")
        if not os.path.isfile(ga):
            raise PainteraConvertError("geometry_unknown", f"{group_dir} has no .zattrs with multiscales")
        import numpy as np
        return list(arr["shape"]), np.dtype(arr["dtype"]).name, "zarr", _read(ga)
    raise PainteraConvertError("source_not_an_array", f"{array_dir} is not a zarr array")


def read_geometry(array_dir, timepoint=None, channel=0, any_time=False):
    """Axes, shape, dtype, scale and translation of `array_dir` (an `s0`-like array, zarr 3 or zarr 2) from its parent group's OME multiscales.
    The array's own flat attributes are never used: in the LSD sources they are raster units.
    The array may carry a time axis `t` and a channel axis `c` besides x, y, z (a time-series crop): one index of each is taken (`timepoint`, `channel`) and
    the geometry is the spatial one, in the array's own axis order. A time axis longer than one needs a timepoint (`timepoint_needed`) unless `any_time`
    (only the place of the image matters, as for a raw image)."""
    array_dir = os.path.abspath(array_dir.rstrip("/"))
    shape, dtype, driver, gattrs = _array_meta(array_dir)
    group_dir, name = os.path.split(array_dir)
    ome = gattrs.get("ome") or {}
    ms = ((ome.get("multiscales") or gattrs.get("multiscales")) or [None])[0]
    if not ms:
        raise PainteraConvertError("geometry_unknown", f"{group_dir} has no OME multiscales")
    full = [a["name"].lower() for a in ms["axes"]]
    spatial = [a for a in full if a in ("x", "y", "z")]
    if sorted(spatial) != ["x", "y", "z"] or len(full) != len(shape) or any(a not in ("x", "y", "z", "t", "c") for a in full) or len(set(full)) != len(full):
        raise PainteraConvertError("geometry_unknown", f"expected a z/y/x array (a time and a channel axis are allowed), got axes {full} and shape {shape}")
    ds = next((d for d in ms["datasets"] if d["path"] == name), None)
    if ds is None:
        raise PainteraConvertError("geometry_unknown", f"dataset {name!r} is not in {group_dir}'s multiscales")
    scale = next((t["scale"] for t in ds["coordinateTransformations"] if t["type"] == "scale"), None)
    trans = next((t["translation"] for t in ds["coordinateTransformations"] if t["type"] == "translation"), [0.0] * len(full))
    if scale is None or len(scale) != len(full) or len(trans) != len(full):
        raise PainteraConvertError("geometry_unknown", f"dataset {name!r} has no scale and translation for each of the axes {full}")
    by_scale, by_trans = dict(zip(full, scale)), dict(zip(full, trans))
    # The group-level (outer) scale applies on top of every dataset's own: expansion-microscopy crops store expanded units and carry
    # 1/expansion_factor there. Paintera works in the physical size (inner x outer), for the scale AND the translation; skipping it
    # made the #31 and #1129 expansions exactly 16x and 32x too coarse (Oct 22, 2026).
    outer = next((t["scale"] for t in (ms.get("coordinateTransformations") or []) if t.get("type") == "scale"), None)
    if outer is None and (gattrs.get("expansion_microscopy") or {}).get("expansion_factor") not in (None, 1, 1.0):
        raise PainteraConvertError("outer_scale_missing", f"{group_dir} is an expansion-microscopy source but its multiscales carry no outer "
                                   "scale (1/expansion_factor), so the physical voxel size is unknown; nothing was converted")
    if outer is not None and len(outer) not in (3, len(full)):
        raise PainteraConvertError("geometry_unknown", f"the outer scale {outer} of {group_dir} is neither 3D nor one value per axis")
    if outer is None:
        by_outer = {a: 1.0 for a in full}
    else:
        by_outer = dict(zip(spatial if len(outer) == 3 else full, outer))
    fixed = {}
    for a, pick, what in (("t", timepoint, "timepoint"), ("c", channel, "channel")):
        if a not in full:
            continue
        n = shape[full.index(a)]
        if a == "t" and pick is None:
            if n > 1 and not any_time:
                raise PainteraConvertError("timepoint_needed", f"{array_dir} has {n} timepoints; say which one to convert")
            pick = 0
        if not 0 <= pick < n:
            raise PainteraConvertError("timepoint_out_of_range" if a == "t" else "channel_out_of_range", f"{what} {pick} is not in 0..{n - 1} of {array_dir}")
        fixed[a] = int(pick)
    sc = {a: float(by_scale[a]) * float(by_outer.get(a, 1.0)) for a in spatial}
    tr = {a: float(by_trans[a]) * float(by_outer.get(a, 1.0)) for a in spatial}
    return Geometry(array_dir, spatial, [shape[full.index(a)] for a in spatial], dtype, sc, tr, fixed, full if fixed or len(full) != 3 else [], driver)


def open_view(geom):
    """The label as a 3D tensorstore array in the spatial storage order of `geom.axes`: a time-series array has its time and channel index taken."""
    import tensorstore as ts
    arr = ts.open({"driver": geom.driver, "kvstore": {"driver": "file", "path": geom.array_dir}}).result()
    if geom.full_axes:
        arr = arr[tuple(geom.fixed[a] if a in geom.fixed else slice(None) for a in geom.full_axes)]
    return arr


def expected_geometry_xyz(geom, start_by_axis):
    """(resolution, offset) of the crop starting at `start_by_axis` {axis: voxel}, both X,Y,Z in nm. Computed only from the
    source's own scale and translation: base translation plus scale times the start index, per axis name."""
    res = [geom.scale_nm[a] for a in "xyz"]
    off = [geom.translation_nm[a] + geom.scale_nm[a] * start_by_axis[a] for a in "xyz"]
    return res, off


def _bbox_by_axis(geom, start_zyx, size_zyx):
    start = dict(zip("zyx", start_zyx))
    size = dict(zip("zyx", size_zyx))
    for a in "zyx":
        i = geom.axes.index(a)
        if start[a] < 0 or size[a] <= 0 or start[a] + size[a] > geom.shape[i]:
            raise PainteraConvertError("bbox_overflow", f"the bbox {a}:{start[a]}-{start[a] + size[a]} does not fit the array (size {geom.shape[i]}); nothing was clipped")
    return start, size


def crop_to_source(geom, start_zyx, size_zyx, out_dir, group=None, chunk=128):
    """Write the bbox (given z,y,x) as a standalone zarr3 array `out_dir/segments/s0`, its flat block X,Y,Z. Returns (max_id, n_nonzero_voxels).
    The staged array is ALWAYS stored z,y,x whatever the source's own axis order: the converter reads the last stored axis as the N5's first dimension (X), so an x,y,z source written
    as it is came out with X and Z swapped (#1411 and #1418, Betzig time series, Dec 8 2026)."""
    import numpy as np
    import tensorstore as ts
    start, size = _bbox_by_axis(geom, start_zyx, size_zyx)
    src = open_view(geom)
    out_axes = ["z", "y", "x"]
    perm = [geom.axes.index(a) for a in out_axes]                                       # source axis order -> z,y,x
    shape = [size[a] for a in out_axes]
    arr_dir = os.path.join(out_dir, "segments", "s0")
    os.makedirs(arr_dir, exist_ok=True)
    dst = ts.open({"driver": "zarr3", "kvstore": {"driver": "file", "path": arr_dir},
                   "metadata": {"shape": shape, "data_type": geom.dtype,
                                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [min(chunk, n) for n in shape]}},
                                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}},
                                           {"name": "zstd", "configuration": {"level": 3}}]},
                   "create": True, "delete_existing": False}).result()
    lead = max(1, (64 * 1024 * 1024) // max(1, int(np.prod(shape[1:])) * 8))          # slabs along z
    max_id, nonzero = 0, 0
    for z0 in range(0, shape[0], lead):
        z1 = min(z0 + lead, shape[0])
        sl = tuple(slice(start[a] + (z0 if a == "z" else 0), start[a] + (z1 if a == "z" else size[a])) for a in geom.axes)
        part = np.transpose(src[sl].read().result(), perm)
        dst[z0:z1].write(part).result()
        max_id = max(max_id, int(part.max()) if part.size else 0)
        nonzero += int(np.count_nonzero(part))
    res, off = expected_geometry_xyz(geom, start)
    attrs = {"axis_names": ["d0", "d1", "d2"], "units": ["", "", ""], "voxel_size": res, "offset": off, "types": ["space", "space", "space"]}
    zj = os.path.join(arr_dir, "zarr.json")
    meta = _read(zj)
    meta["attributes"] = attrs                                    # X,Y,Z, independent of the stored axis order
    with open(zj, "w") as f:
        json.dump(meta, f, indent=2)
    root = {"zarr_format": 3, "node_type": "group", "attributes": {"ome": {"version": "0.5", "multiscales": [{
        "axes": [{"name": a, "type": "space", "unit": "nanometer"} for a in out_axes],
        "datasets": [{"path": "segments", "coordinateTransformations": [
            {"type": "scale", "scale": [geom.scale_nm[a] for a in out_axes]},
            {"type": "translation", "translation": [geom.translation_nm[a] + geom.scale_nm[a] * start[a] for a in out_axes]}]}]}],
        "image-label": {}}}}
    with open(os.path.join(out_dir, "zarr.json"), "w") as f:
        json.dump(root, f, indent=2)
    with open(os.path.join(out_dir, "segments", "zarr.json"), "w") as f:
        json.dump({"zarr_format": 3, "node_type": "group", "attributes": root["attributes"]}, f, indent=2)
    return max_id, nonzero


def verify_crop(geom, start_zyx, size_zyx, source_dir):
    """Compare the staged crop with the array it was cut from, voxel for voxel (read back from disk, in slabs). Returns (n_voxels, n_different).
    A wrong slice, a dropped chunk or an axis reorder in the crop step shows up here even when every piece of metadata agrees."""
    import numpy as np
    import tensorstore as ts
    start, size = _bbox_by_axis(geom, start_zyx, size_zyx)
    src = open_view(geom)
    dst = ts.open({"driver": "zarr3", "kvstore": {"driver": "file", "path": os.path.join(source_dir, "segments", "s0")}}).result()
    if list(dst.shape) != [size[a] for a in "zyx"]:
        return int(np.prod(size_zyx)), int(np.prod(size_zyx))
    perm = [geom.axes.index(a) for a in "zyx"]
    lead = max(1, (64 * 1024 * 1024) // max(1, int(np.prod(dst.shape[1:])) * 8))
    diff = 0
    for z0 in range(0, dst.shape[0], lead):
        z1 = min(z0 + lead, dst.shape[0])
        sl = tuple(slice(start[a] + (z0 if a == "z" else 0), start[a] + (z1 if a == "z" else size[a])) for a in geom.axes)
        a = np.transpose(src[sl].read().result(), perm)
        diff += int(np.count_nonzero(a != dst[z0:z1].read().result()))
    return int(np.prod(dst.shape)), diff


def helper_version(helper_dir):
    """The highest (1, 3, 1)-style version among the helper's jars, or None."""
    lib = os.path.join(helper_dir, "target", "dependency")
    found = []
    for n in os.listdir(lib) if os.path.isdir(lib) else []:
        m = re.match(r"paintera-conversion-helper-(\d+)\.(\d+)\.(\d+)", n)
        if m and not n.endswith(("-sources.jar", "-tests.jar", "-javadoc.jar")):
            found.append(tuple(int(g) for g in m.groups()))
    return max(found) if found else None


def check_helper(helper_dir=DEFAULT_HELPER, script=None):
    """The helper script path; raises when Java or the helper is missing or older than 1.3.1."""
    explicit = script is not None
    script = script or os.path.join(helper_dir, "startup-scripts", "paintera-convert.sh")
    if shutil.which("java") is None and not os.environ.get("JAVA_HOME") and not explicit:
        raise PainteraConvertError("java_missing", "no `java` on PATH and no JAVA_HOME")
    if not os.path.isfile(script):
        raise PainteraConvertError("helper_missing", f"{script} not found")
    ver = MIN_HELPER if explicit else helper_version(helper_dir)         # an explicit script (a test double, a site wrapper) has no version to read
    if ver is None or ver < MIN_HELPER:
        raise PainteraConvertError("helper_too_old", f"paintera-conversion-helper {ver} found, {MIN_HELPER} or newer is needed")
    return script


def build_command(script, source_dir, out_container, resolution_xyz, offset_xyz, block=BLOCK, scales=SCALES, spark_master="local[4]"):
    """`paintera-convert to-paintera` for the cropped source. LabelMultisetType (no winner-takes-all), X,Y,Z resolution and offset given explicitly."""
    fmt = lambda v: ",".join(repr(float(x)) for x in v)         # noqa: E731
    return [script, "to-paintera", f"--container={source_dir}", "-d", "segments/s0", "--type=label",
            f"--output-container={out_container}", "--target-dataset=labels",
            "--scale", *[",".join(str(s) for s in sc) for sc in scales],
            f"--block-size={','.join(str(b) for b in block)}",
            f"--dataset-resolution={fmt(resolution_xyz)}", f"--dataset-offset={fmt(offset_xyz)}",
            f"--spark-master={spark_master}"]


def check_output(out_container, expected_res_xyz, expected_off_xyz, expected_max_id=None, levels=3, tol=1e-6, expected_dims_xyz=None):
    """[{name, status, detail}] for the finished N5. The offset and resolution are compared with values computed from the source's
    geometry per axis (X,Y,Z), so a swapped axis fails even on near-isotropic data."""
    out = []

    def add(name, ok, detail=""):
        out.append({"name": name, "status": "pass" if ok else "fail", "detail": detail})

    lab = os.path.join(out_container, "labels")
    try:
        a = _read(os.path.join(lab, "attributes.json"))
        d = _read(os.path.join(lab, "data", "attributes.json"))
    except (OSError, ValueError) as e:
        add("paintera_metadata", False, f"cannot read labels/attributes.json or labels/data/attributes.json: {e}")
        return out
    add("paintera_metadata", (a.get("painteraData") or {}).get("type") == "label" and "labelBlockLookup" in a,
        f"painteraData {a.get('painteraData')}, labelBlockLookup {'present' if 'labelBlockLookup' in a else 'missing'}")
    missing = [n for n in ("unique-labels", "label-to-block-mapping") if not os.path.isdir(os.path.join(lab, n))]     # fragment-segment-assignment is created by Paintera on first open
    add("paintera_structures", not missing, f"missing {missing}" if missing else "unique-labels and label-to-block-mapping present")
    have = sorted(n for n in os.listdir(os.path.join(lab, "data")) if re.fullmatch(r"s\d+", n))
    add("levels", have == [f"s{i}" for i in range(levels)], f"levels {have}, expected s0-s{levels - 1}")
    off, res = d.get("offset"), d.get("resolution")
    bad = [a_ for a_, got, want in zip("xyz", off or [], expected_off_xyz) if abs(got - want) > tol * max(1.0, abs(want))]
    add("offset_xyz", off is not None and len(off) == 3 and not bad,
        f"N5 offset {off} (X,Y,Z), expected {[round(v, 6) for v in expected_off_xyz]}" + (f"; differs on {bad}" if bad else ""))
    badr = [a_ for a_, got, want in zip("xyz", res or [], expected_res_xyz) if abs(got - want) > tol * max(1.0, abs(want))]
    add("resolution_xyz", res is not None and len(res) == 3 and not badr,
        f"N5 resolution {res} (X,Y,Z), expected {[round(v, 6) for v in expected_res_xyz]}" + (f"; differs on {badr}" if badr else ""))
    if expected_dims_xyz is not None:                                                    # the N5's dimensions are X,Y,Z: a z,y,x array that was not turned shows here (#1411)
        try:
            dims = _read(os.path.join(lab, "data", "s0", "attributes.json")).get("dimensions")
        except (OSError, ValueError):
            dims = None
        add("dimensions_xyz", dims == list(expected_dims_xyz), f"N5 s0 dimensions {dims} (X,Y,Z), expected {list(expected_dims_xyz)}")
    if expected_max_id is not None:
        add("max_id", a.get("maxId") == expected_max_id, f"maxId {a.get('maxId')}, the crop's largest id is {expected_max_id}")
    return out


def set_handoff_permissions(out_container, group="miaai"):
    """Paintera edits the N5 in place, so unlike /data/ it needs group write: folders 2775 (setgid), files 664, group `group`."""
    import grp
    gid = grp.getgrnam(group).gr_gid
    for root, dirs, files in os.walk(out_container):
        for n in dirs:
            p = os.path.join(root, n)
            os.chown(p, -1, gid)
            os.chmod(p, 0o2775)
        for n in files:
            p = os.path.join(root, n)
            os.chown(p, -1, gid)
            os.chmod(p, 0o664)
    os.chown(out_container, -1, gid)
    os.chmod(out_container, 0o2775)


def convert_bbox(array_dir, start_zyx, size_zyx, out_container, workdir, group="miaai", helper_dir=DEFAULT_HELPER, script=None,
                 runner=None, keep_source=False, spark_master="local[4]", timepoint=None, channel=0):
    """Crop the bbox, convert it, check it. Returns {ok, checks, max_id, nonzero_voxels, offset_xyz, resolution_xyz, command, log}.
    Never overwrites: an existing `out_container` is an error. The temporary source is removed unless `keep_source`."""
    script = check_helper(helper_dir, script)
    if os.path.exists(out_container):
        raise PainteraConvertError("output_exists", f"{out_container} already exists; it is never overwritten")
    geom = read_geometry(array_dir, timepoint=timepoint, channel=channel)
    start, _ = _bbox_by_axis(geom, start_zyx, size_zyx)
    res, off = expected_geometry_xyz(geom, start)
    os.makedirs(workdir, exist_ok=True)
    source = os.path.join(workdir, "source.zarr")
    if os.path.exists(source):
        raise PainteraConvertError("workdir_not_clean", f"{source} already exists")
    max_id, nonzero = crop_to_source(geom, start_zyx, size_zyx, source, group)
    os.makedirs(out_container)
    if group:
        shutil.chown(out_container, group=group)
        os.chmod(out_container, 0o2775)                          # pre-created setgid, so the helper's last-written files inherit the group
    n_vox, n_diff = verify_crop(geom, start_zyx, size_zyx, source)          # the crop is what the helper converts: it must equal its source
    if n_diff:
        raise PainteraConvertError("crop_mismatch", f"the staged crop differs from its source in {n_diff:,} of {n_vox:,} voxels; nothing was converted")
    cmd = build_command(script, source, out_container, res, off, spark_master=spark_master)
    log = os.path.join(workdir, "paintera_convert.log")
    runner = runner or _run
    rc = runner(cmd, log)
    if rc != 0:
        raise PainteraConvertError("helper_failed", f"paintera-convert exited with {rc}; see {log}")
    if group:
        set_handoff_permissions(out_container, group)
    checks = [{"name": "crop_identity", "status": "pass", "detail": f"the staged crop equals its source in all {n_vox:,} voxels"}] + check_output(out_container, res, off, max_id, expected_dims_xyz=[size_zyx[2], size_zyx[1], size_zyx[0]])
    if not keep_source:
        shutil.rmtree(source, ignore_errors=True)
    return {"ok": all(c["status"] == "pass" for c in checks), "checks": checks, "max_id": max_id, "nonzero_voxels": nonzero,
            "offset_xyz": off, "resolution_xyz": res, "command": cmd, "log": log}


def _run(cmd, log):
    with open(log, "w") as f:
        return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=False).returncode
