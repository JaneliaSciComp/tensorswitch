"""A TIFF source (file-decoded) peaks at about the size of its raw data; the sizing used to ask for 35 GB whatever the size (#574, Dec 16 2026: 56 GB raw, 45.2 GB peak, killed at the 45 GB limit)."""
import subprocess
from unittest import mock

from tensorswitch_v2.__main__ import parse_args, submit_job
from tensorswitch_v2.utils.resource_utils import calculate_job_resources, file_decoded_memory_gb, fit_cores_to_memory

AXES = ["c", "z", "y", "x"]


def test_the_memory_follows_the_raw_size_and_the_cores_hold_it():
    assert file_decoded_memory_gb(6.4) == 10 and file_decoded_memory_gb(56.3) == 60 and file_decoded_memory_gb(900) == 480
    assert fit_cores_to_memory(66, 2) == 5 and fit_cores_to_memory(30, 8) == 8


def test_the_embryo_crop_that_was_killed_now_gets_more_than_its_peak():
    mem, wall, cores = calculate_job_resources([2, 1863, 2700, 2800], "uint16", "zarr3", shard_shape_str="512,512,512", axes_order=AXES, is_native_source=False)
    assert mem >= 60 and mem > 45.2 and cores * 15 >= mem                     # its measured peak was at least 45.2 GB
    for shape in ([2, 1520, 2800, 2450], [2, 1650, 3100, 2600]):             # the two that passed keep enough
        assert calculate_job_resources(shape, "uint16", "zarr3", shard_shape_str="512,512,512", axes_order=AXES, is_native_source=False)[0] >= 36


def test_a_small_tiff_and_every_native_source_keep_their_old_sizing():
    mem, _, cores = calculate_job_resources([3, 256, 2048, 2048], "uint16", "zarr3", shard_shape_str="512,512,512", axes_order=AXES, is_native_source=False)
    assert mem == 35 and cores == 3                                         # the memory is unchanged; the 3 cores are the slots LSF gave it anyway (35 GB at 15 GB per core)
    mem, _, cores = calculate_job_resources([2, 1863, 2700, 2800], "uint16", "zarr3", shard_shape_str="512,512,512", axes_order=AXES, is_native_source=True)
    assert mem < 45 and cores <= 8                                              # zarr, N5 and precomputed sources are not mapped files


def test_a_huge_tiff_asks_for_many_cores_not_the_old_cap_of_eight():
    mem, _, cores = calculate_job_resources([1, 4000, 8000, 9000], "uint16", "zarr3", shard_shape_str="512,512,512", axes_order=["c", "z", "y", "x"], is_native_source=False)
    assert mem == 530 and cores == 36                                           # 576 GB raw: the 480 GB cap, 10% headroom


def _submit(args_list, shape, native, capsys):
    args = parse_args(args_list)
    done = subprocess.CompletedProcess([], 0, stdout="Job <7> is submitted.", stderr="")
    with mock.patch("tensorswitch_v2.__main__._get_input_metadata", return_value=(shape, "uint16", AXES)), \
         mock.patch("tensorswitch_v2.__main__._is_native_source", return_value=native), \
         mock.patch("tensorswitch_v2.__main__._require_voxel_metadata_before_submit"), mock.patch("tensorswitch_v2.__main__._warn_inferred_axes_before_submit"), \
         mock.patch("subprocess.run", return_value=done):
        submit_job(args)
    out = capsys.readouterr().out
    return int(out.split("Cores:")[1].split()[0]), int(out.split("Memory:")[1].split()[0])


def test_the_single_job_sizes_a_tiff_by_its_raw_size_and_keeps_explicit_cores(tmp_path, capsys):
    base = ["--input", str(tmp_path / "a.tif"), "--output", str(tmp_path / "o.zarr"), "--shard_shape", "512,512,512", "--submit", "-P", "proj"]
    cores, mem = _submit(base, [2, 1863, 2700, 2800], False, capsys)
    assert mem >= 60 and cores * 15 >= mem
    cores, mem = _submit(base, [2, 1863, 2700, 2800], True, capsys)
    assert mem < 45
    cores, mem = _submit(base + ["--cores", "2"], [2, 1863, 2700, 2800], False, capsys)
    assert cores == 2                                                           # a person's cores are never changed


def test_a_slow_tiff_gets_a_wall_time_that_covers_its_measured_speed():
    """#576, Dec 16 2026: 504 shards of a 101 GB TIFF ran at 19 s per shard; the estimate (1 h) killed the job at 193 shards."""
    mem, wall, cores = calculate_job_resources([1, 2560, 7168, 3584], "uint16", "zarr3", shard_shape_str="512,512,512", axes_order=AXES, is_native_source=False)
    h, m = (int(x) for x in wall.split(":"))
    assert h * 60 + m >= 150                                                    # 504 shards x 19 s = 160 min needs room
    _, wall_native, _ = calculate_job_resources([1, 2560, 7168, 3584], "uint16", "zarr3", shard_shape_str="512,512,512", axes_order=AXES, is_native_source=True)
    assert int(wall_native.split(":")[0]) * 60 + int(wall_native.split(":")[1]) < h * 60 + m       # native sources keep their quicker estimate


def test_a_float32_tiff_gets_a_wall_time_that_covers_its_measured_speed():
    """#625: 180 shards of 0.5 GB (float32) took 29 s each at 9 cores; its estimate was 1 h and it was killed 32 min short."""
    _, wall, _ = calculate_job_resources([1, 1000, 4600, 5100], "float32", "zarr3", shard_shape_str="512,512,512", axes_order=["c", "z", "y", "x"], is_native_source=False)
    h, m = (int(x) for x in wall.split(":"))
    assert h * 60 + m >= 120
