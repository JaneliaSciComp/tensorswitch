"""
Resource calculation utilities for LSF job submission.

Provides functions to estimate memory, wall time, and cores based on
dataset size and output format.

Default chunk/shard sizes must match the actual writers in tensorstore_utils.py:
  - Zarr3 sharded:     shard=1024, inner chunk=256 (spatial)
  - Zarr3 non-sharded: chunk=64 (spatial)
  - Zarr2:             chunk=64 (spatial, DEFAULT_SPATIAL_CHUNK)
Non-spatial axes (c, t, v, channel) always get size 1.
"""

import math
import os
import numpy as np
from typing import Tuple, List, Optional

from .tensorstore_utils import adaptive_spatial_chunk, build_default_shape

_ZARR3_SHARD_SPATIAL = 1024    # tensorstore_utils.py zarr3_store_spec default

_NATIVE_EXTENSIONS = {'.zarr', '.n5'}


def is_native_source(path: str) -> bool:
    """Check if a path refers to a TensorStore-native format (Zarr, N5, remote).

    Scans all path components for .zarr/.n5 extensions, so sub-paths like
    ``/data/volume.zarr/raw/s0`` are correctly detected as native.
    Remote URLs (containing ``://``) are always native.
    """
    if '://' in path:
        return True
    parts = path.replace('\\', '/').split('/')
    for part in parts:
        ext = os.path.splitext(part)[1].lower()
        if ext in _NATIVE_EXTENSIONS:
            return True
    return False


def file_decoded_memory_gb(dataset_size_gb: float) -> int:
    """Memory a file-decoded source (TIFF stacks) needs, which the shard-buffer formula does not see.

    Measured on LSF (Dec 16 2026, embryo channel stacks of one TIFF per channel): the peak grows with the size
    of the source, 33 GB for 40 to 42 GB of raw data, 36 GB for 53 GB, over 45 GB (killed, TERM_MEMLIMIT) for 56 GB.
    Ask for the dataset size, capped at 480 GB.
    """
    return int(math.ceil(min(dataset_size_gb, 480) / 5) * 5)


def fit_cores_to_memory(memory_gb: int, cores: int) -> int:
    """The cluster gives 15 GB per core: enough cores to hold the memory (the 8 core cap of the sizing does not apply then)."""
    return max(cores, int(math.ceil(memory_gb / 15)))


def calculate_memory(volume_shape, dtype_str, shard_shape, total_shards, use_bioio=False, output_format='zarr3'):
    """Calculate memory in GB for LSF job.

    For Zarr3 (with sharding): based on shard buffer size (few large shards in memory).
    For Zarr2 (no sharding): based on dataset size (source reader overhead dominates).

    Args:
        volume_shape: Shape of the volume (tuple/list of ints)
        dtype_str: Data type string (e.g., 'uint8', 'uint64')
        shard_shape: Shape of each shard/chunk (tuple/list of ints)
        total_shards: Total number of shards/chunks
        use_bioio: If True, applies 3x multiplier for BioIO's higher memory usage
        output_format: 'zarr3' or 'zarr2'

    Returns:
        int: Recommended memory in GB
    """
    dtype_bytes = np.dtype(dtype_str).itemsize
    dataset_size_gb = (np.prod(volume_shape) * dtype_bytes) / (1024 ** 3)

    if output_format == 'zarr2':
        # Zarr2: no sharding, many small chunks. Memory driven by source reader
        # overhead (dask chunk caching) rather than output chunk buffers.
        if dataset_size_gb < 10:
            base_mem = 4
        elif dataset_size_gb < 100:
            base_mem = min(dataset_size_gb * 0.1, 15)
        else:
            base_mem = min(dataset_size_gb * 0.1, 30)

        # Source reader buffer (dask caches source chunks which may be large)
        reader_buffer = 2

        # Task overhead
        task_overhead = 4

        total_mem = base_mem + reader_buffer + task_overhead
        recommended = int(math.ceil(total_mem * 1.5 / 5) * 5)
    else:
        # Zarr3: shard-buffer-based formula
        shard_size_gb = (np.prod(shard_shape) * dtype_bytes) / (1024 ** 3)

        # Base memory for file loading
        if dataset_size_gb < 10:
            base_mem = 2
        elif dataset_size_gb < 100:
            base_mem = min(dataset_size_gb * 0.02, 10)
        else:
            base_mem = min(dataset_size_gb * 0.005, 20)

        # Shard processing buffers (up to 3 concurrent shards, 2x for read+write+compress)
        concurrent_shards = min(total_shards, 3)
        shard_buffer_mem = shard_size_gb * 2.0 * concurrent_shards

        # Task overhead (conversion)
        task_overhead = 4  # GB for Python, TensorStore, etc.

        # Total with 1.5x safety margin, rounded to nearest 5 GB
        total_mem = base_mem + shard_buffer_mem + task_overhead
        recommended = int(math.ceil(total_mem * 1.5 / 5) * 5)

    # BioIO uses ~3x more memory due to Dask caching and intermediate structures
    if use_bioio:
        recommended = int(recommended * 3)

    return max(5, min(recommended, 500))


def calculate_wall_time(volume_shape, dtype_str, shard_shape, total_shards, use_bioio=False,
                        output_format='zarr3', no_sharding=False, cores=1, is_native_source=True):
    """Calculate wall time string (H:MM) for LSF job.

    Three modes:
      - Zarr3 sharded: per-shard time estimate x total shards (few large shards)
      - Zarr2 / Zarr3 non-sharded: max of throughput-based and per-chunk estimates
        (many small chunk files — same model for both since the I/O pattern is identical)
        Wall time scales down with more cores (parallel chunk processing).

    Args:
        volume_shape: Shape of the volume (tuple/list of ints)
        dtype_str: Data type string (e.g., 'uint8', 'uint64')
        shard_shape: Shape of each shard/chunk (tuple/list of ints)
        total_shards: Total number of shards/chunks
        use_bioio: If True, applies 10x multiplier for BioIO's slower processing
        output_format: 'zarr3' or 'zarr2'
        no_sharding: If True, zarr3 uses the per-chunk model instead of per-shard
        cores: Number of cores allocated (used to scale down non-sharded wall time)
        is_native_source: If True, source is TensorStore-native (Zarr, N5, Precomputed, GCS/S3/HTTP).
            If False, source is file-decoded (TIFF, ND2, CZI, IMS, HDF5) with slower I/O.

    Returns:
        str: Wall time string in H:MM format
    """
    dtype_bytes = np.dtype(dtype_str).itemsize
    dataset_size_gb = (np.prod(volume_shape) * dtype_bytes) / (1024 ** 3)

    # Non-sharded formats (Zarr2 or Zarr3 --no_sharding) use per-chunk model
    use_chunk_model = (output_format == 'zarr2') or no_sharding

    if use_chunk_model:
        # Estimate 1: Data throughput (dominates for large custom chunks)
        # Native sources (Zarr, N5, Precomputed): ~50 MB/s via TensorStore
        # File-decoded sources (TIFF, ND2, CZI): ~10 MB/s due to tifffile/dask decode
        throughput_mb_s = 50 if is_native_source else 10
        throughput_minutes = (dataset_size_gb * 1024) / throughput_mb_s / 60

        # Estimate 2: Per-chunk overhead (dominates for many small chunks)
        # Empirical: ~0.7 sec/chunk for 64^3 (512 KB) on network filesystem
        # (9 GB TIFF -> Zarr2: 19,440 chunks in ~216 min = 0.67 sec/chunk)
        chunk_size_gb = (np.prod(shard_shape) * dtype_bytes) / (1024 ** 3)
        if chunk_size_gb < 0.001:       # < 1 MB (e.g., 64^3 uint16 = 512 KB)
            sec_per_chunk = 0.5
        elif chunk_size_gb < 0.01:      # < 10 MB
            sec_per_chunk = 1.0
        else:                           # >= 10 MB
            sec_per_chunk = 2.0
        chunk_minutes = total_shards * sec_per_chunk / 60

        base_minutes = max(throughput_minutes, chunk_minutes)

        # Scale down by cores — parallel chunk processing
        # Use 0.7 efficiency factor (I/O contention on network FS limits perfect scaling).
        # For file-decoded sources (TIFF, IMS, ND2, CZI) the bottleneck is the source
        # decoder (tifffile strips, h5py reads, nd2 frame decompression), which is mostly
        # single-threaded. Cap effective cores at 4 so extra cores don't falsely shrink
        # the wall-time estimate.
        if cores > 1:
            effective_cores = cores if is_native_source else min(cores, 4)
            parallel_factor = effective_cores * 0.7
            base_minutes = base_minutes / parallel_factor

        # Overhead for file loading (ND2/TIFF opening)
        if dataset_size_gb > 1000:
            overhead = 10
        elif dataset_size_gb > 100:
            overhead = 5
        else:
            overhead = 2

        # 2x safety, round to nearest 30 min
        safe_minutes = int(math.ceil((base_minutes + overhead) * 2 / 30) * 30)
    else:
        # Zarr3: per-shard time estimate
        shard_size_gb = (np.prod(shard_shape) * dtype_bytes) / (1024 ** 3)

        # Per-shard time estimate (recalibrated May 2026 from Jiefu zarr2→zarr3 benchmark)
        # Large shards (>= 1 GB) require reading many source chunks per shard on NFS,
        # especially for zarr2→zarr3 where each 1024³ shard reads 64 separate 256³ files.
        if is_native_source:
            # TensorStore-native (Zarr, N5, Precomputed, GCS/S3/HTTP)
            if shard_size_gb < 1.0:
                minutes_per_shard = 0.1      # ~6 sec
            else:
                minutes_per_shard = 0.2      # ~12 sec
        else:
            # File-decoded (TIFF, ND2, CZI, IMS, HDF5): tifffile/dask decode overhead
            if shard_size_gb < 0.5:
                # Measured Dec 16 2026 (TIFF sources, 9 cores): 2 s per shard for a fast Fused TIFF (56 GB in 571 s), 13 to 19 s per shard for compressed or large
                # single-file TIFFs (Ciona 101 GB: 504 shards, over 2 h; the 1 h limit killed it at 193 shards). 0.9 min here is about 19 s once the 2.8 effective cores divide it.
                minutes_per_shard = 0.9
            elif shard_size_gb < 2.0:
                minutes_per_shard = 1.5      # float32 nidogen TIFFs, 0.5 GB shards: 29 s per shard at 9 cores (#625, Dec 16 2026), the old 0.25 gave 1 h for 180 shards
            else:
                minutes_per_shard = 6.0      # the same 3 min per GB for the largest shards

        base_minutes = minutes_per_shard * total_shards

        # Scale down by cores — TensorStore processes shards in parallel
        # Use 0.7 efficiency (same as non-sharded) — NFS contention limits scaling.
        # For file-decoded sources (TIFF, IMS, ND2, CZI) cap effective cores at 4:
        # the source decoder is the bottleneck, not TensorStore shard processing.
        if cores > 1:
            effective_cores = cores if is_native_source else min(cores, 4)
            parallel_factor = effective_cores * 0.7
            base_minutes = base_minutes / parallel_factor

        # Overhead for file loading
        if dataset_size_gb > 1000:
            overhead = 10
        elif dataset_size_gb > 100:
            overhead = 5
        else:
            overhead = 2

        # 2x safety, round to nearest 30 min
        safe_minutes = int(math.ceil((base_minutes + overhead) * 2.0 / 30) * 30)

    # BioIO is ~10-50x slower due to Dask overhead, apply 10x multiplier
    if use_bioio:
        safe_minutes = int(safe_minutes * 10)

    # Cap at 96 hours (4 days)
    max_minutes = 96 * 60
    if safe_minutes > max_minutes:
        print(f"  WARNING: Estimated wall time ({safe_minutes // 60}h {safe_minutes % 60}m) exceeds 96h cap.")
        print(f"  Consider using larger chunks (--chunk_shape 128,128,128 or 256,256,256)")
        print(f"  or Zarr3 with sharding (--output_format zarr3) for faster conversion.")
        safe_minutes = max_minutes
    safe_minutes = max(30, safe_minutes)
    hours = safe_minutes // 60
    minutes = safe_minutes % 60
    return f"{hours}:{minutes:02d}"


def estimate_shard_info(
    volume_shape: Tuple[int, ...],
    dtype_str: str,
    output_format: str = "zarr3",
    chunk_shape: Optional[Tuple[int, ...]] = None,
    shard_shape: Optional[Tuple[int, ...]] = None,
    axes_order: Optional[List[str]] = None,
    no_sharding: bool = False,
) -> Tuple[Tuple[int, ...], int]:
    """Estimate shard/chunk shape and count for resource calculation.

    Uses the same defaults as the actual writers in tensorstore_utils.py:
      - Zarr3 sharded:     shard=1024 spatial
      - Zarr3 non-sharded: chunk=64 spatial
      - Zarr2:             chunk=64 spatial
    Non-spatial axes (c, t, v) always get size 1.

    Args:
        volume_shape: Input volume shape
        dtype_str: Data type string
        output_format: 'zarr3' or 'zarr2'
        chunk_shape: Custom chunk shape or None for default
        shard_shape: Custom shard shape or None for default
        axes_order: Axis names (e.g., ['z','y','x']) or None
        no_sharding: If True, zarr3 uses non-sharded chunk defaults

    Returns:
        (shape, total_count) tuple.
        For Zarr3 sharded: shard shape and total shards.
        For Zarr2 / Zarr3 non-sharded: chunk shape and total chunks.
    """
    use_sharding = output_format == "zarr3" and not no_sharding

    if use_sharding:
        # Zarr3 sharded: resource needs driven by shard size (1024 spatial)
        if shard_shape is not None:
            shape = shard_shape
        else:
            shape = build_default_shape(volume_shape, axes_order, _ZARR3_SHARD_SPATIAL)
    else:
        # Zarr2 or Zarr3 non-sharded: adaptive chunk based on dataset size
        if chunk_shape is not None:
            shape = chunk_shape
        else:
            spatial = adaptive_spatial_chunk(volume_shape, dtype_str)
            shape = build_default_shape(volume_shape, axes_order, spatial)

    # Calculate total shards/chunks. A shard/chunk shape with fewer values than the volume has axes (the preset's 512,512,512 on a c,z,y,x volume) is padded
    # on the left with 1, exactly as the writer does ("Auto-padded shard_shape to match 4D input"), so a leading channel axis counts: 2 channels = twice the shards.
    padded = [1] * max(0, len(volume_shape) - len(shape)) + list(shape)
    total = 1
    for i, dim in enumerate(volume_shape):
        s = padded[i] if i < len(padded) else padded[-1]
        total *= math.ceil(dim / s)

    return shape, total


def calculate_job_resources(
    shape: List[int],
    dtype: str,
    output_format: str = "zarr3",
    chunk_shape_str: Optional[str] = None,
    shard_shape_str: Optional[str] = None,
    axes_order: Optional[List[str]] = None,
    no_sharding: bool = False,
    is_native_source: bool = True,
) -> Tuple[int, str, int]:
    """
    Calculate memory, wall time, and cores based on dataset size.

    Convenience function that combines estimate_shard_info, calculate_memory,
    and calculate_wall_time.

    Args:
        shape: Dataset shape (list of ints, e.g., [7650, 9740, 1590])
        dtype: Data type string (e.g., 'uint8', 'uint64')
        output_format: 'zarr3' or 'zarr2'
        chunk_shape_str: Chunk shape string (e.g., '64,64,64') or None
        shard_shape_str: Shard shape string (e.g., '1024,1024,1024') or None
        axes_order: Axis names (e.g., ['z','y','x']) or None
        no_sharding: If True, zarr3 uses non-sharded defaults
        is_native_source: If True, source is TensorStore-native (Zarr, N5, Precomputed, GCS/S3/HTTP).
            If False, source is file-decoded (TIFF, ND2, CZI, IMS, HDF5).

    Returns:
        tuple: (memory_gb, wall_time_str, cores)
    """
    # Parse chunk shape
    chunk_shape = None
    if chunk_shape_str:
        chunk_shape = tuple(int(x) for x in chunk_shape_str.split(','))

    # Parse shard shape
    shard_shape = None
    if shard_shape_str:
        shard_shape = tuple(int(x) for x in shard_shape_str.split(','))

    # Estimate shard/chunk info
    shard_shape, total_shards = estimate_shard_info(
        volume_shape=tuple(shape),
        dtype_str=dtype,
        output_format=output_format,
        chunk_shape=chunk_shape,
        shard_shape=shard_shape,
        axes_order=axes_order,
        no_sharding=no_sharding,
    )

    dtype_bytes = np.dtype(dtype).itemsize
    dataset_size_gb = (np.prod(shape) * dtype_bytes) / (1024 ** 3)
    use_sharding = output_format == "zarr3" and not no_sharding

    # Single-shard optimization: batch tiles with 1 shard don't benefit from
    # multiple cores. Use simplified resource calculation.
    if total_shards == 1 and use_sharding:
        cores = 1
        shard_size_gb = (np.prod(shard_shape) * dtype_bytes) / (1024 ** 3)
        memory_gb = max(int(math.ceil(shard_size_gb * 3)), 8)
        wall_time = calculate_wall_time(shape, dtype, shard_shape, total_shards,
                                        output_format=output_format, no_sharding=no_sharding,
                                        cores=cores, is_native_source=is_native_source)
        # Apply 10 min floor for single-shard (instead of 30 min general floor)
        hours, mins = (int(x) for x in wall_time.split(':'))
        wt_minutes = hours * 60 + mins
        if wt_minutes < 10:
            wall_time = "0:10"
        # Enforce cluster policy: 15 GB per core minimum
        memory_gb = max(memory_gb, cores * 15)
        # File-decoded sources (TIFF, ND2, CZI, IMS) carry an 8 GB DaskReader frame
        # cache not captured by the shard-buffer formula. Add 10% headroom so the
        # job doesn't hit the limit exactly (observed: 61.5 GB used vs 60 GB limit).
        if not is_native_source:
            memory_gb = int(math.ceil(memory_gb * 1.1 / 5) * 5)
        return memory_gb, wall_time, cores

    # Calculate memory first (needed for Zarr3 sharded core formula)
    memory_gb = calculate_memory(shape, dtype, shard_shape, total_shards, output_format=output_format)
    if not is_native_source:
        memory_gb = max(memory_gb, file_decoded_memory_gb(dataset_size_gb))

    # Cores: capped at 8 (I/O-bound)
    # Non-sharded (Zarr2 / Zarr3 --no_sharding): min 4 cores — many small chunk files
    #   benefit from I/O parallelism + compression threads
    # Zarr3 sharded: based on memory (large shard buffers need more cores)
    if not use_sharding:
        cores = min(8, max(4, int(math.ceil(dataset_size_gb / 25)) * 2))
    else:
        cores = min(8, max(1, int(math.ceil(memory_gb / 15)) * 2))

    # Wall time: pass cores so non-sharded estimates scale with parallelism
    wall_time = calculate_wall_time(shape, dtype, shard_shape, total_shards, output_format=output_format,
                                    no_sharding=no_sharding, cores=cores, is_native_source=is_native_source)

    # Enforce cluster policy: 15 GB per core minimum
    memory_gb = max(memory_gb, cores * 15)
    # File-decoded sources (TIFF, ND2, CZI, IMS) carry an 8 GB DaskReader frame
    # cache not captured by the shard-buffer formula. Add 10% headroom so the
    # job doesn't hit the limit exactly (observed: 61.5 GB used vs 60 GB limit).
    if not is_native_source:
        memory_gb = int(math.ceil(memory_gb * 1.1 / 5) * 5)
        cores = fit_cores_to_memory(memory_gb, cores)

    return memory_gb, wall_time, cores


def calculate_upsample_resources(
    source_shape: List[int],
    dtype: str,
    source_chunks: List[int],
    zoom_factors: List[float],
    output_format: str = "zarr2",
    no_sharding: bool = False,
    shard_shape: Optional[List[int]] = None,
) -> Tuple[int, str, int]:
    """Calculate memory, wall time, and cores for an upsample job.

    Upsampling processes data in XY-column chunks: for each (x, y) chunk,
    reads the full extent of the zoom axis (typically Z), runs scipy.ndimage.zoom,
    and writes the upsampled result via TensorStore.

    Three output format cases:
      - zarr2: sequential chunk writes, 1 core sufficient
      - zarr3 non-sharded: same as zarr2
      - zarr3 sharded: TensorStore buffers full shards in memory before flushing,
        needs shard buffer memory + extra cores for I/O concurrency

    Args:
        source_shape: Source array shape (e.g., [3000, 3000, 1350, 1])
        dtype: Data type string (e.g., 'uint8', 'uint16')
        source_chunks: Source chunk shape (e.g., [256, 256, 256, 1])
        zoom_factors: Per-axis zoom factors (e.g., [1.0, 1.0, 2.222, 1.0])
        output_format: 'zarr2', 'zarr3'
        no_sharding: If True, zarr3 uses non-sharded mode
        shard_shape: Custom shard shape for zarr3 sharded (default: 1024 spatial)

    Returns:
        tuple: (memory_gb, wall_time_str, cores)
    """
    dtype_bytes = np.dtype(dtype).itemsize
    use_sharding = (output_format == "zarr3" and not no_sharding)

    # Identify zoom and non-zoom axes
    non_zoom_axes = [i for i, f in enumerate(zoom_factors) if abs(f - 1.0) < 1e-6]
    zoom_axes = [i for i, f in enumerate(zoom_factors) if abs(f - 1.0) >= 1e-6]

    # Mirror Upsampler.upsample() chunk_axes selection:
    #   Anisotropic: iterate over non-zoom axes, read zoom axes at full extent.
    #   Isotropic (all zoomed): iterate over first two zoom axes, read the rest
    #   at full extent — keeps per-slab memory bounded same as anisotropic case.
    if non_zoom_axes:
        iter_axes = non_zoom_axes
        full_axes = zoom_axes
    else:
        iter_axes = zoom_axes[:2] if len(zoom_axes) >= 2 else zoom_axes
        full_axes = zoom_axes[2:] if len(zoom_axes) > 2 else []

    # Count chunks along iteration axes
    n_xy_chunks = 1
    for ax in iter_axes:
        if ax < len(source_shape) and ax < len(source_chunks):
            n_xy_chunks *= math.ceil(source_shape[ax] / source_chunks[ax])

    # --- Memory ---
    # Per-chunk: read_slab (iter_axes × chunk_size, full_axes × full_shape)
    #            + scipy float64 intermediate + write_slab.
    # Border expansion for order > 0 on zoom iter axes is ≤ 2 source voxels per
    # axis — negligible relative to chunk size, ignored for estimation.
    read_elements = 1
    for ax in iter_axes:
        read_elements *= min(source_chunks[ax], source_shape[ax]) if ax < len(source_chunks) else 1
    for ax in full_axes:
        read_elements *= source_shape[ax]

    max_zoom = max(zoom_factors) if zoom_factors else 1.0
    write_elements = read_elements * max_zoom

    read_gb = (read_elements * dtype_bytes) / (1024 ** 3)
    write_gb = (write_elements * dtype_bytes) / (1024 ** 3)
    scipy_gb = (read_elements * 8) / (1024 ** 3)  # float64 intermediate

    per_chunk_gb = read_gb + write_gb + scipy_gb
    task_overhead = 2  # GB for Python, TensorStore, scipy

    total_mem = per_chunk_gb + task_overhead

    # Zarr3 sharded: TensorStore buffers shard data in memory.
    # Each shard = product(shard_dims) × dtype_bytes. Multiple shards may be
    # in flight if a write straddles shard boundaries.
    shard_buffer_gb = 0.0
    if use_sharding:
        default_shard_spatial = 1024
        if shard_shape:
            shard_elements = 1
            for s in shard_shape:
                shard_elements *= s
        else:
            # Default: 1024 for spatial, 1 for non-spatial
            shard_elements = 1
            for i, s in enumerate(source_shape):
                shard_elements *= min(default_shard_spatial, s)
        # 2 shard buffers (current + neighbor if write straddles boundary)
        shard_buffer_gb = 2 * (shard_elements * dtype_bytes) / (1024 ** 3)
        total_mem += shard_buffer_gb

    recommended_mem = int(math.ceil(total_mem * 1.5 / 5) * 5)

    # --- Cores ---
    # scipy.ndimage.zoom is single-threaded (GIL-bound).
    # zarr2/zarr3 non-sharded: 1 core sufficient
    # zarr3 sharded: TensorStore uses I/O concurrency for shard writes.
    #   2 cores allows overlapping zoom compute + shard I/O flush.
    if use_sharding:
        cores = 2
    else:
        cores = 1

    # Enforce cluster policy: 15 GB per core minimum
    memory_gb = max(recommended_mem, cores * 15)

    # --- Wall time ---
    # Empirical: ~25 sec per XY-column chunk on Janelia NFS for NISB-sized columns
    #   (256×256×1350 uint8 read → scipy zoom → 256×256×3000 write)
    reference_mb = 84.0
    reference_sec = 25.0
    actual_read_mb = (read_elements * dtype_bytes) / (1024 ** 2)

    sec_per_chunk = reference_sec * (actual_read_mb / reference_mb)
    sec_per_chunk = max(2.0, sec_per_chunk)  # 2 sec floor for small datasets

    # Zarr3 sharded writes may be slightly faster due to fewer filesystem ops
    # (one shard file vs many chunk files), but scipy remains the bottleneck.
    # Conservative: no wall time reduction for sharding.
    upsample_minutes = (n_xy_chunks * sec_per_chunk) / 60

    # Pyramid overhead (~50% of upsample time, always budgeted)
    pyramid_overhead_minutes = upsample_minutes * 0.5
    overhead_minutes = 2  # setup

    total_minutes = upsample_minutes + pyramid_overhead_minutes + overhead_minutes

    # 1.5x safety margin, round to nearest 15 min
    safe_minutes = int(math.ceil(total_minutes * 1.5 / 15) * 15)
    safe_minutes = max(15, min(safe_minutes, 12 * 60))  # 15 min floor, 12 hour cap

    hours = safe_minutes // 60
    minutes = safe_minutes % 60
    wall_time = f"{hours}:{minutes:02d}"

    return memory_gb, wall_time, cores
