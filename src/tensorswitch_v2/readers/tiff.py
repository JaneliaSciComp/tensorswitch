"""
TIFF reader implementation wrapping existing load_tiff_stack function.

Tier 2 reader - reuses proven production code with minimal overhead.
Auto-detects dimension names from TIFF metadata (axes string).
"""

import warnings
from typing import Dict, List, Optional
import tifffile
# Import utility functions from v2 utils (independent from v1)
from ..utils import load_tiff_stack, extract_tiff_ome_metadata
from .base import DaskReader


# TIFF Orientation tag (274) -> how to turn the stored page into the displayed one:
# (transpose y/x, flip y, flip x), applied in that order. 1 = as stored; 5-8 swap the y and x sizes.
ORIENTATION_OPS = {1: (False, False, False), 2: (False, False, True), 3: (False, True, True),
                   4: (False, True, False), 5: (True, False, False), 6: (True, False, True),
                   7: (True, True, True), 8: (True, True, False)}
ORIENTATION_NAMES = {1: "top-left", 2: "top-right", 3: "bottom-right", 4: "bottom-left",
                     5: "left-top", 6: "right-top", 7: "right-bottom", 8: "left-bottom"}


def apply_orientation(array, axes, orientation):
    """Turn pages as stored into the orientation the TIFF tag says, on the y and x axes named in ``axes``.

    Works on numpy and dask arrays. Returns the array unchanged for orientation 1 or an unknown value.
    """
    import dask.array as da

    transpose, flip_y, flip_x = ORIENTATION_OPS.get(orientation, (False, False, False))
    yi, xi = axes.index("y"), axes.index("x")
    if transpose:
        array = array.swapaxes(yi, xi)
    if flip_y:
        array = da.flip(array, yi) if hasattr(array, "dask") else array[(slice(None),) * yi + (slice(None, None, -1),)]
    if flip_x:
        array = da.flip(array, xi) if hasattr(array, "dask") else array[(slice(None),) * xi + (slice(None, None, -1),)]
    return array


class TiffReader(DaskReader):
    """
    Reader for TIFF format using existing load_tiff_stack function.

    Wraps the proven load_tiff_stack() from tensorswitch/utils.py which
    returns a Dask array. DaskReader base class wraps that via
    ts.virtual_chunked for a uniform TensorStore API.

    Tier: 2 (Custom Optimized - Production Ready)
    - Reuses existing optimized code
    - Supports single files and directories (Z-stack via dask_image.imread)
    - OME-TIFF metadata extraction

    Example:
        >>> from tensorswitch_v2.readers import TiffReader
        >>> reader = TiffReader("/path/to/data.tif")
        >>> store = reader.get_tensorstore()
    """

    def __init__(self, path: str, apply_orientation: bool = False):
        super().__init__(path)
        self._metadata_cache = None
        self._dimension_names: Optional[List[str]] = None
        self._apply_orientation = apply_orientation
        self._orientation: Optional[int] = None

    def _first_file(self) -> Optional[str]:
        import os

        if os.path.isdir(self.path):
            from ..utils.format_loaders import _find_tiff_files
            files = _find_tiff_files(self.path)
            return files[0] if files else None
        return self.path if os.path.isfile(self.path) else None

    @property
    def orientation(self) -> int:
        """The TIFF Orientation tag (274) of the first page; 1 (as stored) when absent or unreadable."""
        if self._orientation is None:
            value = 1
            try:
                first = self._first_file()
                if first:
                    with tifffile.TiffFile(first) as tif:
                        tag = tif.pages[0].tags.get(274)
                        value = int(tag.value) if tag is not None else 1
            except Exception:
                value = 1
            self._orientation = value
        return self._orientation

    def _load(self):
        """Lazy-load the TIFF data and extract dimension names."""
        if self._dask_array is not None:
            return

        import os

        # Load dask array
        self._dask_array = load_tiff_stack(self.path)

        # Extract actual dimension names from TIFF file.
        # tifffile uses 'Q' for unrecognized dimensions; only accept well-defined axes.
        _KNOWN_TIFF_AXES = frozenset('ZYXTCSIzyxtcsi')
        try:
            # For directories, read metadata from the first sorted TIFF file
            metadata_file = self.path
            if os.path.isdir(self.path):
                from ..utils.format_loaders import _find_tiff_files
                metadata_file = _find_tiff_files(self.path)[0]

            if os.path.isfile(metadata_file):
                with tifffile.TiffFile(metadata_file) as tif:
                    if tif.series:
                        axes_str = tif.series[0].axes
                        if all(c in _KNOWN_TIFF_AXES for c in axes_str):
                            dims = [c.lower() for c in axes_str]
                            # For Z-stack directories, prepend 'z' for stacking dimension
                            if os.path.isdir(self.path) and 'z' not in dims:
                                dims = ['z'] + dims
                            self._dimension_names = dims
        except Exception as e:
            print(f"Warning: Could not extract TIFF dimension names: {e}")
            self._dimension_names = None

        self._handle_orientation()

    def _handle_orientation(self):
        """Apply the Orientation tag when asked to; otherwise say that the pixels are written as stored."""
        orientation = self.orientation
        if orientation == 1:
            return
        label = f"{orientation} ({ORIENTATION_NAMES.get(orientation, 'unknown')})"
        if not self._apply_orientation:
            warnings.warn(
                f"The TIFF Orientation tag is {label}, which TensorSwitch does not apply by default: the pixels "
                f"are written as stored. If this file should be shown flipped or transposed (or its labels carry "
                f"a different tag than its raw image), convert with --apply_tiff_orientation.", UserWarning,
                stacklevel=2)
            return
        names = self._get_dimension_names()
        if not names or "y" not in names or "x" not in names:
            warnings.warn(f"The TIFF Orientation tag is {label} but the axes {names} have no y and x, so it "
                          f"was not applied.", UserWarning, stacklevel=2)
            return
        self._dask_array = apply_orientation(self._dask_array, list(names), orientation)

    def get_metadata(self) -> Dict:
        """Return TIFF metadata using existing extract_tiff_ome_metadata function."""
        if self._metadata_cache is None:
            # Ensure dask array is loaded to get shape/dtype
            self._load()

            try:
                ome_xml, voxel_sizes = extract_tiff_ome_metadata(self.path)
                self._metadata_cache = {
                    'shape': tuple(self._dask_array.shape),
                    'dtype': str(self._dask_array.dtype),
                    'ome_xml': ome_xml,
                    'voxel_sizes_stated': dict(voxel_sizes) if voxel_sizes else {},
                }
            except Exception as e:
                print(f"Warning: Failed to extract TIFF metadata: {e}")
                self._metadata_cache = {
                    'shape': tuple(self._dask_array.shape),
                    'dtype': str(self._dask_array.dtype),
                }

        return self._metadata_cache

    def _read_voxel_sizes(self) -> Optional[Dict[str, Optional[float]]]:
        """Voxel sizes stated by the OME-TIFF / ImageJ metadata, in nanometers."""
        sizes = self.get_metadata().get('voxel_sizes_stated') or None
        if sizes and self._apply_orientation and ORIENTATION_OPS.get(self.orientation, (False,))[0]:
            sizes = dict(sizes)                       # y and x swapped, so their sizes swap too
            sizes['x'], sizes['y'] = sizes.get('y'), sizes.get('x')
        return sizes

    def __repr__(self) -> str:
        return f"TiffReader(path='{self.path}')"
