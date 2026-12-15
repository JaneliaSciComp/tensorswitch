"""
Channel stack reader: several single-channel sources of one volume become one array with a leading ``c`` axis.

Each channel is opened by the reader its own path selects (TIFF, Zarr, N5, ...), so the sources can be any format
TensorSwitch reads. The channels are joined with ``ts.stack``: nothing is loaded or copied, every read goes to the
channel's own reader. The channels must agree on shape, dtype, axis labels and voxel size, otherwise the reader
refuses and names the file and the difference (it never pads, crops or guesses).

Example:
    >>> reader = ChannelStackReader(["ch_0.tif", "ch_1.tif"])
    >>> reader.get_tensorstore().domain.labels
    ('c', 'z', 'y', 'x')
"""

import os
from typing import Dict, List, Optional

import tensorstore as ts

from .base import BaseReader, VoxelSizes

VOXEL_TOLERANCE = 0.005  # channels of one acquisition must agree on every voxel size to within 0.5 %


class ChannelStackError(ValueError):
    """The channels cannot be stacked as they are."""


def expand_channel_pattern(pattern: str, look_ahead: int = 10) -> List[str]:
    """Paths for ``Channel_{c}/Acquisition.tif``: ``{c}`` counts 0, 1, 2, ... until a file is missing.

    Stops with an error when channel 0 is missing, fewer than two files are found, or a later index exists after a gap
    (``ch_0`` and ``ch_2`` without ``ch_1``): a channel is never skipped silently.
    """
    if "{c}" not in pattern:
        raise ChannelStackError(f"--channel-pattern needs the placeholder {{c}} (for example Channel_{{c}}/Acquisition.tif): {pattern}")
    found = []
    while os.path.exists(pattern.replace("{c}", str(len(found)))):
        found.append(pattern.replace("{c}", str(len(found))))
    if not found:
        raise ChannelStackError(f"no file for channel 0: {pattern.replace('{c}', '0')} does not exist (use --channel-files for another numbering)")
    for k in range(len(found) + 1, len(found) + 1 + look_ahead):
        later = pattern.replace("{c}", str(k))
        if os.path.exists(later):
            raise ChannelStackError(f"channel {len(found)} is missing ({pattern.replace('{c}', str(len(found)))}) but channel {k} exists ({later}); a channel is never skipped")
    if len(found) < 2:
        raise ChannelStackError(f"only one file matches {pattern}; a channel stack needs at least two")
    return found


class ChannelStackReader(BaseReader):
    """One array ``c, <the channels' own axes>`` from one source per channel, in the order given."""

    def __init__(self, paths: List[str], channel_names: Optional[List[str]] = None, readers: Optional[List[BaseReader]] = None):
        if len(paths) < 2:
            raise ChannelStackError("a channel stack needs at least two sources")
        if channel_names and len(channel_names) != len(paths):
            raise ChannelStackError(f"{len(channel_names)} channel names for {len(paths)} files")
        super().__init__(paths[0])
        self.paths = list(paths)
        self.channel_names = list(channel_names) if channel_names else None
        if readers is None:
            from ..api.readers import Readers
            readers = [Readers.auto_detect(p) for p in self.paths]
        self.readers = readers
        self._store = None
        self._native_chunk_shape = None

    def _check(self, stores):
        first = stores[0]
        labels = tuple(str(x) for x in first.domain.labels)
        if "c" in (x.lower() for x in labels):
            raise ChannelStackError(f"{self.paths[0]} already has a channel axis ({labels}); only single-channel sources are stacked")
        for path, store in zip(self.paths[1:], stores[1:]):
            if tuple(store.shape) != tuple(first.shape):
                raise ChannelStackError(f"shape differs: {self.paths[0]} is {tuple(first.shape)}, {path} is {tuple(store.shape)}")
            if store.dtype != first.dtype:
                raise ChannelStackError(f"dtype differs: {self.paths[0]} is {first.dtype.name}, {path} is {store.dtype.name}")
            if tuple(str(x) for x in store.domain.labels) != labels:
                raise ChannelStackError(f"axes differ: {self.paths[0]} is {labels}, {path} is {tuple(str(x) for x in store.domain.labels)}")
        base = self.readers[0].get_voxel_sizes()
        for path, reader in zip(self.paths[1:], self.readers[1:]):
            other = reader.get_voxel_sizes()
            if base.known != other.known:
                raise ChannelStackError(f"voxel size is stated for different axes: {self.paths[0]} {sorted(base.known)}, {path} {sorted(other.known)}")
            for axis in sorted(base.known):
                a, b = base[axis], other[axis]
                if abs(a - b) > VOXEL_TOLERANCE * max(abs(a), abs(b)):
                    raise ChannelStackError(f"voxel size {axis} differs by more than {VOXEL_TOLERANCE:.1%}: {self.paths[0]} {a:g} nm, {path} {b:g} nm")

    def get_tensorstore(self) -> ts.TensorStore:
        if self._store is None:
            stores = [r.get_tensorstore() for r in self.readers]
            self._check(stores)
            labels = ["c"] + [str(x) for x in stores[0].domain.labels]
            self._store = ts.stack(stores)[ts.d[:].label[tuple(labels)]]
            native = getattr(self.readers[0], "_native_chunk_shape", None)
            self._native_chunk_shape = [1] + list(native) if native is not None else None
        return self._store

    def get_metadata(self) -> Dict:
        meta = dict(self.readers[0].get_metadata() or {})
        meta["channel_files"] = list(self.paths)
        if self.channel_names:
            meta["channel_names"] = list(self.channel_names)
        return meta

    def get_voxel_sizes(self) -> VoxelSizes:
        self.get_tensorstore()
        return self.readers[0].get_voxel_sizes()

    def get_source_info(self) -> Dict:
        info = super().get_source_info()
        info["source_format"] = f"{self.readers[0].__class__.__name__.replace('Reader', '').lower()}_channel_stack"
        info["channel_files"] = list(self.paths)
        return info

    def __repr__(self) -> str:
        return f"ChannelStackReader({len(self.paths)} channels, first={self.paths[0]!r})"


__all__ = ["ChannelStackReader", "ChannelStackError", "expand_channel_pattern", "VOXEL_TOLERANCE"]
