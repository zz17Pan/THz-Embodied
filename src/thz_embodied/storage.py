"""Blockwise NPY storage and frame access for channel arrays."""
from pathlib import Path
import numpy as np


class ChannelBlocks:
    def __init__(self, root, shape, chunk_frames):
        self.root = Path(root)
        self.shape = tuple(shape)
        self.chunk_frames = chunk_frames
        self.dtype = np.dtype("complex128")
        self.ndim = 4

    @property
    def nbytes(self):
        return int(np.prod(self.shape))*self.dtype.itemsize

    @property
    def size(self):
        return int(np.prod(self.shape))

    def __len__(self):
        return self.shape[0]

    def __array__(self, *args, **kwargs):
        raise ValueError("channel is chunked; select frames or use iter_blocks")

    def paths(self):
        return [self.root / (f"{start:06d}.npy") for start in range(0, len(self), self.chunk_frames)]

    def iter_blocks(self):
        for start, path in zip(range(0, len(self), self.chunk_frames), self.paths()):
            block = np.load(path, allow_pickle=False)
            if block.shape != (min(self.chunk_frames, len(self)-start), *self.shape[1:]) or block.dtype != self.dtype:
                raise ValueError("channel block shape/dtype mismatch")
            yield start, block

    def __getitem__(self, frame):
        if isinstance(frame, slice):
            selected = range(*frame.indices(len(self)))
            if len(selected)*int(np.prod(self.shape[1:]))*16 > 500_000_000:
                raise ValueError("requested channel slice exceeds memory budget; iterate blocks")
            # Preallocate the selection so each storage block can be released after copying its frames.
            result = np.empty((len(selected), *self.shape[1:]), complex)
            for j,i in enumerate(selected):
                result[j] = self[i]
            return result
        if isinstance(frame, (bool, np.bool_)) or not isinstance(frame, (int, np.integer)) or not 0 <= frame < len(self):
            raise IndexError("invalid channel frame")
        start = int(frame)//self.chunk_frames*self.chunk_frames
        block = np.load(self.root/(f"{start:06d}.npy"), allow_pickle=False)
        if block.shape != (min(self.chunk_frames, len(self)-start), *self.shape[1:]) or block.dtype != self.dtype:
            raise ValueError("channel block shape/dtype mismatch")
        return block[int(frame)-start]


class ChannelWriter:
    def __init__(self, root, shape, chunk_frames):
        self.blocks = ChannelBlocks(root, shape, chunk_frames)
        self.blocks.root.mkdir(parents=True, exist_ok=False)
        self.buffer = np.empty((min(chunk_frames, shape[0]), *shape[1:]), complex)
        self.next_frame = 0

    def append(self, h):
        i = self.next_frame
        if i >= len(self.blocks) or h.shape != self.blocks.shape[1:]:
            raise ValueError("channel writer shape/order mismatch")
        offset = i % self.blocks.chunk_frames
        self.buffer[offset] = h
        self.next_frame += 1
        if offset+1 == self.blocks.chunk_frames or self.next_frame == len(self.blocks):
            np.save(self.blocks.root/(f"{i-offset:06d}.npy"), self.buffer[:offset+1], allow_pickle=False)

    def finish(self):
        if self.next_frame != len(self.blocks):
            raise ValueError("incomplete channel stream")
        self.buffer = None
        return self.blocks
