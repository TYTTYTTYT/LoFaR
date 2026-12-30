"""All KV and row buffers of a process come from one block of GPU memory allocated at start.  A session carves views out of it,
so that starting a session costs nothing and a captured graph keeps valid addresses while the carving repeats."""
import math

import torch


class Arena:
    def __init__(self, gb, device="cuda"):
        self.size = int(gb * 2**30) // 2
        self.pool = torch.empty(self.size, dtype=torch.bfloat16, device=device)
        self.top = 0

    def take(self, *shape):
        n = math.prod(shape)
        n = (n + 15) // 16 * 16
        if self.top + n > self.size:
            raise MemoryError(f"arena: {n * 2 / 2**30:.1f} GB more needed, {(self.size - self.top) * 2 / 2**30:.1f} GB free")
        t = self.pool[self.top:self.top + math.prod(shape)].view(*shape)
        self.top += n
        return t

    def mark(self):
        return self.top

    def release(self, mark):
        self.top = mark

    def free_bytes(self):
        return (self.size - self.top) * 2

    def free_rows(self, row_elems):
        return (self.size - self.top) // row_elems
