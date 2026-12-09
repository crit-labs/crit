"""A lookup table in memory in the embeddings slot: rows of numbers (host form), or tables whose rows are indexed
(device form): store(rows) returns a table handle (lookup-table-rows' Table: lookup(ids), close()), on the device, or
with the `host` option in registered host memory read over the link (lookup-table-rows' HostRows), which frees the
table's device memory; open() (embeddings:host) reads a table the plan put off the device, from a checkpoint's files,
into registered host memory. A plugin holds any number of tables; its own lookup(ids) reads the last one stored. Either
lookup captures in a CUDA graph. How every table is held is the `rows` option (lookup-table-rows' table_encoding: BF16
by default), where it lives the `place` option (a model plugin reads it: auto, its placement plugin's plan; device or
host for every table)."""
from .memory import host_memory
from .rows import device_rows, table_encoding


class MemoryTableRows:
    def __init__(self, host=False, rows="bf16", place="auto"):
        self.table, self.host = [], host
        self.encoding, self.place = rows, place
        self.device_rows = device_rows.HostRows(memory=host_memory, rows=rows)

    def held_bytes(self, stored, rows, width, nbytes):
        """The bytes a table of `rows` rows of `width` values stored as `stored` (BF16, F16, F32, or another name for
        a table stored quantized) in `nbytes` is held in under the `rows` option: what a model's plan prices it at."""
        return table_encoding.held_bytes(self.encoding, stored, rows, width, nbytes)

    def load(self, table):
        if not table or any(len(row) != len(table[0]) for row in table):
            raise ValueError("a table of rows of one width")
        self.table = [[float(v) for v in row] for row in table]

    def rows(self, ids):
        out = []
        for i in ids:
            if not 0 <= i < len(self.table):
                raise IndexError(f"row {i} outside the table")
            out.append(list(self.table[i]))
        return out

    def store(self, rows, format=None, scales=None, scale=1.0, dtype=None, device=None):
        """A table for lookup, returned as its handle (lookup(ids), close()): rows [ids][width] of their dtype, or format
        "nvfp4" (rows the E2M1 codes [ids][width / 2], scales the E4M3 scales [ids][width / 16], dtype the decoded
        dtype, scale the global scale), as lookup-table-rows' store() takes them. On the device, or (host) copied into
        registered host memory, `rows` then free to go; the table serves `device`, by default the one `rows` are on
        (with host, rows read on the CPU never pass through the device)."""
        import torch
        if rows.dim() != 2 or rows.shape[0] < 1:
            raise ValueError("a table of rows of one width")
        if not self.host:
            return self.device_rows.store(rows, format, scales, scale, dtype, device)
        device = rows.device if device is None else torch.device(device)
        if format is None:
            return self.device_rows.open(rows.cpu(), rows.shape[1], rows.dtype, device)
        if scales is None:
            raise ValueError("NVFP4 rows need their scales")
        return self.device_rows.open(rows.cpu(), rows.shape[1] * 2, dtype or torch.bfloat16, device,
                                     format=format, scales=scales.cpu(), scale=scale)

    def open(self, source, width, dtype, device, format=None, scales=None, scale=1.0, resident=True):
        """A table that lies off the device (embeddings:host): source a CPU tensor of rows, or files as
        lookup-table-rows' open() takes them ({paths, offsets, rows}, a path or a list of paths), whose rows are read
        once into registered host memory and gathered over the link, whatever the `host` option (the table was put
        off the device). resident False (a plan that put the table in files, as host memory cannot hold it) is
        refused: this plugin keeps every table in memory, and lookup-table-rows reads one from its files. Returns its
        handle."""
        if not resident:
            raise ValueError("memory-table-rows keeps a table in memory, and the plan put this one in files (host "
                             "memory cannot hold it): lookup-table-rows reads a table from its files")
        return self.device_rows.open(source, width, dtype, device, format=format, scales=scales, scale=scale,
                                     resident=True)

    def prefetch(self, ids):
        """Nothing to read ahead: the table is in memory."""

    def lookup(self, ids):
        """The rows of `ids` from the last table stored. Ids outside the table raise IndexError, checked with one read
        of the device; inside a CUDA graph capture the check is left to the step that built the ids (a capture cannot
        read the device), so a model can capture its lookups."""
        return self.device_rows.lookup(ids)

    def facts(self):
        if self.device_rows.last is None:
            return {}
        last = self.device_rows.last
        held = "device" if last.mode == "device" else "host"
        return {"embeddings": {"table": held, "tables": len(self.device_rows.tables), "rows": self.encoding,
                               "held": [t.held for t in self.device_rows.tables]}}

    def close(self):
        self.device_rows.close()


def create(context, options, parts):
    return MemoryTableRows(options["host"], options["rows"], options["place"])
