"""Bounded reads of finished local files for h18_reader.py: a regular file only, at
most MAX_BYTES, and the same size before and after the read. A pipe, a device or a growing file is an OSError."""
import os
import stat

MAX_BYTES = 256 * 1024 * 1024


def read_bytes(path):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK), "rb") as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise OSError(f"{path}: not a regular file")
        if st.st_size > MAX_BYTES:
            raise OSError(f"{path}: larger than {MAX_BYTES} bytes")
        data = f.read(st.st_size + 1)
    if len(data) != st.st_size:
        raise OSError(f"{path}: changed during the read")
    return data
