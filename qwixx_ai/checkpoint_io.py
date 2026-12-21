"""Bound checkpoint archives and validate tensors before use."""
import math
import os
import stat
import zipfile

import torch

MAX_BYTES = 128 * 1024 * 1024


def read_checkpoint(path):
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= MAX_BYTES:
            raise ValueError("Invalid checkpoint file size or type")
        with zipfile.ZipFile(stream) as archive:
            entries = archive.infolist()
            if len(entries) > 512 or sum(e.file_size for e in entries) > MAX_BYTES:
                raise ValueError("Checkpoint archive exceeds limits")
            if any(e.compress_type != zipfile.ZIP_STORED or
                   (e.filename.endswith(".pkl") and e.file_size > 1048576)
                   for e in entries):
                raise ValueError("Unsupported checkpoint archive")
        stream.seek(0)
        payload = torch.load(stream, map_location="cpu", weights_only=True)
    pending = [payload]
    remaining = 4096
    tensors = 0
    elements = 0
    tensor_bytes = 0
    while pending:
        item = pending.pop()
        if isinstance(item, (dict, list, tuple)):
            remaining -= len(item)
            if remaining < 0:
                raise ValueError("Excessive checkpoint metadata")
            pending.extend(item.values() if isinstance(item, dict) else item)
        elif isinstance(item, torch.Tensor):
            tensors += 1
            elements += item.numel()
            tensor_bytes += item.numel() * item.element_size()
            if (tensors > 256 or elements > MAX_BYTES // 4 or item.ndim > 4
                    or tensor_bytes > MAX_BYTES or any(dim > 65536 for dim in item.shape)):
                raise ValueError("Checkpoint tensor schema exceeds limits")
            if item.layout != torch.strided:
                raise ValueError("Unsupported checkpoint tensor layout")
            if not torch.isfinite(item).all().item():
                raise ValueError("Checkpoint contains non-finite model parameters")
        elif isinstance(item, float) and not math.isfinite(item):
            raise ValueError("Non-finite checkpoint metadata")
    return payload
