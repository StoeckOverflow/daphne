"""Explicit chunk parallelism for the NumPy benchmark variants."""
import numpy as np


def less_than(data, value, pool, threads):
    mask = np.empty(data.size, dtype=np.bool_)
    if pool is None or data.size <= 1:
        np.less(data, value, out=mask)
        return mask
    workers = min(threads, data.size)
    chunks = np.array_split(data, workers)
    outputs = np.array_split(mask, workers)
    futures = [pool.submit(np.less, chunk, value, out=output)
               for chunk, output in zip(chunks, outputs)]
    for future in futures:
        future.result()
    return mask


def chunk_is_sorted(chunk):
    return bool(np.all(chunk[:-1] <= chunk[1:]))


def is_sorted(data, pool, threads):
    if data.size <= 1:
        return True
    if pool is None:
        return chunk_is_sorted(data)
    workers = min(threads, data.size)
    chunks = np.array_split(data, workers)
    results = list(pool.map(chunk_is_sorted, chunks))
    return all(results) and all(left[-1] <= right[0] for left, right in zip(chunks, chunks[1:]))
