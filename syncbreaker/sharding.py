"""Stable assignment of independent video conditions across GPU workers."""
from contextlib import contextmanager
import fcntl
from pathlib import Path


@contextmanager
def task_lock(directory, name, enabled):
    """Claim one independent task; a crashed process releases its lock."""
    if not enabled:
        yield True
        return
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/name).open('a') as handle:
        try:
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield True


def claimed_items(items, directory_for, name, enabled):
    """Hold one task lock throughout a loop body; advance releases the lock.

    Used by bounded CLI processes, whose exit also releases any active lock.
    """
    for item in items:
        with task_lock(directory_for(item),name,enabled) as claimed:
            if claimed:
                yield item


def variant_assignments(samples, variants, rank, world_size):
    """Keep assignment stable even when some inputs have not been prepared yet."""
    if len(set(variants)) != len(variants):
        raise ValueError('Variants must be unique for independent task sharding')
    return {
        sample['id']: [variant for index, variant in enumerate(variants)
                       if (sample_index * len(variants) + index) % world_size == rank]
        for sample_index, sample in enumerate(samples)
    }
