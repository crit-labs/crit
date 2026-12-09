"""Launches whose tiles fit the device's shared memory: a structure's default knobs, or a tuning made on a GPU of more
shared memory, need not fit another GPU (sm_120 opts into 101,376 bytes a block, sm_90 and sm_100 into 232,448). A
launch that runs out of shared memory steps down along the structure's own `smaller` rule (knobs that only change
speed, never a row's bits), once a geometry: the knobs it found are kept in the caller's `cache`."""
import triton


def fitted(launch, knobs, smaller, cache, key, selected=False):
    """launch(knobs) with knobs whose tiles this device's shared memory holds: `knobs`, else the first of their
    smaller(knobs) steps that fits (smaller returns None where it has no smaller step), found once for `key` (a
    geometry, the device among it) and kept in `cache`. selected: the knobs are a sweep's selection
    (crit_kernels.build.select), launched as they are, so a configuration that does not fit fails and the sweep drops
    it. Returns launch's result."""
    held = (key, tuple(sorted(knobs.items())))
    found = cache.get(held, knobs)
    while True:
        try:
            out = launch(found)
        except triton.runtime.errors.OutOfResources as error:
            step = None if selected or "shared memory" not in str(error) else smaller(found)
            if step is None:
                raise
            found = step
            continue
        cache[held] = found
        return out
