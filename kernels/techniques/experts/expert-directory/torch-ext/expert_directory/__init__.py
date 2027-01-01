"""expert-offload's cache directory on the device (crit's kernel expert-directory, which crit's expert-offload
plugin loads for its cache, built on this GPU): the plan of one routed layer over a step's routes (hits pinned,
misses admitted by the clock or the recent policy, or sent to the CPU tier; a prompt chunk's layer into ring slots)
and the fills that copy the admitted bundles from the device-readable store into the slots, by SM loads; fill_program
rebuilds them from a store in another layout (CSF scales). One launch each, capture-safe, no host synchronization; the
rule is device_cache.LayerDirectory's, bit for bit. An empty tensor stands for an absent buffer (directory_ops.cu).

    plan(key_slot, slot_key, slot_ref, slot_pin, state, counters, seen, route_counts, quota, admit_quota, layer,
         experts, ids, top, rows, row_counters, ring, out, jobs, job_count, slot_last, victims, recent, pending,
         range, link, place=None, kinds=None, kind=0)   # slots of several kinds: where each lies, its kind, the layer's
    fill(source, store, jobs, job_count, blocks, vector, job_first, bytes=0, spans=None, experts=0)
        # bytes: a bundle's own, in its slot; spans [layers][2]: a flat source, each layer's first byte and bundle bytes
    fill_program(source, store, jobs, job_count, program, shared, blocks)
    post(words, capacity, jobs, job_count, prior)
    exchange(words, capacity, host, store, jobs, job_count, prior, state, blocks)

post and exchange are the copies from a store that keeps some bundles in host memory and all in a file: a plan's copies
posted into a slot of one of the host's handoffs (words: the slot's four device addresses, crit_plugins.host's
Handoff.words), and after the handoff's join each slot swapped with the host row that holds its bundle. capacity: the
most copies a job lists; job_bytes(capacity) is its payload.
"""
import torch

from ._ops import ops

__all__ = ["exchange", "fill", "fill_program", "job_bytes", "plan", "post"]


def plan(key_slot, slot_key, slot_ref, slot_pin, state, counters, seen, route_counts, quota, admit_quota, layer,
         experts, ids, top, rows, row_counters, ring, out, jobs, job_count, slot_last, victims, recent, pending, range_,
         link, place=None, kinds=None, kind=0):
    ops.plan(key_slot, slot_key, slot_ref, slot_pin, state, counters, seen, route_counts, quota, int(admit_quota),
             int(layer), int(experts), ids, int(top), rows, row_counters, ring, out, jobs, job_count, slot_last,
             victims, recent, pending, range_, bool(link), quota[:0] if place is None else place,
             slot_ref[:0] if kinds is None else kinds, int(kind))


def fill(source, store, jobs, job_count, blocks, vector, job_first, bytes=0, spans=None, experts=0):
    if spans is None:
        spans = job_first.new_zeros(0, dtype=torch.int64)
    ops.fill(source, store, jobs, job_count, int(blocks), int(vector), job_first, int(bytes), spans, int(experts))


def fill_program(source, store, jobs, job_count, program, shared, blocks):
    ops.fill_program(source, store, jobs, job_count, program, int(shared), int(blocks))


def job_bytes(capacity):
    """The payload of a job of up to `capacity` copies: its header, then keys, evicted keys and rows (int32 each)."""
    return 16 + 12 * int(capacity)


def post(words, capacity, jobs, job_count, prior):
    ops.post(*words, int(capacity), jobs, job_count, prior)


def exchange(words, capacity, host, store, jobs, job_count, prior, state, blocks):
    ops.exchange(*words, int(capacity), host, store, jobs, job_count, prior, state, int(blocks))
