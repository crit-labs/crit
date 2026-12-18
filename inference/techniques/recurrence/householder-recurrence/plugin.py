"""householder-recurrence: the recurrence slot of gated DeltaProduct layers (code/householder.py)."""
from .householder.householder import HouseholderPool, HouseholderRecurrence, device_states, sub_tokens  # noqa: F401


def create(context, options, parts):
    found = HouseholderRecurrence(options["steps"], options["exact_rows"], options["chunk_fp32"], options["commit"],
                                  options["kernels"], prefill=options["prefill"], scan=options["scan"])
    found.elastic = bool(options["elastic"])
    found.prompt = device_states.asked_prompt(options["prompt_rows"], found.prompt)
    return found
