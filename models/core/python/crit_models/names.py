"""A checkpoint's tensor names as a model plugin's blocks read them: the layout's `names` rules.

A checkpoint that names its tensors its own way (a multimodal release's text model under a prefix of its own, a part
spelled otherwise, layers numbered from another start) gets `names` rules in its model plugin's layout: [[pattern,
replacement], ...] regular expressions applied in order to every name (re.sub), so the blocks read it under the names
they know. A rule's third entry shifts the number its first group matched (a layer's tensor the checkpoint keeps
under the number before). Every reader of a checkpoint through a layout (the models core's Checkpoint, the preflight's
facts, a manifest's dry load) renames with renamed(), so they agree on every name.
"""
import re


def _rule(entry):
    pattern, replacement = re.compile(entry[0]), entry[1]
    if len(entry) < 3:
        return pattern, replacement
    shift = int(entry[2])
    return pattern, lambda found: found.expand(replacement.replace("\\1", str(int(found.group(1)) + shift)))


def renamed(names, rules):
    """{the blocks' name: the checkpoint's name} of every name in `names` under the layout's `rules` (none: each name
    its own). Two names the rules give one name raise ValueError naming both."""
    compiled = [_rule(entry) for entry in rules or ()]
    found = {}
    for name in names:
        new = name
        for pattern, replacement in compiled:
            new = pattern.sub(replacement, new)
        if new in found:
            raise ValueError(f"the layout's names give {found[new]} and {name} one name, {new}")
        found[new] = name
    return found
