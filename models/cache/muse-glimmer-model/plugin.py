"""The model plugin of Muse Glimmer checkpoints: the layout beside this file (layout.json) composed by the models core
(models/core/model-template, the plugin this one extends) from the model techniques it names, two of them the
family's own (techniques/: split-gated-attention, normed-sandwich)."""
from pathlib import Path

from .core.template.compose import model_plugin

resolve, memory, create = model_plugin(Path(__file__).resolve().parent)
