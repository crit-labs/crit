"""The model plugin of Nemotron-H checkpoints (Nemotron 3 and 3.5, text and the omni release\x27s language model): the
layout beside this file (layout.json) composed by the models core (models/core/model-template, the plugin this one
extends) from the model techniques it names, the family\x27s own among them (techniques/nemotron-h)."""
from pathlib import Path

from .core.template.compose import model_plugin

resolve, memory, create = model_plugin(Path(__file__).resolve().parent)
