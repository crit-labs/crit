"""The model plugin of NemoChonk checkpoints (Mistral's NemoChonk-Nano, model_type nemochonk): the layout beside this
file (layout.json) composed by the models core (model-template, the plugin this one extends) from the model
techniques it names, the family's own among them (techniques/nemochonk)."""
from pathlib import Path

from .core.template.compose import model_plugin

resolve, memory, create = model_plugin(Path(__file__).resolve().parent)
