"""The model plugin of Hy4.1-flash checkpoints (transformers' hy_v4_flash): the layout beside this file (layout.json)
composed by the models core (model-template, the plugin this one extends) from the model techniques it names, the
family's own among them (techniques/hy4flash)."""
from pathlib import Path

from .core.template.compose import model_plugin

resolve, memory, create = model_plugin(Path(__file__).resolve().parent)
