"""The model plugin of GLM-5.3-Flash checkpoints (transformers' glm5_next_text): the layout beside this file
(layout.json) composed by the models core (model-template, the plugin this one extends) from the model techniques it
names, the family's own among them (techniques/glm5next)."""
from pathlib import Path

from .core.template.compose import model_plugin

resolve, memory, create = model_plugin(Path(__file__).resolve().parent)
