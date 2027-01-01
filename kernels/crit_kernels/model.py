"""What a sweep needs to know about a checkpoint: its config, its tensors' dtypes and shapes and the matrices rows are
multiplied by, as Core describes the model (crit_core.model.open_model): from the headers alone, no weights are loaded
and no model code runs."""
from functools import cached_property
import json
from pathlib import Path

from crit_core.model import open_model
from crit_core.model.config import text_section


def loaded_matrices(path):
    """The matrix shapes an engine loaded, from a JSON file: a list of {N, K, format}, an engine's facts ({"matrices":
    [...]}, crit serve's /v1/models engine_facts) or crit run serve --check's report (logs/serve-check-attempt-*.json),
    whose draft_bytes check keeps the served engine's facts."""
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(value, dict) and "checks" in value:
        value = next((c["engine_facts"] for c in value["checks"] if isinstance(c, dict) and c.get("engine_facts")), {})
    if isinstance(value, dict):
        value = (value.get("engine_facts") or value).get("matrices")
    if not isinstance(value, list) or not value or not all(
            isinstance(m, dict) and isinstance(m.get("N"), int) and isinstance(m.get("K"), int) and m.get("format")
            for m in value):
        raise ValueError(f"{path} holds no loaded matrices: a list of {{N, K, format}}, an engine's facts with "
                         "matrices, or a serve --check report of an engine whose projections record them")
    return [{"name": f"loaded.{i}", "N": m["N"], "K": m["K"], "format": m["format"]} for i, m in enumerate(value)]


class Model:
    def __init__(self, folder, matrices=None):
        """matrices: the shapes an engine loaded (loaded_matrices), which matrices() returns instead of reading
        the checkpoint's own and guessing its stacks."""
        self.loaded, self.folder, self.source = matrices, Path(folder), open_model(folder)
        if matrices is None and self.source.format is None and not self.config:
            # A folder with no checkpoint in it (such as a model's folder whose files lie in a revision subfolder)
            # would give no shapes, and a sweep or the gates would then check nothing.
            raise FileNotFoundError(f"{self.folder} holds no checkpoint (no config.json and no weight files): give the "
                                    "folder that holds them")

    @cached_property
    def config(self):
        """config.json, or the one Core derives for a GGUF without its own; {} where the folder has none."""
        return self.source.json("config.json") or {}

    @property
    def quantization(self):
        return self.source.quantization

    @cached_property
    def text(self):
        """The text section by Core's rules: a multimodal checkpoint's text_config (else llm_config) over the root."""
        return text_section(self.config)

    @cached_property
    def tensors(self):
        """{name: (dtype, shape)} of every tensor, by its safetensors dtype or GGUF type."""
        return {name: (tensor.dtype, tuple(tensor.shape)) for name, tensor in self.source.tensors.items()}

    def matrices(self):
        """The matrices an engine of the checkpoint loads: every linear weight stored() finds, then the stacked matrices
        engines load (_stacked), which name their parts (a GGUF checkpoint's unstacked: GGUF names do not say which
        matrices an engine stacks; --matrices gives the engine's own). Given the shapes an engine loaded, those alone:
        they have no tensor names and leave out what an engine holds in no matrix (experts' bundles: stored())."""
        if self.loaded is not None:
            return [dict(m) for m in self.loaded]
        found = self.stored()
        return found if self.source.format == "gguf" else found + self._stacked(found)

    def stored(self):
        """Every linear weight the checkpoint stores as {name, N, K, format}, whatever shapes an engine loaded: N its
        output rows, K its inputs, the format's name as an engine's facts give it (bf16, nvfp4, fp8, mxfp8, a GGUF's
        type), or exl3 with its "bits"; a stack of experts [E][N][K] with "experts" E. Left out are the matrices no
        engine runs as they are stored (AWQ's and GPTQ's: weight_formats.int4_shapes)."""
        found = []
        for name, matrix in self.source.matrices.items():
            stored = "exl3" if matrix.scheme == "exl3" else (matrix.format or "").removeprefix("gguf:").split(":")[0]
            if stored and self._multiplies(matrix):
                found.append({"name": name, "N": matrix.shape[-2], "K": matrix.shape[-1], "format": stored,
                              **({"bits": matrix.bits} if stored == "exl3" else {}),
                              **({"experts": matrix.shape[0]} if len(matrix.shape) == 3 else {})})
        return found

    def _multiplies(self, matrix):
        """Whether rows are multiplied by the matrix: a stack of experts or two dimensions, but for a norm and a lookup
        table; the table the head is tied to is the head's matrix."""
        if len(matrix.shape) == 3:
            return "experts" in matrix.base or "_exps" in matrix.base
        table = "embed" in matrix.base or "embd" in matrix.base
        return (len(matrix.shape) == 2 and "norm" not in matrix.base.rpartition(".")[2]
                and (not table or matrix.base == self._tied))

    @cached_property
    def _tied(self):
        """The one matrix with a row a token of the vocabulary; None where a head is stored beside the table."""
        rows = [matrix.base for matrix in self.source.matrices.values()
                if matrix.shape and len(matrix.shape) == 2 and matrix.shape[0] == self.get("vocab_size")]
        return rows[0] if len(rows) == 1 else None

    @staticmethod
    def _stacked(matrices):
        """Engines stack the matrices of one module that read the same input (q, k and v; gate and up) into one
        matrix of their rows together, so a sweep meets those shapes too: one {name, N, K, format, stacked} per group
        of two or more siblings with the same K and format (EXL3 trellises and stacks of experts stay apart)."""
        groups = {}
        for m in matrices:
            parent, _, leaf = m["name"].rpartition(".")
            if parent and m["format"] != "exl3" and "experts" not in m:
                groups.setdefault((parent, m["K"], m["format"]), []).append(m)
        return [{"name": f"{parent}.{'|'.join(m['name'].rpartition('.')[2] for m in group)}",
                 "N": sum(m["N"] for m in group), "K": K, "format": fmt, "stacked": [m["name"] for m in group]}
                for (parent, K, fmt), group in groups.items() if len(group) > 1]

    def expert_tensors(self):
        """{name: (dtype, shape)} of the tensors stored as routed experts' (one an expert, or a stack of them)."""
        return {name: entry for name, entry in self.tensors.items() if ".experts." in name or "_exps" in name}

    def expert_width(self):
        """An expert's MLP width: the MoE's own key, else intermediate_size where the stored experts have it (alone,
        or twice for gate and up in one): a config whose every layer routes may state no other. None where neither
        says."""
        width = self.get("moe_intermediate_size", "expert_intermediate_size")
        if width:
            return width
        width = self.get("intermediate_size")
        stored = any({width, 2 * width} & set(shape) for _, shape in self.expert_tensors().values()) if width else False
        return width if stored else None

    def get(self, *names, default=None):
        """The first of names in the text model's config."""
        for name in names:
            if name in self.text:
                return self.text[name]
        return default


__all__ = ["Model"]
