"""Rows that carry themselves quantized: how the kernel that makes a projection's input rows hands them to the
projection already in the activations' form, so the projection launches no quantizing pre-pass.

A projections plugin whose matrices multiply quantized activations (W8A8: each row in E4M3 by its own scale)
quantizes the rows it is given, one kernel before every product. The rows come from another slot's kernel (a norm, a
gated product, a sum of residual streams), which holds each row whole when it stores it and can write the quantized
row in the same launch. Neither plugin knows the other: the rows are a tensor as before, and the quantized row rides
on it as an attribute, in a form both sides know by name.

    y.quantized = {form: tensors, "version": y._version}

`form` names a quantizer by its arithmetic (FORMS); `tensors` are what that quantizer gives y's leading-dimension
rows (y [tokens][...]: a token's heads or streams together are one row of the projection). The attribute is exact or
absent: the tensors are bit for bit what the projection's own quantizer writes for y, so a product has the same bits
with and without it, and a plugin that cannot keep that attaches nothing. It is advisory: a reader that does not
know the form, or whose path takes the rows as they are, reads y.

- A producer (a norms plugin's device form) takes `quantize=form` on the functions that can attach it and lists the
  forms in its `quantize` attribute (a tuple; absent or empty: none).
- A consumer (a projections plugin) has `activation_form(matrix, rows, prompt) -> form or None`: the form a call of
  that many rows in that phase would read the rows in. Its matmul reads carried(x, form). Where a product can
  quantize plain rows inside its own launch, `prepass(matrix, rows, prompt) -> bool` says whether the call would launch
  a quantizer of its own; without it, every call that names a form does.
- The step program between them (crit_plugins.joins) asks the consumer, passes the form to the producer where it lists
  it, and keeps the attribute across reshapes and row slices (carry, rows).

Rows written in place after the producer's call no longer match what they carry: torch's in-place operations move
the tensor's version, and carried() then gives None.
"""

# form -> what tensors hold for rows y [tokens][K] (K: the product of y's other dimensions)
FORMS = {
    "fp8_rows": "(values BF16 [tokens][K], scale FP32 [tokens]): each row in E4M3 by its own scale, the scale the "
                "row's absolute maximum * fp32(1 / 448), at least 1e-12 (NaN with a NaN in the row), each value "
                "e4m3(clamp(x / scale, -448, 448)) held in BF16, which is exact (a W8A8 projection kernel's own "
                "row quantizer writes the same, and its products take them with their scale)",
    "fp8_codes": "(codes [tokens][K] of one byte, scale FP32 [tokens]): fp8_rows' values as E4M3 codes, which an FP8 "
                 "tensor-core product reads. A consumer that names this form (activation_form) reads nothing else of "
                 "the rows, so a producer asked to (stream_add_norm's rows=False) may leave y itself unwritten",
}


def attach(y, form, tensors):
    """y carrying its rows in `form` (a producer outside a kernel package; the packages set the attribute alone)."""
    y.quantized = {form: tensors, "version": y._version}
    return y


def carried(x, form):
    """The tensors x carries for `form`, or None: no attribute, another form, rows written since (the version), or
    tensors that are not x's rows (a view of other rows that kept the attribute)."""
    found = getattr(x, "quantized", None)
    if not found or form not in found or found.get("version", x._version) != x._version:
        return None
    tensors = found[form]
    if any(t.shape[0] != x.shape[0] or t.device != x.device for t in tensors):
        return None
    if tensors[0].dim() == 2 and tensors[0].shape[1] != x[0].numel():
        return None
    return tensors


def carry(source, view):
    """`view` (the same rows as `source` in another shape: a token's streams side by side) carrying what source
    carries."""
    found = getattr(source, "quantized", None)
    if found and view is not source and view.shape[0] == source.shape[0]:
        view.quantized = found
    return view


def rows(x, first, end):
    """x[first:end] carrying those rows of what x carries."""
    part = x[first:end]
    found = getattr(x, "quantized", None)
    if found:
        part.quantized = {form: tensors if form == "version" else tuple(t[first:end] for t in tensors)
                          for form, tensors in found.items()}
    return part
