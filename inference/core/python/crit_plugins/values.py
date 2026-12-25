"""Values: the rows a step's blocks compute with while the step program has not launched them (crit_plugins.program).

A Value stands for one output of a call the program recorded: it knows the output's shape, its dtype and the call that
makes it, and a block's code uses it as the tensor it stands for. Taking rows apart (a slice, a split, a reshape:
VIEWS) launches nothing: the Value of a part remembers how it is taken, which is done to the tensor once it is there.
Whatever else torch is asked to do with a Value needs its rows, so the program launches everything it recorded so far
and the operation runs on the tensors, its result a Value again.

A Value is no torch.Tensor (isinstance says so): a slot's plugin is never handed one, the program gives it the tensor.
A tensor that is no Value cannot be indexed by one (torch asks the indexed tensor alone): torch.take or index_select
take a Value of ids.
"""
from functools import partial

import torch

# torch's functions that may give a view of their first argument. One that copies here (a reshape of rows that are not
# side by side, a cast to another dtype) is a computation like any other.
VIEWS = frozenset("""view reshape flatten unflatten squeeze unsqueeze transpose swapaxes swapdims movedim moveaxis permute t
    expand expand_as view_as reshape_as narrow select split split_with_sizes chunk tensor_split unbind diagonal contiguous
    to type float half bfloat16 double detach __getitem__ T mT""".split())
CASTS = frozenset("to type float half bfloat16 double".split())
MAY_COPY = CASTS | {"reshape", "flatten", "contiguous", "reshape_as"}
# ... and those that ask for the shape alone.
ASKS = frozenset("size dim ndimension numel nelement".split())
SINGLE = frozenset({int, float, bool, str, type(None), torch.Tensor, torch.dtype, torch.Size})   # no Value inside


class Cell:
    """One output of a recorded call: what is known of it before the launch, its tensor after. `sure`: the dtype is
    certain (a prompt product's is its plugin's choice where the caller asks none)."""

    __slots__ = ("call", "index", "tensor", "shape", "dtype", "sure", "lane", "at")

    def __init__(self, call=None, index=None, shape=None, dtype=None, sure=True, tensor=None, lane=0, at=0):
        self.call, self.index, self.tensor = call, index, tensor
        self.shape, self.dtype, self.sure = shape, dtype, sure
        self.lane, self.at = lane, at   # where it was launched: the lane, and its place among that lane's launches


class Value:
    """An output of a recorded call (`_cell`), or a part of another Value (`_source`) as `_step` takes it: (function,
    the arguments after the first, keywords, which of its outputs). `_like`: its stand-in; `_kept`: (the output's tensor,
    the part of it), once there."""

    __slots__ = ("_program", "_cell", "_source", "_step", "_like", "_kept", "_sure", "__weakref__")

    def __init__(self, program, cell):
        self._program, self._cell, self._sure = program, cell, cell.sure
        self._source = self._step = self._like = self._kept = None

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        return operate(func, args, kwargs or {})

    # What a block asks of rows without computing anything
    @property
    def shape(self):
        if self._source is None and self._cell.shape is not None:
            return self._cell.shape
        return stand_in(self).shape

    @property
    def dtype(self):
        return stand_in(self).dtype if self._sure else tensor_of(self).dtype

    @property
    def device(self):
        return self._program.device if self._cell.tensor is None else self._cell.tensor.device

    @property
    def is_cuda(self):
        return self.device.type == "cuda"

    @property
    def ndim(self):
        return len(self.shape)

    def __len__(self):
        return self.shape[0]

    def __iter__(self):
        return iter(self.unbind(0))

    __hash__ = object.__hash__

    def __getattr__(self, name):
        """Every other method and attribute of a tensor."""
        found = getattr(torch.Tensor, name, None)
        if callable(found):
            return partial(_method, found, self)
        if name in _PROPERTIES:
            return operate(_PROPERTIES[name], (self,), {})
        return getattr(tensor_of(self), name)   # a flag of torch's, or what the rows carry (crit_plugins.quantized)

    def __repr__(self):
        cell = self._cell
        made = f"{cell.call}" if cell.call is not None else "a tensor"
        return f"Value({'launched' if cell.tensor is not None else 'to launch'}: {made})"


def _method(func, value, *args, **kwargs):
    return operate(func, (value, *args), kwargs)


def _transposed(name):
    def func(tensor):
        return getattr(tensor, name)
    func.__name__ = name
    return func


_PROPERTIES = {name: _transposed(name) for name in ("T", "mT")}


def _own(name):
    func = getattr(torch.Tensor, name)

    def method(self, *args, **kwargs):
        return operate(func, (self, *args), kwargs)
    method.__name__ = name
    return method


# A tensor's operators, which Python looks for in the class, and the views, which a block takes most
for _name in (*(f"__{name}__" for name in """add radd iadd sub rsub isub mul rmul imul truediv rtruediv itruediv floordiv
        rfloordiv mod pow rpow matmul rmatmul neg pos abs invert and or xor lshift rshift eq ne lt le gt ge getitem setitem
        bool int float index""".split()), *(VIEWS - set(_PROPERTIES) - {"__getitem__"})):
    setattr(Value, _name, _own(_name))
del _name


def values_in(*found):
    """The Values in arguments, those in tuples, lists and dicts among them."""
    values = []
    for value in found:
        kind = type(value)
        if kind is Value:
            values.append(value)
        elif kind in SINGLE:
            continue
        elif isinstance(value, (tuple, list)):
            values += values_in(*value)
        elif isinstance(value, dict):
            values += values_in(*value.values())
    return values


def operate(func, args, kwargs):
    """What torch gives for `func` of arguments that hold Values."""
    value = args[0] if args else None
    if type(value) is Value:
        name = func.__name__
        if name in ASKS:
            return func(stand_in(value), *args[1:], **kwargs)
        if name in VIEWS and _takes(name, args[1:], kwargs):
            found = _parts(value, func, name, args[1:], kwargs)
            if found is not None:
                return found
    return values_in(*args, kwargs)[0]._program.compute(func, args, kwargs)


def _takes(name, rest, kwargs):
    """Whether the arguments of a function of VIEWS leave it one: a cast by a dtype alone, an index of numbers and
    slices."""
    if name in ("to", "type"):
        return len(rest) + len(kwargs) == 1 and all(isinstance(v, torch.dtype) for v in (*rest, *kwargs.values()))
    if name in CASTS or name == "contiguous":
        return not rest and not kwargs
    if name == "__getitem__":
        index = rest[0] if isinstance(rest[0], tuple) else rest
        return all(i is None or i is Ellipsis or isinstance(i, (int, slice)) and not isinstance(i, bool) for i in index)
    return not values_in(rest, kwargs) or name.endswith("_as")


def _copies(func, base, rest, kwargs):
    """Whether a function of MAY_COPY gives other memory than its argument's (`base`, of the meta device)."""
    return func(base, *rest, **kwargs).untyped_storage()._cdata != base.untyped_storage()._cdata


def _parts(value, func, name, rest, kwargs):
    """The Values of what `func` takes of `value`'s rows, or None where it would copy them. Rows still to come are taken
    on their stand-in; a cast to the dtype they are expected in, and contiguous(), stay a step of the Value, since the
    launch may give them in another dtype or stride."""
    if name.endswith("_as"):
        rest = tuple(stand_in(v) if type(v) is Value else v for v in rest)
    base, tensor = stand_in(value), value._cell.tensor
    if name in MAY_COPY and not (name == "reshape" and base.is_contiguous()):
        twin = base if tensor is None else torch.empty_strided(base.shape, base.stride(), dtype=base.dtype, device="meta")
        if _copies(func, twin, rest, kwargs):   # found out without copying rows that are there
            return None
    found = func(base, *rest, **kwargs)
    if found is base and (tensor is not None or name not in CASTS and name != "contiguous"):
        return value
    if isinstance(found, (tuple, list)):
        return type(found)([_part(value, (func, rest, kwargs, i), part, tensor) for i, part in enumerate(found)])
    made = _part(value, (func, rest, kwargs, None), found, tensor)
    if name in CASTS:
        made._sure = True
    return made


def _part(value, step, like, tensor):
    made = Value(value._program, value._cell)
    made._source, made._step, made._like, made._sure = value, step, like, value._sure
    if tensor is not None:
        made._kept = tensor, like
    return made


def stand_in(value):
    """The Value's shape and layout: its tensor where that is there, else one of torch's meta device, which has no
    memory. Rows whose shape only their launch tells are launched."""
    if value._cell.tensor is not None:
        return tensor_of(value)
    if value._like is None:   # an output itself: a part's is made with it
        cell = value._cell
        if cell.shape is None:
            return tensor_of(value)
        value._like = value._program.meta(cell.shape, cell.dtype)
    return value._like


def tensor_of(value):
    """The tensor the Value stands for, launched where it is not there yet."""
    if value._cell.tensor is None:
        value._program.flush((value,))
    return launched(value)


def launched(value):
    """The tensor of a Value whose call is launched."""
    tensor = value._cell.tensor
    if value._source is None:
        return tensor
    if value._kept is not None and value._kept[0] is tensor:
        return value._kept[1]
    func, rest, kwargs, index = value._step
    found = func(launched(value._source), *rest, **kwargs)
    found = found if index is None else found[index]
    carried = getattr(tensor, "quantized", None)
    if carried and found is not tensor and whole(value):   # the same rows in another shape
        found.quantized = carried
    value._kept = (tensor, found)
    return found


def _whole(part, base):
    return (part.shape[0] == base.shape[0] and part.numel() == base.numel() and part.is_contiguous()
            and part.storage_offset() == base.storage_offset())


def whole(value):
    """Whether the Value is its call's output, each row in its own order: the output itself, or a reshape of its rows."""
    if value._source is None:
        return True
    cell, like = value._cell, value._like   # rows left unwritten have no layout of their own: the stand-in's says it
    return _whole(like, value._program.meta(cell.shape, cell.dtype) if like.is_meta else cell.tensor)


def half(value):
    """0 or 1 where the Value is the first or the second half of its call's output rows ([tokens][columns]), else None."""
    cell = value._cell
    if cell.tensor is not None or cell.shape is None or len(cell.shape) != 2 or cell.shape[1] % 2:
        return None
    (tokens, columns), like = cell.shape, stand_in(value)
    if like.shape != (tokens, columns // 2) or columns > 2 and like.stride(1) != 1 or \
            tokens > 1 and like.stride(0) != columns:
        return None
    return {0: 0, columns // 2: 1}.get(like.storage_offset())
