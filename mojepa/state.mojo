"""Named tensors and checkpoints (`mojepa.state`).

A `StateDict` lists the tensors of a model under PyTorch's names
(`encoder.layer1.conv1.weight`), and saves them to and loads them from a
safetensors file. PyTorch's `safetensors.torch.save_file(
model.state_dict(), path)` writes files that load here, and
`load_file(path)` reads the files written here.

```mojo
var state = StateDict()
state.add("model", model)
state.add("optimizer", optimizer)
state.save("checkpoint.safetensors")
...
state.load("checkpoint.safetensors")  # into the same tensors
```
"""

from std.ffi import external_call

from minigrad import DT, Tensor, TensorError
from minigrad.nn import BatchNorm, Conv2d, LayerNorm, Linear
from minigrad.safetensors import safe_load


trait Stateful:
    """Something with named tensors to save: a model or an optimizer."""

    def add_state(
        self, prefix: String, mut state: StateDict
    ) raises TensorError:
        """Adds each tensor to `state`, under a name that starts with
        `prefix`.

        An implementation calls `state.add(join(prefix, "conv1"),
        self.conv1)` for each of its layers and tensors.

        Args:
            prefix: The name of this object, possibly empty.
            state: The dictionary to add to.

        Raises:
            TensorError: If a name is already taken.
        """
        ...


def join(prefix: String, name: String) -> String:
    """Joins the parts of a tensor's name with a dot.

    Args:
        prefix: The name of the owner, possibly empty.
        name: The name within the owner.

    Returns:
        `prefix.name`, or `name` when `prefix` is empty.
    """
    if prefix.byte_length() == 0:
        return name
    return String(t"{prefix}.{name}")


struct StateDict(Movable, Sized):
    """An ordered dictionary from names to tensors.

    It holds the tensors themselves, not copies of their values: loading
    into the dictionary changes the model it was collected from.
    """

    var names: List[String]
    """The names, in the order they were added."""
    var tensors: List[Tensor]
    """The tensor of each name."""
    var _index: Dict[String, Int]
    """The position of each name."""

    def __init__(out self):
        """Creates an empty dictionary."""
        self.names = List[String]()
        self.tensors = List[Tensor]()
        self._index = Dict[String, Int]()

    def __len__(self) -> Int:
        """Counts the tensors.

        Returns:
            The number of tensors.
        """
        return len(self.names)

    def __contains__(self, name: String) -> Bool:
        """Tells whether there is a tensor of this name.

        Args:
            name: The name.

        Returns:
            Whether `name` was added.
        """
        return name in self._index

    def __getitem__(self, name: String) raises TensorError -> Tensor:
        """Looks a tensor up.

        Args:
            name: The name.

        Returns:
            The tensor.

        Raises:
            TensorError: If there is no tensor of this name.
        """
        var i = self._index.get(name, -1)
        if i < 0:
            raise TensorError(.index, t"StateDict: no tensor '{name}'")
        return self.tensors[i]

    def add(mut self, name: String, tensor: Tensor) raises TensorError:
        """Adds a tensor.

        Args:
            name: Its name.
            tensor: The tensor.

        Raises:
            TensorError: If the name is taken.
        """
        if name in self._index:
            raise TensorError(.value, t"StateDict: '{name}' added twice")
        self._index[name] = len(self.names)
        self.names.append(name)
        self.tensors.append(tensor)

    def add[M: Stateful](mut self, prefix: String, owner: M) raises TensorError:
        """Adds the tensors of a model or an optimizer.

        Parameters:
            M: The type of the owner.

        Args:
            prefix: The start of the names, possibly empty.
            owner: The owner.

        Raises:
            TensorError: If a name is taken.
        """
        owner.add_state(prefix, self)

    def add(mut self, prefix: String, layer: Linear) raises TensorError:
        """Adds a linear layer's `weight`, and `bias` if it has one.

        Args:
            prefix: The start of the names.
            layer: The layer.

        Raises:
            TensorError: If a name is taken.
        """
        self._add_affine(prefix, layer.weight, layer.bias)

    def add(mut self, prefix: String, layer: Conv2d) raises TensorError:
        """Adds a convolution's `weight`, and `bias` if it has one.

        Args:
            prefix: The start of the names.
            layer: The layer.

        Raises:
            TensorError: If a name is taken.
        """
        self._add_affine(prefix, layer.weight, layer.bias)

    def add(mut self, prefix: String, layer: LayerNorm) raises TensorError:
        """Adds a layer normalization's `weight` and `bias`.

        Args:
            prefix: The start of the names.
            layer: The layer.

        Raises:
            TensorError: If a name is taken.
        """
        self._add_affine(prefix, layer.weight, layer.bias)

    def add(mut self, prefix: String, layer: BatchNorm) raises TensorError:
        """Adds a batch normalization's `weight`, `bias`, `running_mean`,
        and `running_var`.

        Args:
            prefix: The start of the names.
            layer: The layer.

        Raises:
            TensorError: If a name is taken.
        """
        self._add_affine(prefix, layer.weight, layer.bias)
        self.add(join(prefix, "running_mean"), layer.running_mean)
        self.add(join(prefix, "running_var"), layer.running_var)

    def _add_affine(
        mut self, prefix: String, weight: Tensor, bias: Optional[Tensor]
    ) raises TensorError:
        self.add(join(prefix, "weight"), weight)
        if case .some(b) = bias:
            self.add(join(prefix, "bias"), b)

    def save(self, path: String) raises TensorError:
        """Writes the tensors to a safetensors file.

        The file is written beside `path` and then moved there, so an
        interrupted save leaves an earlier checkpoint intact.

        Args:
            path: The file, replaced if it exists.

        Raises:
            TensorError: If the file cannot be written, or a tensor has an
                element type that minigrad's reader lacks (`float16`,
                `bfloat16`, and the unsigned types but `uint8`).
        """
        var values = List[Tensor](capacity=len(self))
        for t in self.tensors:
            values.append(t.contiguous().to("CPU"))
        Tensor.realize_all(values)

        var header = String("{")
        var end = 0
        for i in range(len(self)):
            ref t = values[i]
            var start = end
            end += t.numel() * t.dtype().itemsize()
            if i > 0:
                header += ","
            header += _quote(self.names[i])
            header += ':{"dtype":"'
            header += _dtype_name(t.dtype(), self.names[i])
            header += '","shape":['
            var shape = t.shape()
            for d in range(len(shape)):
                if d > 0:
                    header += ","
                header += String(shape[d])
            header += String(t'],"data_offsets":[{start},{end}]')
            header += "}"
        header += "}"
        while header.byte_length() % 8 != 0:
            header += " "  # the data starts at a multiple of 8

        var length = List[Byte](capacity=8)
        for b in range(8):
            length.append(Byte((header.byte_length() >> (8 * b)) & 0xFF))
        var partial = String(t"{path}.partial")
        with open(partial, "w") as f:
            f.write_all(Span(length))
            f.write_all(header.as_bytes())
            for t in values:
                f.write_all(
                    # SAFETY: `t` is realized and contiguous, so its buffer
                    # holds this many bytes, and `values` keeps it alive.
                    Span[Byte, MutUnsafeUntrackedOrigin](
                        unsafe_ptr=t.data_ptr(),
                        length=t.numel() * t.dtype().itemsize(),
                    )
                )
        _rename(partial, path)

    def load(self, path: String, *, strict: Bool = True) raises TensorError:
        """Reads values for the tensors from a safetensors file.

        Nothing changes unless every tensor can be loaded. Entries named
        `num_batches_tracked`, which PyTorch's batch normalization saves
        and this package has no use for, are ignored.

        Args:
            path: The file.
            strict: Whether the names must be the same in the file and
                here (defaults to `True`). Otherwise a tensor that the
                file lacks keeps its value, and extra entries are ignored.

        Raises:
            TensorError: If the file cannot be read, the names differ and
                `strict` is set, or a shape or element type differs.
        """
        var read = safe_load(path, "num_batches_tracked")
        for i in range(len(self)):
            ref name = self.names[i]
            guard case .some(new) = read.get(name) else:
                if strict:
                    raise TensorError(.format, t"{path}: no tensor '{name}'")
                continue
            ref old = self.tensors[i]
            if new.shape() != old.shape() or new.dtype() != old.dtype():
                raise TensorError(
                    .format,
                    (
                        t"{path}: '{name}' is {new.dtype()} {new.shape()}, not"
                        t" {old.dtype()} {old.shape()}"
                    ),
                )
        if strict:
            for name in read:
                if name not in self:
                    raise TensorError(
                        .format, t"{path}: unexpected tensor '{name}'"
                    )
        for i in range(len(self)):
            if case .some(value) = read.get(self.names[i]):
                ref old = self.tensors[i]
                _ = old.assign(value.to(old.device()))


def _dtype_name(dtype: DT, name: String) raises TensorError -> String:
    """The safetensors name of `dtype`, the type of tensor `name`."""
    match dtype:
        case DT.float32:
            return "F32"
        case DT.float64:
            return "F64"
        case DT.int64:
            return "I64"
        case DT.int32:
            return "I32"
        case DT.int16:
            return "I16"
        case DT.int8:
            return "I8"
        case DT.uint8:
            return "U8"
        case DT.bool:
            return "BOOL"
        case _:
            raise TensorError(
                .dtype,
                t"StateDict.save: '{name}' is {dtype}, which cannot be loaded",
            )


def _quote(name: String) raises TensorError -> String:
    """`name` as a JSON string."""
    for b in name.as_bytes():
        if b < 32:
            raise TensorError(
                .value, "StateDict.save: control character in a name"
            )
    var escaped = name.replace("\\", "\\\\").replace('"', '\\"')
    return String(t'"{escaped}"')


def _rename(var old: String, var new: String) raises TensorError:
    """Moves a file, replacing `new`; the standard library has no such
    function."""
    # SAFETY: `rename(2)` reads two null-terminated strings, which
    # `as_c_string_span` makes, and keeps neither.
    var failed = external_call["rename", Int32](
        old.as_c_string_span(), new.as_c_string_span()
    )
    if failed != 0:
        raise TensorError(.file, t"cannot move {old} to {new}")
