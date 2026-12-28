"""Reshaping by named dimensions (`mojepa.rearrange`).

`rearrange()` is einops' function of that name: a pattern names the input
dimensions, and then says how the output is made of them.
"""

from minigrad import Tensor, TensorError


def rearrange(
    x: Tensor, pattern: String, sizes: Dict[String, Int] = {}
) raises TensorError -> Tensor:
    """Permutes, splits, and merges dimensions as a pattern says.

    The two sides of the pattern hold the same names, once each. A group
    in parentheses is one dimension whose index runs through the names in
    it, the last fastest. On the left a group is split, and the size of
    all but one of its names must be given. `1` is a dimension of size 1.

    Args:
        x: The tensor.
        pattern: The pattern, such as `"b c t h w -> (b t) c h w"`.
        sizes: Sizes of names in the pattern (defaults to none).

    Returns:
        The rearranged tensor.

    Raises:
        TensorError: If the pattern is malformed or does not fit the shape of
            `x`. Einops' `...` is not supported.

    Examples:

    ```mojo
    var frames = rearrange(video, "b c t h w -> (b t) c h w")
    var back = rearrange(frames, "(b t) c h w -> b c t h w", {"b": 8})
    ```
    """
    var sides = List(pattern.split("->"))
    if len(sides) != 2:
        raise TensorError(
            .value, t"rearrange: '{pattern}' does not have one '->'"
        )
    var left = _parse(String(sides[0]))
    var right = _parse(String(sides[1]))
    var shape = x.shape()
    if len(left) != len(shape):
        raise TensorError(
            .shape, t"rearrange: '{pattern}' for a tensor of shape {shape}"
        )

    # Every name on the left, with its position and its size.
    var position = Dict[String, Int]()
    var split = List[Int]()
    for d in range(len(left)):
        var known = 1
        var unknown = -1
        for name in left[d]:
            if name in position:
                raise TensorError(
                    .value, t"rearrange: '{name}' twice in '{pattern}'"
                )
            position[name] = len(split)
            var size = sizes.get(name, -1)
            if size < 0 and unknown >= 0:
                raise TensorError(
                    .value, t"rearrange: '{pattern}' needs the size of '{name}'"
                )
            if size < 0:
                unknown = len(split)
            else:
                known *= size
            split.append(size)
        if unknown >= 0 and known > 0 and shape[d] % known == 0:
            split[unknown] = shape[d] // known
        elif unknown >= 0 or known != shape[d]:
            raise TensorError(
                .shape,
                (
                    t"rearrange: '{pattern}' splits dimension {d}, of size"
                    t" {shape[d]}, by {known}"
                ),
            )
    for name in sizes:
        if name not in position:
            raise TensorError(
                .value, t"rearrange: no '{name}' on the left of '{pattern}'"
            )

    var order = List[Int]()
    var merged = List[Int]()
    for group in right:
        var size = 1
        for name in group:
            var p = position.get(name, -1)
            if p < 0 or p in order:
                raise TensorError(
                    .value,
                    (
                        t"rearrange: '{name}' is not once on each side of"
                        t" '{pattern}'"
                    ),
                )
            order.append(p)
            size *= split[p]
        merged.append(size)
    if len(order) != len(split):
        raise TensorError(.value, t"rearrange: '{pattern}' drops a dimension")
    return x.reshape(split).permute(order).reshape(merged)


def _parse(side: String) raises TensorError -> List[List[String]]:
    """The dimensions of one side of a pattern, each a list of names (none
    for `1`)."""
    var out = List[List[String]]()
    var group = List[String]()
    var inside = False
    var spaced = side.replace("(", " ( ").replace(")", " ) ")
    for piece in spaced.split():
        var token = String(piece)
        if token == "(" or token == ")":
            if inside == (token == "("):
                raise TensorError(
                    .value, t"rearrange: unbalanced parentheses in '{side}'"
                )
            if inside:
                out.append(group^)
                group = List[String]()
            inside = not inside
        elif token == "1":
            if not inside:
                out.append(List[String]())
        elif "." in token:
            raise TensorError(.value, "rearrange: '...' is not supported")
        elif inside:
            group.append(token)
        else:
            out.append([token])
    if inside:
        raise TensorError(
            .value, t"rearrange: unbalanced parentheses in '{side}'"
        )
    return out^
