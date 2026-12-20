# Partial fparser stubs

Pyright and Pylance use these stubs to check the compiler's tree walks.
The `partial` marker in `py.typed` lets them read other modules such as
`fparser.two.Fortran2003` from the installed package.

Check node kinds before using these deliberately broad types.

| Declaration | What to expect at runtime |
| --- | --- |
| `items: tuple[Any, ...]` | Nodes, strings, `None` or nested tuples |
| `content` on `Base` | Only block constructs have it |
| Unfiltered `walk(node)` returning `list[Base]` | Results can include strings and `None` |
