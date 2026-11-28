# Type stubs for fparser

fparser has no type annotations. These stubs describe the part of it that the
compiler uses, so that pyright (and Pylance, which reads `typings/` at the
workspace root) can check the code that walks fparser trees.

They are deliberately loose where fparser is dynamic: a node's `items` is
`tuple[Any, ...]`, because its members are nodes, strings, `None` or nested
tuples depending on the node's class. `content` is declared on every node,
although only block constructs have it; the compiler reads it after checking a
node's kind. Likewise `walk(node)` without a type to select is a `list[Base]`,
although it also holds the strings and `None`s among the nodes' items; the
compiler selects from it by kind.

The package is a partial stub (`py.typed` says `partial`): modules not stubbed
here, such as `fparser.two.Fortran2003`, are read from the installed package,
and their classes derive from the `Base` declared here.
