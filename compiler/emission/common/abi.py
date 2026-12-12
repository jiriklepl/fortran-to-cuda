"""Describe the ordered parameter list shared by all generated interfaces."""

from __future__ import annotations

from dataclasses import dataclass

from compiler.ir import Symbol


@dataclass(frozen=True)
class AbiArgument:
    """One scalar, array, or extent in the shared parameter list."""

    symbol: Symbol

    # The dimension of the array whose extent this is, counted from 1.
    # None for the scalar or the array itself.
    dimension: int | None = None

    @property
    def name(self) -> str:
        return (
            self.symbol.cpp_name
            if self.dimension is None
            else name_dimension(self.symbol, self.dimension)
        )


def list_abi_arguments(symbols: tuple[Symbol, ...]) -> tuple[AbiArgument, ...]:
    """
    List what generated code takes for the symbols, in their order.

    A scalar is one argument. An array is followed by one extent for each of
    its dimensions: an array ``a(:, :)`` whose C++ name is ``fort_v0_a`` gives
    ``fort_v0_a``, ``fort_v0_a_dim1`` and ``fort_v0_a_dim2``.
    """
    return tuple(
        argument
        for symbol in symbols
        for argument in (
            AbiArgument(symbol),
            *(
                AbiArgument(symbol, dimension)
                for dimension in range(1, symbol.rank + 1)
            ),
        )
    )


def name_dimension(symbol: Symbol, dimension: int) -> str:
    """Name the extent of one dimension of an array, counted from 1."""
    return f"{symbol.cpp_name}_dim{dimension}"
