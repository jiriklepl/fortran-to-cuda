"""Helpers of the tests that read IR: narrowing a union to one of its classes."""


def narrow[T](value: object, kind: type[T]) -> T:
    """
    Return `value` as an instance of `kind`, and fail the test when it is not.

    For a body whose first statement is a loop:

    loop = narrow(function.body.statements[0], Loop)
    """
    assert isinstance(value, kind), (
        f"expected {kind.__name__}, got {type(value).__name__}"
    )
    return value
