from fparser.two.Fortran2003 import Program

class ParserFactory:
    def create(self, std: str | None = None) -> type[Program]: ...
