#include "scoped_runtime.h"
#include <cassert>
#include <iostream>
#include <locale>

struct GroupThousands : std::numpunct<char> {
    std::string do_grouping() const override { return "\3"; }
};

int main() {
    std::locale::global(std::locale(std::locale::classic(), new GroupThousands));
    std::cerr << std::hex;
    fort_scope_t context = 0;
    assert(!fort_scope_create(0, &context));
    assert(!fort_scope_set_device_budget(context, 12349));
    assert(!fort_scope_close(context));
    std::cerr << 255 << '\n';
}
