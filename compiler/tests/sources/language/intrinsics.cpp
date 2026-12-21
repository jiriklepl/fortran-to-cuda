
#include "common_functions.cuh"
#include <cassert>
#include <limits>
int main() {
    using namespace generated_kernels::numeric;
    volatile int minimum = std::numeric_limits<int>::min();
    // Native integer division can trap on MIN / -1 even though its remainder is 0.
    assert(mod(minimum, -1) == 0);
    assert(modulo(minimum, -1) == 0);
    assert(sign(minimum, -1) == minimum);
    assert(dim(minimum, 1) == 0);
    int a = 0, p = 0, mask = 0;
    assert(modulo(++a, ++p) == 0);
    assert(a == 1 && p == 1);
    assert(merge(++a, ++p, ++mask) == 2);
    assert(a == 2 && p == 2 && mask == 1);
    assert(nint(::nextafter(0.5, 0.0)) == 0);
    assert(nint(::nextafter(-0.5, 0.0)) == 0);
    assert(nint(1.5) == 2 && nint(-1.5) == -2);
    assert(std::signbit(sign(1.0, -0.0)));
    assert(std::signbit(modulo(0.0, -1.0)));
}
