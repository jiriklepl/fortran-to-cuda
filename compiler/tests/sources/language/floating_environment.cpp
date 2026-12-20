
#include "floating_environment.hpp"
#include <cassert>
#include <stdexcept>
int main() {
    std::feclearexcept(FE_ALL_EXCEPT);
    std::feraiseexcept(FE_INEXACT);
    std::fesetround(FE_DOWNWARD);
#if defined(__GLIBC__)
    const int original_traps = feenableexcept(FE_INVALID | FE_DIVBYZERO);
#endif
    const int original_flags = std::fetestexcept(FE_ALL_EXCEPT);
    assert(!fort_runtime::numerical_environment_supported());
    try {
        fort_runtime::HostFloatingEnvironment state;
        assert(state.valid());
        assert(std::fetestexcept(FE_ALL_EXCEPT) == 0);
#if defined(__GLIBC__)
        assert(fegetexcept() == 0);
#endif
        // CUDA initialization and decision arithmetic are foreign to the
        // numerical source. Neither their flags nor their mode changes escape.
        std::feraiseexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW);
        std::fesetround(FE_UPWARD);
        { fort_runtime::HostFloatingEnvironment nested; assert(nested.valid()); }
        throw 1;
    } catch (int) {}
    assert(std::fegetround() == FE_DOWNWARD);
    assert(std::fetestexcept(FE_ALL_EXCEPT) == original_flags);
#if defined(__GLIBC__)
    assert(fegetexcept() == (original_traps | FE_INVALID | FE_DIVBYZERO));
    fedisableexcept(FE_ALL_EXCEPT);
#endif
    std::fesetround(FE_TONEAREST);
#if defined(__GLIBC__)
    assert(fort_runtime::numerical_environment_supported());
#endif
}
