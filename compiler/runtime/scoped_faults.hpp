#pragma once
#include <cstdlib>

namespace fort_scoped {
#if defined(FORT_SCOPE_CPU_TEST) || defined(FORT_SCOPE_TEST_FAULTS)
inline const char *injected(const char *name) noexcept { return std::getenv(name); }
#else
inline constexpr const char *injected(const char *) noexcept { return nullptr; }
#endif
}
