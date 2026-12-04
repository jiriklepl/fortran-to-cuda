// Checked section-index arithmetic and placement trace lines of generated entries.
#ifndef FORT_RUNTIME_OFFLOAD_HPP
#define FORT_RUNTIME_OFFLOAD_HPP
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <algorithm>
#include <limits>
#include <type_traits>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace generated_kernels::offload {
inline int thread_id() {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

inline bool mul(std::size_t a, std::size_t b, std::size_t &result) {
    if (b && a > std::numeric_limits<std::size_t>::max() / b) return false;
    result = a * b; return true;
}
inline bool add(std::size_t a, std::size_t b, std::size_t &result) {
    if (a > std::numeric_limits<std::size_t>::max() - b) return false;
    result = a + b; return true;
}

// Total default-INTEGER arithmetic for the side-effect-free decision slice.
inline int query_integer(long long value, bool &valid) {
    if (value < std::numeric_limits<int>::min() || value > std::numeric_limits<int>::max()) {
        valid = false; return 0;
    }
    return static_cast<int>(value);
}
inline int query_size(std::size_t value, bool &valid) {
    if (value > static_cast<std::size_t>(std::numeric_limits<int>::max())) { valid=false; return 0; }
    return static_cast<int>(value);
}
inline int query_divide(int a, int b, bool &valid) {
    if (!b) { valid=false; return 0; }
    return query_integer(static_cast<long long>(a)/b, valid);
}
inline int query_load(const int *array, std::initializer_list<std::size_t> dimensions,
                      std::initializer_list<int> indices, bool &valid) {
    if (!valid) return 0;
    if (!array || dimensions.size()!=indices.size()) { valid=false; return 0; }
    std::size_t offset=0, pitch=1;
    auto index=indices.begin();
    for (const auto extent:dimensions) {
        const int coordinate=*index++;
        std::size_t term=0;
        if (coordinate<1 || static_cast<std::size_t>(coordinate)>extent ||
            !mul(pitch,static_cast<std::size_t>(coordinate-1),term) || !add(offset,term,offset) ||
            !mul(pitch,extent,pitch)) { valid=false; return 0; }
    }
    return array[offset];
}
// Exact integer arithmetic for the bounds of sections. Their terms are sizes, lower bounds and loop limits of
// the source; sums and products of them are taken twice as wide as the terms, and one that leaves that
// width, or a division by zero, makes the value invalid. An entry computes a few hundred such bounds
// before every launch, which is what this is fast for.
#if defined(__SIZEOF_INT128__)
class Wide {
    __int128 value_ = 0;
    bool valid_ = true;
    constexpr Wide(__int128 value, bool valid) noexcept : value_(value), valid_(valid) {}
public:
    template<class T, class = std::enable_if_t<std::is_integral_v<T>>>
    constexpr Wide(T value) noexcept : value_(value) {}
    friend Wide operator+(Wide a, Wide b) noexcept {
        __int128 result = 0;
        const bool valid = !__builtin_add_overflow(a.value_, b.value_, &result) && a.valid_ && b.valid_;
        return {result, valid};
    }
    friend Wide operator-(Wide a, Wide b) noexcept {
        __int128 result = 0;
        const bool valid = !__builtin_sub_overflow(a.value_, b.value_, &result) && a.valid_ && b.valid_;
        return {result, valid};
    }
    friend Wide operator*(Wide a, Wide b) noexcept {
        __int128 result = 0;
        const bool valid = !__builtin_mul_overflow(a.value_, b.value_, &result) && a.valid_ && b.valid_;
        return {result, valid};
    }
    Wide operator-() const noexcept { return Wide(0) - *this; }
    Wide operator+() const noexcept { return *this; }
    // The quotient without its fraction, as Fortran divides integers.
    static Wide quotient(Wide a, Wide b) noexcept {
        __int128 result = 0;
        if (!a.valid_ || !b.valid_ || b.value_ == 0 || __builtin_sub_overflow(static_cast<__int128>(0), a.value_, &result)
            || __builtin_sub_overflow(static_cast<__int128>(0), b.value_, &result)) return {0, false};
        return {a.value_ / b.value_, true};
    }
    static Wide least(std::initializer_list<Wide> values) noexcept {
        auto item = values.begin();
        Wide result = *item++;
        for (; item != values.end(); ++item)
            result = {item->value_ < result.value_ ? item->value_ : result.value_, result.valid_ && item->valid_};
        return result;
    }
    static Wide greatest(std::initializer_list<Wide> values) noexcept {
        auto item = values.begin();
        Wide result = *item++;
        for (; item != values.end(); ++item)
            result = {item->value_ > result.value_ ? item->value_ : result.value_, result.valid_ && item->valid_};
        return result;
    }
    long long index(bool &valid) const noexcept {
        if (!valid_ || value_ < std::numeric_limits<long long>::min() || value_ > std::numeric_limits<long long>::max()) {
            valid = false; return 0;
        }
        return static_cast<long long>(value_);
    }
};
#else
// Without a 128-bit integer: the extended floating-point type, which holds every 64-bit integer.
class Wide {
    long double value_ = 0;
public:
    template<class T, class = std::enable_if_t<std::is_integral_v<T>>>
    constexpr Wide(T value) noexcept : value_(static_cast<long double>(value)) {}
    explicit Wide(long double value) noexcept : value_(value) {}
    friend Wide operator+(Wide a, Wide b) noexcept { return Wide(a.value_ + b.value_); }
    friend Wide operator-(Wide a, Wide b) noexcept { return Wide(a.value_ - b.value_); }
    friend Wide operator*(Wide a, Wide b) noexcept { return Wide(a.value_ * b.value_); }
    Wide operator-() const noexcept { return Wide(-value_); }
    Wide operator+() const noexcept { return *this; }
    static Wide quotient(Wide a, Wide b) noexcept { return Wide(std::trunc(a.value_ / b.value_)); }
    static Wide least(std::initializer_list<Wide> values) noexcept {
        auto item = values.begin();
        long double result = (item++)->value_;
        for (; item != values.end(); ++item) result = std::min(result, item->value_);
        return Wide(result);
    }
    static Wide greatest(std::initializer_list<Wide> values) noexcept {
        auto item = values.begin();
        long double result = (item++)->value_;
        for (; item != values.end(); ++item) result = std::max(result, item->value_);
        return Wide(result);
    }
    long long index(bool &valid) const noexcept;
};
#endif
inline long long index(long double value, bool &valid) {
    if (!std::isfinite(value) || value < static_cast<long double>(std::numeric_limits<long long>::min()) ||
        value > static_cast<long double>(std::numeric_limits<long long>::max())) {
        valid = false; return 0;
    }
    // A low-precision long double can round LLONG_MAX up to 2^63. Exclude
    // that endpoint before conversion, which would otherwise be undefined.
    if constexpr (std::numeric_limits<long double>::digits < std::numeric_limits<long long>::digits) {
        if (value >= -static_cast<long double>(std::numeric_limits<long long>::min())) {
            valid = false; return 0;
        }
    }
    // Conversion already truncates. Its round trip checks integrality without
    // a separate trunc operation. Keep finite/range rejection before the cast:
    // rejected NaNs and just-out-of-range fractions must not gain exceptions.
    const auto result = static_cast<long long>(value);
    if (static_cast<long double>(result) != value) { valid = false; return 0; }
    return result;
}
#if !defined(__SIZEOF_INT128__)
inline long long Wide::index(bool &valid) const noexcept { return generated_kernels::offload::index(value_, valid); }
#endif
inline long long index(Wide value, bool &valid) noexcept { return value.index(valid); }
inline Wide quotient(Wide a, Wide b) noexcept { return Wide::quotient(a, b); }
inline Wide least(std::initializer_list<Wide> values) noexcept { return Wide::least(values); }
inline Wide greatest(std::initializer_list<Wide> values) noexcept { return Wide::greatest(values); }
// Whether every checked operation of a section's bounds stayed in range.
struct Data {
    bool valid = true;
};
inline void decision_trace_single(const char *entry, const char *mode, std::size_t gpu_units, std::size_t cpu_units,
                           const char *unit_kind = "regions") {
    const char *enabled = std::getenv("FORT_OFFLOAD_TRACE");
    if (enabled && std::strcmp(enabled, "0"))
        std::fprintf(stderr, "FORT_OFFLOAD entry=%s mode=%s gpu_units=%zu cpu_units=%zu unit_kind=%s\n", entry, mode, gpu_units, cpu_units, unit_kind);
}
inline void decision_trace(const char *entry, const char *mode, std::size_t gpu_units, std::size_t cpu_units,
                           const char *unit_kind = "regions") {
    if (thread_id() == 0) decision_trace_single(entry, mode, gpu_units, cpu_units, unit_kind);
}
} // namespace generated_kernels::offload
#endif
