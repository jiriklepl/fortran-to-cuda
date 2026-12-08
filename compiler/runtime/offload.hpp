// Exact integer arithmetic for the bounds of sections in generated entries.
#ifndef FORT_RUNTIME_OFFLOAD_HPP
#define FORT_RUNTIME_OFFLOAD_HPP
#include <initializer_list>
#include <limits>
#include <type_traits>
#if !defined(__SIZEOF_INT128__)
#error "the runtime needs a compiler with __int128"
#endif

namespace generated_kernels::offload {
// Exact integer arithmetic for the bounds of sections. Their terms are sizes, lower bounds and loop limits of
// the source; sums and products of them are taken twice as wide as the terms, and one that leaves that
// width, or a division by zero, makes the value invalid. An entry computes a few hundred such bounds
// before every launch, which is what this is fast for.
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
inline long long index(Wide value, bool &valid) noexcept { return value.index(valid); }
inline Wide quotient(Wide a, Wide b) noexcept { return Wide::quotient(a, b); }
inline Wide least(std::initializer_list<Wide> values) noexcept { return Wide::least(values); }
inline Wide greatest(std::initializer_list<Wide> values) noexcept { return Wide::greatest(values); }
} // namespace generated_kernels::offload
#endif
