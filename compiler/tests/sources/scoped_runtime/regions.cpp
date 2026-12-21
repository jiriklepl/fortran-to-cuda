
#include "scoped_regions.hpp"
#include <iostream>
using namespace fort_scoped::coherence;
Region read_region(size_t rank) {
    size_t count; std::cin >> count;
    Region result;
    for (size_t i=0; i<count; ++i) {
        Box box; box.lo.resize(rank); box.hi.resize(rank);
        for (auto &value : box.lo) std::cin >> value;
        for (auto &value : box.hi) std::cin >> value;
        result.push_back(std::move(box));
    }
    return result;
}
int main() {
    size_t operation, rank, checks;
    std::cin >> operation >> rank >> checks;
    auto first = read_region(rank), second = read_region(rank);
    Budget budget; budget.checks = checks;
    try {
        auto result = operation == 0 ? unite(std::move(first), second, budget)
                                    : difference(first, second, budget);
        auto repeated = result;
        coalesce(repeated);
        if (repeated.size() != result.size()) return 2;
        for (size_t i=0; i<result.size(); ++i)
            if (repeated[i].lo != result[i].lo || repeated[i].hi != result[i].hi) return 3;
        std::cout << "{\"fragmented\":false,\"checks\":" << budget.checks << ",\"boxes\":[";
        for (size_t i=0; i<result.size(); ++i) {
            if (i) std::cout << ',';
            std::cout << '[';
            for (size_t k=0; k<rank; ++k) { if (k) std::cout << ','; std::cout << result[i].lo[k]; }
            std::cout << ",";
            for (size_t k=0; k<rank; ++k) { if (k) std::cout << ','; std::cout << result[i].hi[k]; }
            std::cout << ']';
        }
        std::cout << "]}\n";
    } catch (const Fragmented &) {
        std::cout << "{\"fragmented\":true,\"checks\":" << budget.checks << "}\n";
    }
}
