#include <cstdio>
#define CUDA_CALLABLE
#include "numeric.hpp"
int main() {
    using namespace generated_kernels::numeric;
    int i, p;
    while (std::scanf("%d %d", &i, &p) == 2) {
        std::printf("%d %d %d %d %d %d %d %d\n", btest(i, p) ? 1 : 0, ibset(i, p), ibclr(i, p), ishft(i, p),
                    iand(i, p), ior(i, p), ieor(i, p), complement(i));
    }
    const float x = 3e20f;
    const double y = 3e300;
    std::printf("%.9e %.17e\n", ::hypotf(x, 4 * x / 3), ::hypot(y, 4 * y / 3));
}
