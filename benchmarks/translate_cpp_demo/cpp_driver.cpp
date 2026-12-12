#include <cinttypes>
#include <cstdio>
#include "geometry_engine.cpp"

int main() {
    uint64_t checksum = geom::run_geometry_demo();
    std::printf("GEOMETRY_CHECKSUM 0x%016" PRIx64 "\n", checksum);
    return 0;
}
