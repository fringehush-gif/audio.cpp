#include "../../src/framework/codecs/fish_dac_decode_policy.h"

#include <stdexcept>

using namespace engine::codecs::detail;

int main() {
    int measurements = 0, reservations = 0;
    auto measure = [&] { ++measurements; return size_t{100}; };
    auto reserve = [&] { ++reservations; return true; };
    if (prepare_decode_workspace(99, measure, reserve) != DecodeWorkspace::OverBudget ||
        measurements != 1 || reservations != 0) return 1;
    if (prepare_decode_workspace(100, measure, reserve) != DecodeWorkspace::Ready ||
        measurements != 2 || reservations != 1) return 2;
    if (prepare_decode_workspace(std::nullopt, measure, reserve) != DecodeWorkspace::Ready ||
        measurements != 2 || reservations != 2) return 3;
    auto fail = [] { return false; };
    if (prepare_decode_workspace(101, measure, fail) != DecodeWorkspace::AllocationFailed) return 4;
    if (prepare_decode_workspace(std::nullopt, measure, fail) != DecodeWorkspace::AllocationFailed) return 5;
    try {
        prepare_decode_workspace(101, measure, []() -> bool { throw std::logic_error("other failure"); });
        return 6;
    } catch (const std::logic_error &) {
        return 0;
    }
}
