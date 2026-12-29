#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

namespace engine::codecs::detail {

constexpr int64_t kRecoveryWindow = 32;

enum class DecodeWorkspace { Ready, OverBudget, AllocationFailed };

// Measurement plans the graph without allocating it. The reservation still
// has to succeed: free memory may change between the query and allocation.
template <class Measure, class Reserve>
DecodeWorkspace prepare_decode_workspace(std::optional<size_t> available, Measure measure, Reserve reserve) {
    if (available && measure() > *available) {
        return DecodeWorkspace::OverBudget;
    }
    return reserve() ? DecodeWorkspace::Ready : DecodeWorkspace::AllocationFailed;
}

}  // namespace engine::codecs::detail
