#include "engine/community_models/minimax_music3/condition_encoder.h"
#include "engine/community_models/minimax_music3/pipeline.h"
#include "test_assert.h"

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using engine::models::minimax_music3::detail::append_cropped_interleaved_audio;
using engine::models::minimax_music3::detail::project_frame_hiddens;

void require_vector_eq(
    const std::vector<float> & actual,
    const std::vector<float> & expected,
    const char * label) {
    engine::test::require_eq(actual.size(), expected.size(), std::string(label) + " size");
    for (size_t index = 0; index < actual.size(); ++index) {
        engine::test::require_eq(
            actual[index],
            expected[index],
            std::string(label) + "[" + std::to_string(index) + "]");
    }
}

void test_denoise_device_and_overlap_policy() {
    using namespace engine;
    using models::minimax_music3::detail::can_overlap_chunks;
    using models::minimax_music3::detail::denoise_backend_config;
    const models::minimax_music3::MiniMaxMusic3Config music;
    const auto crop = models::minimax_music3::detail::chunk_geometry(music, music.chunk_hop_frames);
    test::require(crop.overlap == 172 && crop.left == 86 && crop.right == 259,
                  "split-device overlap must keep exactly 344 latents per interior chunk");
    core::BackendConfig config;
    config.type = core::BackendType::Cuda;
    config.device = 1;
    config.threads = 4;
    config.impl = "test";
    const auto secondary = denoise_backend_config(config, 0);
    test::require(config.device == 1 && secondary.device == 0 && secondary.type == config.type &&
                  secondary.threads == config.threads && secondary.impl == config.impl,
                  "placement must only change the secondary device");
    const auto rejected = [&](int device) {
        try {
            (void)denoise_backend_config(config, device);
            return false;
        } catch (const std::runtime_error &) {
            return true;
        }
    };
    test::require(rejected(-1) && rejected(1), "invalid or identical secondary device accepted");
    config.type = core::BackendType::Cpu;
    test::require(rejected(0), "non-CUDA placement accepted");
    test::require(can_overlap_chunks(false, 600, 0) && !can_overlap_chunks(false, 601, 0),
                  "same-device overlap cutoff changed");
    test::require(can_overlap_chunks(true, 4500, 0), "split devices should overlap a long take");
    test::require(!can_overlap_chunks(true, 4500, 150) && !can_overlap_chunks(false, 600, 150),
                  "custom hop must retain sequential execution");
}

void test_projects_an_offset_frame_window_without_repacking() {
    const std::vector<float> all_frames{
        0.0F, 0.0F, 0.0F,
        4.0F, 4.0F, 4.0F,
        10.0F, 20.0F, 30.0F,
        14.0F, 24.0F, 34.0F,
        100.0F, 200.0F, 300.0F,
        104.0F, 204.0F, 304.0F,
    };
    const std::vector<float> layer_weights{0.25F, 0.75F};
    const float * window = all_frames.data() + 6;

    const auto projected = project_frame_hiddens(
        window,
        12,
        2,
        2,
        3,
        layer_weights);

    require_vector_eq(projected, {13.0F, 103.0F, 23.0F, 203.0F, 33.0F, 303.0F}, "projected");
}

void test_projection_rejects_a_truncated_window() {
    const std::vector<float> values(11, 0.0F);
    bool rejected = false;
    try {
        (void)project_frame_hiddens(values.data(), values.size(), 2, 2, 3, {0.25F, 0.75F});
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    engine::test::require(rejected, "truncated frame-hidden window was accepted");
}

void test_appends_only_the_uncropped_stereo_frames() {
    engine::runtime::AudioBuffer destination{44100, 2, {-1.0F, -10.0F}};
    const engine::runtime::AudioBuffer chunk{
        44100,
        2,
        {1.0F, 10.0F, 2.0F, 20.0F, 3.0F, 30.0F, 4.0F, 40.0F},
    };

    append_cropped_interleaved_audio(destination, chunk, 1, 1);

    require_vector_eq(
        destination.samples,
        {-1.0F, -10.0F, 2.0F, 20.0F, 3.0F, 30.0F},
        "cropped append");
}

void test_append_rejects_mismatched_output_format() {
    engine::runtime::AudioBuffer destination{48000, 2, {}};
    const engine::runtime::AudioBuffer chunk{44100, 2, {1.0F, 2.0F}};
    bool rejected = false;
    try {
        append_cropped_interleaved_audio(destination, chunk, 0, 0);
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    engine::test::require(rejected, "mismatched chunk format was accepted");
}

}  // namespace

int main() {
    try {
        test_denoise_device_and_overlap_policy();
        test_projects_an_offset_frame_window_without_repacking();
        test_projection_rejects_a_truncated_window();
        test_appends_only_the_uncropped_stereo_frames();
        test_append_rejects_mismatched_output_format();
        std::cout << "minimax_music3_pipeline_buffers_test: ok\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "minimax_music3_pipeline_buffers_test: " << error.what() << '\n';
        return 1;
    }
}
