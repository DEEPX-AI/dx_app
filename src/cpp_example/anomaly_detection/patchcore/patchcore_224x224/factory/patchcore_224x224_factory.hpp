/**
 * @file patchcore_224x224_factory.hpp
 * @brief PatchCore factory
 *
 * Hand-written, not carried over from a donor: no existing family in this tree
 * consumes this model's output, so there is no factory whose behaviour would be right.
 *
 * ONE network (the backbone) and one memory bank: every patch of the frame is scored
 * by its distance to the nearest patch of known-good images. The bank is built from
 * good images by scripts/build_patchcore_memory_bank.py and named by `memory_bank` in
 * config.json. See the postprocessor header. It shares the anomaly runner and
 * visualizer with EfficientAD, which keeps the render identical to the Python
 * example's.
 */

#ifndef PATCHCORE_224X224_FACTORY_HPP
#define PATCHCORE_224X224_FACTORY_HPP

#include "common/base/i_factory.hpp"
#include "common/processors/simple_resize_preprocessor.hpp"
#include "common/processors/patchcore_postprocessor.hpp"
#include "common/visualizers/anomaly_visualizer.hpp"
#include "common/config/model_config.hpp"

#include <string>
#include <utility>
#include <vector>

namespace dxapp {
namespace v_patchcore_224x224 {

class PatchcoreFactory : public IAnomalyDetectionFactory {
public:

    PatchcoreFactory() = default;

    PreprocessorPtr createPreprocessor(int input_width, int input_height) override {
        // The compile JSON's evaluation transform (q-lite-json/2_5_0/patchcore_224x224.json):
        // resize 256x256 + CenterCrop(224).
        auto pre = std::make_unique<SimpleResizePreprocessor>(input_width, input_height);
        pre->setCenterCrop(0, 256, 256, cv::INTER_LINEAR, /*pillow=*/false);
        return pre;
    }

    PostprocessorPtr<AnomalyResult> createPostprocessor(
        int input_width, int input_height) override {
        return std::make_unique<PatchCorePostprocessor>(
            input_width, input_height, memory_bank_, threshold_, threshold_margin_,
            "patchcore_224x224");
    }

    VisualizerPtr<AnomalyResult> createVisualizer() override {
        return std::make_unique<AnomalyVisualizer>();
    }

    std::string getModelName() const override {
        return "patchcore_224x224";
    }
    std::string getTaskType() const override { return "anomaly_detection"; }

    /// ModelConfig is a FLAT parser -- it skips nested objects -- so these keys are
    /// mirrored at the top level of config.json next to the nested `config` block the
    /// Python tree reads.
    void loadConfig(const dxapp::ModelConfig& config) override {
        memory_bank_ = config.get<std::string>("memory_bank", memory_bank_);
        threshold_ = config.get<float>("threshold", threshold_);
        threshold_margin_ = config.get<float>("threshold_margin", threshold_margin_);
    }

private:
    // Patch embeddings of known-good images, built on the NPU by
    // scripts/build_patchcore_memory_bank.py. One file, read by both trees.
    std::string memory_bank_{"sample/patchcore/patchcore_224x224.bin"};
    // 0: the bank's own threshold (its normal_max times threshold_margin_).
    float threshold_{0.0f};
    float threshold_margin_{PatchCorePostprocessor::kDefaultThresholdMargin};
};

}  // namespace v_patchcore_224x224
}  // namespace dxapp

#endif  // PATCHCORE_224X224_FACTORY_HPP
