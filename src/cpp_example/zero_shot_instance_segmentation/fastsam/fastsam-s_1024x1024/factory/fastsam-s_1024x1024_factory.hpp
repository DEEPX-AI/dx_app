/**
 * @file fastsam-s_1024x1024_factory.hpp
 * @brief Fastsam_s Abstract Factory implementation
 */

#ifndef FASTSAM_S_1024X1024_FACTORY_HPP
#define FASTSAM_S_1024X1024_FACTORY_HPP

#include "common/base/i_factory.hpp"
#include "common/processors/letterbox_preprocessor.hpp"
#include "common/processors/segmentation_postprocessor.hpp"
#include "common/visualizers/segmentation_visualizer.hpp"
#include "common/config/model_config.hpp"

#include <string>
#include <utility>

namespace dxapp {
namespace v_fastsam_s_1024x1024 {

class FastsamFactory : public IInstanceSegmentationFactory {
public:

    FastsamFactory(float score_threshold = 0.4f,
                      float nms_threshold = 0.9f)
        : score_threshold_(score_threshold),
          nms_threshold_(nms_threshold) {}

    PreprocessorPtr createPreprocessor(int input_width, int input_height) override {
        return std::make_unique<DetectionPreprocessor>(input_width, input_height);
    }

    PostprocessorPtr<InstanceSegmentationResult> createPostprocessor(
        int input_width, int input_height, bool is_ort_configured = false) override {
        return std::make_unique<YOLOv8SegPostprocessor>(
            input_width, input_height,
            score_threshold_, nms_threshold_,
            is_ort_configured,
            1, class_names_, fastsam_mask_refinement_, true  // FastSAM: class-agnostic (1 class)
        );
    }

    VisualizerPtr<InstanceSegmentationResult> createVisualizer() override {
        return std::make_unique<InstanceSegmentationVisualizer>(false, true, true);  // No boxes for FastSAM
    }

    void loadConfig(const dxapp::ModelConfig& config) override {
        score_threshold_ = config.get<float>("score_threshold", score_threshold_);
        const auto configured_names = config.get_string_list("class_names");
        if (!configured_names.empty()) class_names_ = configured_names;
        nms_threshold_ = config.get<float>("nms_threshold", nms_threshold_);
        fastsam_mask_refinement_ = config.get<bool>("fastsam_mask_refinement", fastsam_mask_refinement_);
    }

    std::string getModelName() const override {
        return "fastsam-s_1024x1024";
    }
    std::string getTaskType() const override { return "instance_segmentation"; }

private:
    float score_threshold_;
    float nms_threshold_;
    std::vector<std::string> class_names_{"segment"};
    bool fastsam_mask_refinement_{true};
};

}  // namespace v_fastsam_s_1024x1024
}  // namespace dxapp

#endif  // FASTSAM_S_1024X1024_FACTORY_HPP
