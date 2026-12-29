/**
 * @file deeplabv3plus-resnet101_512x512_factory.hpp
 * @brief Deeplabv3Factory Abstract Factory implementation
 */

#ifndef DEEPLABV3PLUS_RESNET101_512X512_FACTORY_HPP
#define DEEPLABV3PLUS_RESNET101_512X512_FACTORY_HPP

#include "common/base/i_factory.hpp"
#include "common/processors/simple_resize_preprocessor.hpp"
#include "common/processors/segmentation_postprocessor.hpp"
#include "common/visualizers/segmentation_visualizer.hpp"
#include "common/config/model_config.hpp"

// Includes required by bodies spliced in from sibling variants.
#include "common/processors/letterbox_preprocessor.hpp"

#include <string>
#include <utility>

namespace dxapp {
namespace v_deeplabv3plus_resnet101_512x512 {

class Deeplabv3Factory : public ISegmentationFactory {
public:

    Deeplabv3Factory() = default;

    PreprocessorPtr createPreprocessor(int input_width, int input_height) override {
        // The compile JSON's evaluation transform (q-lite-json/2_5_0/deeplabv3plus-resnet101_512x512.json):
        // torchvision Resize(512, bilinear) + CenterCrop(512).
        auto pre = std::make_unique<SimpleResizePreprocessor>(input_width, input_height);
        pre->setCenterCrop(512, 0, 0, cv::INTER_LINEAR, /*pillow=*/true);
        return pre;
    }

    PostprocessorPtr<SegmentationResult> createPostprocessor(
        int input_width, int input_height) override {
        // default: deeplabv3-resnet101_512x512
        return std::make_unique<DeepLabv3Postprocessor>(input_width, input_height);
    }

    VisualizerPtr<SegmentationResult> createVisualizer() override {
        return std::make_unique<SemanticSegmentationVisualizer>();
    }

    std::string getModelName() const override {
        return "deeplabv3plus-resnet101_512x512";
    }
    std::string getTaskType() const override { return "semantic_segmentation"; }

private:
};

}  // namespace v_deeplabv3plus_resnet101_512x512
}  // namespace dxapp

#endif  // DEEPLABV3PLUS_RESNET101_512X512_FACTORY_HPP
