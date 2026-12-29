/**
 * @file simple_resize_preprocessor.hpp
 * @brief Simple resize preprocessor (no letterbox, no aspect ratio preservation)
 * 
 * Used by SSD, BiseNet, FastDepth, and other models that expect direct resize.
 */

#ifndef SIMPLE_RESIZE_PREPROCESSOR_HPP
#define SIMPLE_RESIZE_PREPROCESSOR_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "common/base/i_processor.hpp"
#include "common/utility/pil_resample.hpp"

namespace dxapp {

/**
 * @brief Preprocessor that directly resizes input without letterbox padding.
 * Sets pad_x=0, pad_y=0 to indicate simple resize mode.
 *
 * Optional mean subtraction (e.g. RetinaFace BGR mean=[104,117,123]):
 *   pass mean={104,117,123}, output_float=true, color_conversion=-1 (keep BGR).
 */
class SimpleResizePreprocessor : public IPreprocessor {
public:
    SimpleResizePreprocessor(int input_width = 300, int input_height = 300,
                             int color_conversion = cv::COLOR_BGR2RGB,
                             bool store_source = false,
                             std::array<float, 3> mean = {0.f, 0.f, 0.f},
                             bool output_float = false,
                             bool normalize_float = false,
                             float mean_target = 0.f,
                             float mean_target_above = -1.f)
        : input_width_(input_width), input_height_(input_height),
          color_conversion_(color_conversion), store_source_(store_source),
          mean_(mean), output_float_(output_float), normalize_float_(normalize_float),
          mean_target_(mean_target), mean_target_above_(mean_target_above) {}

    void process(const cv::Mat& input, cv::Mat& output, PreprocessContext& ctx) override {
        ctx.original_width = input.cols;
        ctx.original_height = input.rows;
        ctx.input_width = input_width_;
        ctx.input_height = input_height_;
        ctx.scale_x = static_cast<float>(input_width_) / input.cols;
        ctx.scale_y = static_cast<float>(input_height_) / input.rows;
        ctx.scale = std::min(ctx.scale_x, ctx.scale_y);
        ctx.pad_x = 0;
        ctx.pad_y = 0;

        // Convert color space (pass -1 to skip conversion and keep BGR)
        cv::Mat converted;
        if (color_conversion_ >= 0) {
            cv::cvtColor(input, converted, color_conversion_);
        } else {
            converted = input;
        }

        // Direct resize (no letterbox), or the model's resize + centre crop
        cv::Mat resized;
        if (crop_short_ > 0 || (crop_resize_w_ > 0 && crop_resize_h_ > 0)) {
            resized = resizeCenterCrop(converted, ctx);
        } else {
            cv::resize(converted, resized, cv::Size(input_width_, input_height_),
                       0, 0, cv::INTER_LINEAR);
        }

        // Optional illumination gain, mirroring the Python preprocessor's
        // `mean_target` / `mean_target_above`. A per-channel gain that moves the
        // resized frame's own channel means onto `mean_target_`, applied ONLY when the
        // frame is brighter than `mean_target_above_` (negative = never).
        //
        // MEASURED on ppmatting-hrnet-w48-composition with target 110 / above 195:
        // sample_person_a1.jpg (frame mean 209, white shirt on a white studio wall)
        // went from 41.6% to 56.0% foreground inside the detector's person box, with
        // the head band's share of EXACT zeros dropping 92.4% -> 59.4% -- the face and
        // hands were missing entirely before. The five other measured subjects (frame
        // means 84-182) fall below the gate and pass through bit-identically; without
        // the gate they measurably degrade, which is why it is not unconditional.
        if (mean_target_ > 0.f) {
            const cv::Scalar channel_mean = cv::mean(resized);
            const int channels = resized.channels();
            double overall = 0.0;
            for (int c = 0; c < channels; ++c) overall += channel_mean[c];
            overall /= std::max(1, channels);
            if (mean_target_above_ < 0.f || overall > mean_target_above_) {
                std::vector<cv::Mat> planes;
                cv::split(resized, planes);
                for (int c = 0; c < channels; ++c) {
                    const double m = std::max(channel_mean[c], 1e-6);
                    planes[static_cast<std::size_t>(c)].convertTo(
                        planes[static_cast<std::size_t>(c)], planes[0].type(),
                        static_cast<double>(mean_target_) / m, 0.0);
                }
                cv::merge(planes, resized);
            }
        }

        // Store resized image for postprocessors that need it (e.g., Zero-DCE)
        if (store_source_) {
            ctx.source_image = resized.clone();
        }

        if (norm_enabled_) {
            // Element by element, (v - mean) / std in float, as numpy does: cv::divide
            // by a scalar multiplies by its reciprocal, and that 1-ulp difference
            // was enough to move metaclip's embedding (cos 0.988 to the Python one).
            const int h = resized.rows, w = resized.cols;
            const std::size_t plane = static_cast<std::size_t>(h) * w;
            output.create(norm_nchw_ ? 1 : h, norm_nchw_ ? static_cast<int>(3 * plane) : w,
                          norm_nchw_ ? CV_32F : CV_32FC3);
            float* dst = output.ptr<float>();
            for (int y = 0; y < h; ++y) {
                const auto* row = resized.ptr<cv::Vec3b>(y);
                for (int x = 0; x < w; ++x) {
                    for (int c = 0; c < 3; ++c) {
                        const float v = (static_cast<float>(row[x][c]) - norm_mean_[c]) / norm_std_[c];
                        const std::size_t i = static_cast<std::size_t>(y) * w + x;
                        if (norm_nchw_) dst[c * plane + i] = v;
                        else dst[i * 3 + c] = v;
                    }
                }
            }
            return;
        }

        // Optional float32 output with mean subtraction
        if (output_float_) {
            resized.convertTo(output, CV_32FC3);
            if (normalize_float_) {
                output /= 255.0f;
            }
            if (mean_[0] != 0.f || mean_[1] != 0.f || mean_[2] != 0.f) {
                output -= cv::Scalar(mean_[0], mean_[1], mean_[2]);
            }
        } else {
            output = resized;
        }
    }

    /// The model's evaluation resize then a centre crop to the input size -- what
    /// the ModelZoo compile JSON calibrated with (default_loader.preprocessings).
    /// short_side > 0: shorter side to short_side keeping the aspect
    /// (torchvision Resize(int)); else resize_w x resize_h. interpolation:
    /// cv::INTER_LINEAR or cv::INTER_CUBIC. Not called: the plain stretch.
    /// Python's `mean=` / `std=` kwargs: the output is float32 (pixel - mean) / std
    /// on the RAW 0-255 resized pixels (after the colour conversion), CHW when `nchw`
    /// (Python's default, nhwc=False) else HWC. A CHW output is a 1 x (C*H*W) Mat so
    /// the runners hand its bytes to the engine as they are.
    void setMeanStd(const std::array<float, 3>& mean, const std::array<float, 3>& stdv, bool nchw) {
        norm_mean_ = mean;
        norm_std_ = stdv;
        norm_nchw_ = nchw;
        norm_enabled_ = true;
    }

    /// The model's evaluation resize, then a centre crop to the input size --
    /// the compile JSON's default_loader. `pillow` selects Pillow's
    /// antialiased resampler (pil_resample.hpp), which is what torchvision's
    /// Resize runs ({resize: {mode: torchvision}}); false keeps OpenCV
    /// (the JSON's plain {resize: {width, height}} and pycls' short-side
    /// resize). `interpolation` is cv::INTER_LINEAR or cv::INTER_CUBIC.
    void setCenterCrop(int short_side, int resize_w, int resize_h, int interpolation,
                       bool pillow = false) {
        crop_short_ = short_side;
        crop_resize_w_ = resize_w;
        crop_resize_h_ = resize_h;
        crop_interp_ = interpolation;
        crop_pillow_ = pillow;
    }

    int getInputWidth() const override { return input_width_; }
    int getInputHeight() const override { return input_height_; }
    int getColorConversion() const override { return color_conversion_; }

private:
    /// When margins are cut away, ctx.view_* gets the rectangle of the original
    /// image that is left.
    cv::Mat resizeCenterCrop(const cv::Mat& img, PreprocessContext& ctx) const {
        int nw = crop_resize_w_, nh = crop_resize_h_;
        if (crop_short_ > 0) {
            if (img.cols <= img.rows) {
                nw = crop_short_;
                nh = static_cast<int>(static_cast<double>(crop_short_) * img.rows / img.cols);
            } else {
                nh = crop_short_;
                nw = static_cast<int>(static_cast<double>(crop_short_) * img.cols / img.rows);
            }
        }
        cv::Mat resized;
        if (crop_pillow_) {
            const cv::Mat src = img.isContinuous() ? img : img.clone();
            const auto bytes = pil_resample::resize(
                src.data, src.cols, src.rows, src.channels(), src.step, nw, nh,
                crop_interp_ == cv::INTER_CUBIC ? pil_resample::Filter::kBicubic
                                                : pil_resample::Filter::kBilinear);
            resized = cv::Mat(nh, nw, src.type(), const_cast<uint8_t*>(bytes.data())).clone();
        } else {
            cv::resize(img, resized, cv::Size(nw, nh), 0, 0, crop_interp_);
        }
        if (nw < input_width_ || nh < input_height_) {
            cv::Mat out;
            cv::resize(resized, out, cv::Size(input_width_, input_height_), 0, 0, crop_interp_);
            return out;
        }
        // Python's round(), half to even (torchvision CenterCrop): lround went
        // the other way on every odd margin and moved the crop a pixel.
        const int top = static_cast<int>(std::nearbyint((nh - input_height_) / 2.0));
        const int left = static_cast<int>(std::nearbyint((nw - input_width_) / 2.0));
        if (nw > input_width_ || nh > input_height_) {
            ctx.view_x = static_cast<float>(static_cast<double>(left) * img.cols / nw);
            ctx.view_y = static_cast<float>(static_cast<double>(top) * img.rows / nh);
            ctx.view_w = static_cast<float>(static_cast<double>(input_width_) * img.cols / nw);
            ctx.view_h = static_cast<float>(static_cast<double>(input_height_) * img.rows / nh);
        }
        return resized(cv::Rect(left, top, input_width_, input_height_)).clone();
    }

    bool norm_enabled_{false};
    bool norm_nchw_{true};
    std::array<float, 3> norm_mean_{{0.f, 0.f, 0.f}};
    std::array<float, 3> norm_std_{{1.f, 1.f, 1.f}};
    int crop_short_{0};
    int crop_resize_w_{0};
    int crop_resize_h_{0};
    int crop_interp_{cv::INTER_LINEAR};
    bool crop_pillow_{false};
    int input_width_;
    int input_height_;
    int color_conversion_;
    bool store_source_;
    std::array<float, 3> mean_;
    bool output_float_;
    bool normalize_float_;
    float mean_target_{0.f};
    float mean_target_above_{-1.f};
};

}  // namespace dxapp

#endif  // SIMPLE_RESIZE_PREPROCESSOR_HPP
