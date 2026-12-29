/**
 * @file efficientad_postprocessor.hpp
 * @brief EfficientAD's published anomaly map, from all three of its networks
 *
 * MEASURED on DX-RT 3.5.0, the EfficientAD-M triple at 256x256:
 *
 *     efficientad-m-teacher_256x256      out teacher_features     [1, 384, 56, 56]
 *     efficientad-m-student_256x256      out student_features     [1, 768, 56, 56]
 *     efficientad-m-autoencoder_256x256  out autoencoder_features [1, 384, 56, 56]
 *
 * 768 = 384 + 384. The student predicts the TEACHER with its first half and the
 * AUTOENCODER with its second, and EfficientAD scores the two disagreements:
 *
 *     st = mean((teacher     - student[:384])^2, axis=C)
 *     ae = mean((autoencoder - student[384:])^2, axis=C)
 *     anomaly = 0.5*norm(st) + 0.5*norm(ae)
 *
 * This is why a one-network example could not be right: the magnitude of a single
 * feature map is not a disagreement, and a disagreement is the entire method.
 *
 * Two modes, chosen by the calibration file and the models.
 *
 * Calibrated (`calibration` names a file written by scripts/calibrate_efficientad.py,
 * and the models give the map size it records) is the reference implementation's
 * scoring, nelson1425/EfficientAD predict() and test():
 *
 *     st = 0.1 * (st - q_st_start) / (q_st_end - q_st_start)
 *     ae = 0.1 * (ae - q_ae_start) / (q_ae_end - q_ae_start)
 *     anomaly = 0.5*st + 0.5*ae
 *
 * The quantiles are the 90 % and 99.5 % points of each branch over known-good images,
 * measured on the NPU. `score` is the largest cell of that map, `threshold` the
 * highest score a good image reached at calibration (normal_max) times
 * threshold_margin, and the heat map is on a fixed scale with the threshold
 * mid-scale, as PatchCore's is. The 56x56 map of the unpadded networks is zero-padded
 * back to the 64x64 grid before it is laid on the image, as upstream does.
 *
 * Uncalibrated (no file, or models it was not measured on) cannot give a comparable
 * number: each branch is normalised against its own frame and `threshold` is 0. This
 * is what the Model Zoo's files give: their student and autoencoder are untrained and
 * their map is 64x64, so the shipped calibration (the DEEPX-trained files, 56x56)
 * does not apply, and the first frame says so and names
 * `./setup_sample_models.sh --efficientad-trained`.
 *
 * Teacher and autoencoder are both (1, 384, H, W), so nothing in the data
 * distinguishes them. Which output is which is therefore DECLARED: the factory passes
 * the roles in arrival order, because `-m` names the primary network and the
 * companions follow it. Absent roles the class falls back to shape order -- the
 * 768-channel map is the student, the remaining two are teacher then autoencoder as
 * they arrive.
 *
 * Mirrors src/python_example/common/processors/efficientad_postprocessor.py, whose
 * unit tests pin this behaviour, and is cross-checked against it numerically.
 */

#ifndef EFFICIENTAD_POSTPROCESSOR_HPP
#define EFFICIENTAD_POSTPROCESSOR_HPP

#include <dxrt/dxrt_api.h>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <iostream>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "common/base/i_processor.hpp"
#include "common/config/model_config.hpp"
#include "common/processors/anomaly_map_utils.hpp"
#include "common/processors/gallery_retrieval_postprocessor.hpp"
#include "common/processors/postprocess_utils.hpp"

namespace dxapp {

/// What scripts/calibrate_efficientad.py measured on known-good images.
struct EfficientADCalibration {
    double q_st_start{0.0}, q_st_end{0.0}, q_ae_start{0.0}, q_ae_end{0.0};
    double normal_max{0.0};
    int map_width{0}, map_height{0};   ///< the map the calibrated models give; 0: not recorded
    std::string name;    ///< file name, for messages
    std::string error;   ///< empty when loaded
    bool loaded() const { return error.empty(); }
};

/// Read a calibration file. Its numbers are top-level keys, which is all the flat
/// ModelConfig parser reads. Python: read_efficientad_calibration.
inline EfficientADCalibration loadEfficientADCalibration(const std::string& path) {
    EfficientADCalibration cal;
    const std::size_t slash = path.find_last_of("/\\");
    cal.name = (slash == std::string::npos) ? path : path.substr(slash + 1);
    const std::string resolved = gallery_detail::resolveGalleryFile(path);
    std::ifstream fh(resolved);
    if (!fh.is_open()) { cal.error = "calibration not found: " + path; return cal; }
    const std::string text((std::istreambuf_iterator<char>(fh)),
                           std::istreambuf_iterator<char>());
    const ModelConfig doc(text, ConfigSource::kText);
    if (doc.get<std::string>("format", "") != "dxapp-efficientad-calibration-1") {
        cal.error = "'" + cal.name + "' is not an EfficientAD calibration file "
                    "(format \"dxapp-efficientad-calibration-1\")";
        return cal;
    }
    const double missing = std::numeric_limits<double>::quiet_NaN();
    cal.q_st_start = doc.get<double>("q_st_start", missing);
    cal.q_st_end = doc.get<double>("q_st_end", missing);
    cal.q_ae_start = doc.get<double>("q_ae_start", missing);
    cal.q_ae_end = doc.get<double>("q_ae_end", missing);
    cal.normal_max = doc.get<double>("normal_max", missing);
    cal.map_width = doc.get<int>("map_width", 0);
    cal.map_height = doc.get<int>("map_height", 0);
    if (!std::isfinite(cal.q_st_start) || !std::isfinite(cal.q_st_end)
            || !std::isfinite(cal.q_ae_start) || !std::isfinite(cal.q_ae_end)
            || !std::isfinite(cal.normal_max)) {
        cal.error = "calibration '" + cal.name + "' lacks one of q_st_start, q_st_end, "
                    "q_ae_start, q_ae_end, normal_max";
    } else if (!(cal.q_st_end > cal.q_st_start) || !(cal.q_ae_end > cal.q_ae_start)) {
        cal.error = "calibration '" + cal.name + "': each q_*_end must be above its "
                    "q_*_start";
    } else if (!(cal.normal_max > 0.0)) {
        cal.error = "calibration '" + cal.name + "': normal_max must be positive";
    }
    return cal;
}

class EfficientADPostprocessor : public IPostprocessor<AnomalyResult> {
public:
    /// Python: DEFAULT_THRESHOLD_MARGIN.
    static constexpr float kDefaultThresholdMargin = 1.1f;

    /**
     * @param calibration path of the calibration file; empty runs uncalibrated.
     * @param threshold   a fixed threshold; 0 takes normal_max * threshold_margin.
     */
    EfficientADPostprocessor(int input_width = 256, int input_height = 256,
                             std::vector<std::string> roles = {},
                             std::string calibration = "",
                             float threshold = 0.0f,
                             float threshold_margin = kDefaultThresholdMargin)
        : input_width_(input_width), input_height_(input_height),
          roles_(std::move(roles)) {
        if (calibration.empty()) return;
        calibration_ = loadEfficientADCalibration(calibration);
        if (!calibration_.loaded()) {
            throw PostprocessConfigError(
                "[DXAPP] [ERROR] EfficientADPostprocessor - " + calibration_.error
                + "\n  Write it with:\n    python scripts/calibrate_efficientad.py "
                  "--images <good image folder> --out " + calibration + "\n");
        }
        calibrated_ = true;
        threshold_ = threshold > 0.0f
            ? threshold
            : static_cast<float>(calibration_.normal_max) * threshold_margin;
        if (!std::isfinite(threshold_) || threshold_ <= 0.0f) {
            throw PostprocessConfigError(
                "[DXAPP] [ERROR] EfficientADPostprocessor - threshold must be positive.\n");
        }
    }

    std::vector<AnomalyResult> process(const dxrt::TensorPtrs& outputs,
                                       const PreprocessContext& ctx) override {
        if (outputs.size() != 3) {
            std::ostringstream msg;
            msg << "[DXAPP] [ERROR] EfficientADPostprocessor - needs all three "
                   "EfficientAD networks, got " << outputs.size() << " output(s).\n"
                << postprocess_utils::format_tensor_shapes(outputs)
                << "  Expected a 768-channel student plus a 384-channel teacher and a "
                   "384-channel autoencoder, in that order.\n"
                   "  The student alone cannot be scored: 768 = 384 (student-teacher "
                   "branch) + 384 (autoencoder branch), and both halves need their "
                   "target to be a disagreement at all.\n";
            throw PostprocessConfigError(msg.str());
        }

        std::vector<Feature> maps;
        maps.reserve(outputs.size());
        for (const auto& o : outputs) maps.push_back(toFeature(o, outputs));

        const Feature* student = nullptr;
        const Feature* teacher = nullptr;
        const Feature* autoenc = nullptr;
        if (roles_.size() == maps.size()) {
            for (std::size_t i = 0; i < maps.size(); ++i) {
                if (roles_[i] == "student") student = &maps[i];
                else if (roles_[i] == "teacher") teacher = &maps[i];
                else if (roles_[i] == "autoencoder") autoenc = &maps[i];
            }
            if (student == nullptr || teacher == nullptr || autoenc == nullptr) {
                std::ostringstream msg;
                msg << "[DXAPP] [ERROR] EfficientADPostprocessor - the declared roles "
                       "do not name every network:";
                for (const auto& r : roles_) msg << " " << r;
                msg << "\n";
                throw PostprocessConfigError(msg.str());
            }
        } else {
            std::size_t widest = 0;
            for (std::size_t i = 1; i < maps.size(); ++i) {
                if (maps[i].channels > maps[widest].channels) widest = i;
            }
            student = &maps[widest];
            for (std::size_t i = 0; i < maps.size(); ++i) {
                if (i == widest) continue;
                if (teacher == nullptr) teacher = &maps[i];
                else autoenc = &maps[i];
            }
        }

        const int half = teacher->channels;
        if (student->channels != teacher->channels + autoenc->channels
                || teacher->channels != autoenc->channels) {
            std::ostringstream msg;
            msg << "[DXAPP] [ERROR] EfficientADPostprocessor - the student's channels "
                   "do not split into its two targets.\n"
                << "  student " << student->channels << ", teacher "
                << teacher->channels << ", autoencoder " << autoenc->channels << "\n"
                << "  EfficientAD's student emits exactly twice its teacher's "
                   "channels.\n";
            throw PostprocessConfigError(msg.str());
        }

        const int h = teacher->height, w = teacher->width;
        cv::Mat st(h, w, CV_32FC1), ae(h, w, CV_32FC1);
        for (int y = 0; y < h; ++y) {
            float* st_row = st.ptr<float>(y);
            float* ae_row = ae.ptr<float>(y);
            for (int x = 0; x < w; ++x) {
                double sum_st = 0.0, sum_ae = 0.0;
                for (int c = 0; c < half; ++c) {
                    const double d_st = teacher->at(c, y, x) - student->at(c, y, x);
                    const double d_ae = autoenc->at(c, y, x)
                                        - student->at(c + half, y, x);
                    sum_st += d_st * d_st;
                    sum_ae += d_ae * d_ae;
                }
                st_row[x] = static_cast<float>(sum_st / half);
                ae_row[x] = static_cast<float>(sum_ae / half);
            }
        }

        if (calibrationApplies(w, h)) {
            // Each branch on the scale of the good images, then mixed.
            const cv::Mat st_n = (st - calibration_.q_st_start)
                * (0.1 / (calibration_.q_st_end - calibration_.q_st_start));
            const cv::Mat ae_n = (ae - calibration_.q_ae_start)
                * (0.1 / (calibration_.q_ae_end - calibration_.q_ae_start));
            cv::Mat combined = 0.5f * st_n + 0.5f * ae_n;
            double low = 0.0, high = 0.0;
            cv::minMaxLoc(combined, &low, &high);

            // The networks run without padding, so the map covers the input minus the
            // half receptive field on every side: zero-pad it back to the stride-4
            // grid of the input (56 -> 64) so a response is drawn where it is.
            const int pad_y = input_height_ / 4 - h, pad_x = input_width_ / 4 - w;
            cv::Mat grid = combined;
            if (pad_y > 0 && pad_x > 0 && pad_y % 2 == 0 && pad_x % 2 == 0) {
                cv::copyMakeBorder(combined, grid, pad_y / 2, pad_y / 2, pad_x / 2,
                                   pad_x / 2, cv::BORDER_CONSTANT, cv::Scalar(0.0));
            }
            // The threshold sits at the middle of the colour scale, as PatchCore's does.
            cv::Mat scaled;
            grid.convertTo(scaled, CV_32F, 1.0 / (2.0 * threshold_));

            AnomalyResult result;
            cv::Mat seen;
            result.heatmap = anomaly_detail::mapOnImage(scaled, ctx, seen);
            result.score = static_cast<float>(high);
            result.channels = student->channels;
            result.threshold = threshold_;
            return {std::move(result)};
        }

        // Uncalibrated.
        // Two maps, two jobs. The HEATMAP is normalised against its own frame, which
        // is what makes a hot region visible whatever the absolute magnitudes are.
        // The SCORE is read off the RAW disagreement, because a per-frame normalised
        // map has roughly the same 99th percentile whether the anomaly is faint or
        // glaring -- it could not rank one frame against another.
        cv::Mat combined = 0.5f * normalise(st) + 0.5f * normalise(ae);
        cv::Mat raw = 0.5f * st + 0.5f * ae;

        cv::Mat heatmap;
        cv::resize(combined, heatmap,
                   cv::Size(ctx.original_width, ctx.original_height), 0, 0,
                   cv::INTER_LINEAR);
        cv::threshold(heatmap, heatmap, 1.0, 1.0, cv::THRESH_TRUNC);
        cv::threshold(heatmap, heatmap, 0.0, 0.0, cv::THRESH_TOZERO);

        AnomalyResult result;
        result.heatmap = heatmap;
        // Comparable across frames for THIS model set, and to nothing else: without
        // a calibration file there are no q_st/q_ae quantiles to put it on the scale
        // of good images.
        result.score = linearPercentile(
            std::vector<float>(raw.begin<float>(), raw.end<float>()), 99.0);
        result.channels = student->channels;
        return {std::move(result)};
    }

    std::string getModelName() const override { return "efficientad"; }

    /**
     * Whether the calibration describes the models that gave a w x h map. It is only
     * valid for the files it was measured on, and records the size of their map.
     * Other files under the same names -- the Model Zoo's, whose student and
     * autoencoder are untrained, give 64x64 -- are run uncalibrated, and the first
     * such frame says why. Python: calibration_applies / other_models_message.
     */
    bool calibrationApplies(int w, int h) {
        if (!calibrated_) return false;
        if (calibration_.map_width <= 0 || calibration_.map_height <= 0
                || (w == calibration_.map_width && h == calibration_.map_height)) {
            return true;
        }
        if (!told_other_models_.exchange(true)) {
            std::cout << "[DXAPP] [INFO] EfficientADPostprocessor - the models give a "
                      << w << "x" << h << " map; calibration '" << calibration_.name
                      << "' was measured on " << calibration_.map_width << "x"
                      << calibration_.map_height << ", so it is not used: the map is "
                         "relative to each frame and there is no OK / DEFECT verdict.\n"
                         "  The Model Zoo's EfficientAD files (the default download) have "
                         "an untrained student and autoencoder. To try the full workflow, "
                         "download the files DEEPX trained on the sample capsules (you are "
                         "asked to agree to their license notice):\n"
                         "    ./setup_sample_models.sh --efficientad-trained\n"
                         "  For your own networks, calibrate them: "
                         "scripts/calibrate_efficientad.py."
                      << std::endl;
        }
        return false;
    }
    /// 0 when uncalibrated.
    float threshold() const { return threshold_; }

private:
    /// A feature map with its layout resolved, indexable as (c, y, x).
    struct Feature {
        const float* data{nullptr};
        int channels{0};
        int height{0};
        int width{0};
        bool channels_last{false};

        float at(int c, int y, int x) const {
            const std::ptrdiff_t idx = channels_last
                ? ((static_cast<std::ptrdiff_t>(y) * width + x) * channels + c)
                : ((static_cast<std::ptrdiff_t>(c) * height + y) * width + x);
            return data[idx];
        }
    };

    /**
     * The spatial grid of these networks is square (56x56 at a 256x256 input), which
     * is what tells the layouts apart: in NHWC the equal pair is FIRST, in NCHW it is
     * LAST. A wrong guess here transposes the map without erroring.
     */
    Feature toFeature(const dxrt::TensorPtr& o,
                      const dxrt::TensorPtrs& all) const {
        const auto& s = o->shape();
        if (s.size() != 4 || s[0] != 1) {
            std::ostringstream msg;
            msg << "[DXAPP] [ERROR] EfficientADPostprocessor - expected a "
                   "(1, C, H, W) feature map.\n"
                << postprocess_utils::format_tensor_shapes(all);
            throw PostprocessConfigError(msg.str());
        }
        const int a = static_cast<int>(s[1]);
        const int b = static_cast<int>(s[2]);
        const int c = static_cast<int>(s[3]);
        Feature f;
        f.data = static_cast<const float*>(o->data());
        if (a == b && b != c) {
            f.channels_last = true;
            f.channels = c; f.height = a; f.width = b;
        } else {
            f.channels_last = false;
            f.channels = a; f.height = b; f.width = c;
        }
        return f;
    }

    /// Frame-relative 0..1. A flat branch stays at 0 rather than becoming all-hot.
    static cv::Mat normalise(const cv::Mat& response) {
        double lo = 0.0, hi = 0.0;
        cv::minMaxLoc(response, &lo, &hi);
        if (hi - lo > 1e-12) return (response - lo) / (hi - lo);
        return cv::Mat::zeros(response.size(), CV_32FC1);
    }

    int input_width_;
    int input_height_;
    std::vector<std::string> roles_;
    EfficientADCalibration calibration_;
    bool calibrated_{false};
    float threshold_{0.0f};
    std::atomic<bool> told_other_models_{false};
};

}  // namespace dxapp

#endif  // EFFICIENTAD_POSTPROCESSOR_HPP
