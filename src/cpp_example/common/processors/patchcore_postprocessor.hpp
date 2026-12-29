/**
 * @file patchcore_postprocessor.hpp
 * @brief PatchCore: distance of every patch to the nearest patch of known-good images
 *
 * The patchcore_224x224 .dxnn is the backbone only -- a Wide-ResNet50-2 cut after
 * layer3, emitting feat_layer2 (1, 512, 28, 28) and feat_layer3 (1, 1024, 14, 14).
 * Everything that makes those features an anomaly score is host-side and follows
 * amazon-science/patchcore-inspection (-le layer2 -le layer3, patchsize 3, 1024/1024
 * dimensions, 1 nearest neighbour):
 *
 *  1. Patch embedding. Each layer is unfolded into 3x3 patches (zero padded), layer3's
 *     are upsampled to layer2's grid, each patch is average pooled to 1024 values and
 *     the two layers are pooled together to 1024. Every step is an average, so the
 *     chain reduces to
 *         first half   layer2, per channel: a 3x3 sum weighted 0.1 (0.2 at the centre)
 *         second half  layer3: the mean of adjacent channel pairs, a 3x3 mean,
 *                      bilinear 14 -> 28
 *  2. Score. The squared L2 distance of each patch embedding to its nearest row of the
 *     memory bank (faiss IndexFlatL2). The image score is the largest patch score.
 *  3. Map. The patch scores, bilinear to the model input, Gaussian blur of sigma 4.
 *
 * The memory bank is built from known-good images by
 * scripts/build_patchcore_memory_bank.py and is the same file the Python tree reads
 * (common/processors/memory_bank_format.py). It carries normal_max, the highest score
 * a good image reached against the rest of the bank; the threshold is that times
 * threshold_margin unless one is configured.
 *
 * Without a bank there is nothing to compare with: a missing or foreign bank is an
 * error, not a fallback to some other map.
 *
 * Mirrors src/python_example/common/processors/patchcore_postprocessor.py.
 */

#ifndef PATCHCORE_POSTPROCESSOR_HPP
#define PATCHCORE_POSTPROCESSOR_HPP

#include <dxrt/dxrt_api.h>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "common/base/i_processor.hpp"
#include "common/processors/anomaly_postprocessor.hpp"
#include "common/processors/gallery_retrieval_postprocessor.hpp"
#include "common/processors/postprocess_utils.hpp"

namespace dxapp {

/// A memory bank .bin (format DXPCB1), as scripts/build_patchcore_memory_bank.py writes it.
struct PatchCoreMemoryBank {
    cv::Mat rows;                 // n x dim, CV_32F
    int images{0};                // good images it was built from
    float normal_max{0.0f};       // highest leave-one-out score of those images
    std::string model;            // producing .dxnn stem
    std::string preprocess;       // the preprocessor kwargs the rows were made with (JSON)
    std::string name;
    std::string error;            // empty when loaded

    bool loaded() const { return error.empty() && !rows.empty(); }
};

/// Load a memory bank. Never throws; `error` says what is wrong.
inline PatchCoreMemoryBank loadMemoryBank(const std::string& path) {
    PatchCoreMemoryBank bank;
    const std::size_t slash = path.find_last_of("/\\");
    bank.name = (slash == std::string::npos) ? path : path.substr(slash + 1);

    const std::string resolved = gallery_detail::resolveGalleryFile(path);
    std::ifstream fh(resolved, std::ios::binary);
    if (!fh.is_open()) { bank.error = "memory bank not found: " + path; return bank; }

    char magic[8] = {0};
    if (!fh.read(magic, 8) || std::memcmp(magic, "DXPCB1\0", 7) != 0) {
        bank.error = "not a DXPCB1 memory bank: " + path;
        return bank;
    }
    std::uint32_t n = 0, dim = 0, images = 0;
    float normal_max = 0.0f;
    if (!gallery_detail::readU32(fh, n) || !gallery_detail::readU32(fh, dim)
        || !gallery_detail::readU32(fh, images)
        || !fh.read(reinterpret_cast<char*>(&normal_max), sizeof(normal_max))
        || n == 0 || dim == 0 || !std::isfinite(normal_max) || normal_max <= 0.0f) {
        bank.error = "malformed header: " + path;
        return bank;
    }
    // The header's n x dim against the file before anything that size is allocated.
    if (static_cast<std::uint64_t>(n) * dim > gallery_detail::bytesLeft(fh) / sizeof(float)
        || n > static_cast<std::uint32_t>(INT32_MAX) || dim > static_cast<std::uint32_t>(INT32_MAX)) {
        bank.error = "truncated rows: " + path;
        return bank;
    }
    cv::Mat rows(static_cast<int>(n), static_cast<int>(dim), CV_32F);
    if (!fh.read(reinterpret_cast<char*>(rows.data),
                 static_cast<std::streamsize>(static_cast<std::uint64_t>(n) * dim * sizeof(float)))) {
        bank.error = "truncated rows: " + path;
        return bank;
    }
    std::string paths;
    if (!gallery_detail::readBlob(fh, bank.model) || !gallery_detail::readBlob(fh, bank.preprocess)
        || !gallery_detail::readBlob(fh, paths)) {
        bank.error = "truncated metadata: " + path;
        return bank;
    }
    bank.rows = rows;
    bank.images = static_cast<int>(images);
    bank.normal_max = normal_max;
    return bank;
}

namespace patchcore_detail {

/// (C2, H, W) and (C3, H3, W3) feature planes -> (H*W) x (C2 + C3/2) patch embeddings,
/// row-major over the layer2 grid. Python: patchcore_embedding().
inline cv::Mat embedding(const float* layer2, int c2, int h, int w,
                         const float* layer3, int c3, int h3, int w3) {
    const int dim = c2 + c3 / 2;
    const int cells = h * w;
    cv::Mat out(cells, dim, CV_32F);

    static const cv::Mat kernel2 = (cv::Mat_<float>(3, 3) << 0.1f, 0.1f, 0.1f,
                                                              0.1f, 0.2f, 0.1f,
                                                              0.1f, 0.1f, 0.1f);
    static const cv::Mat kernel3(3, 3, CV_32F, cv::Scalar(1.0 / 9.0));

    cv::Mat filtered;
    for (int c = 0; c < c2; ++c) {
        const cv::Mat plane(h, w, CV_32F,
                            const_cast<float*>(layer2 + static_cast<std::ptrdiff_t>(c) * cells));
        cv::filter2D(plane, filtered, CV_32F, kernel2, cv::Point(-1, -1), 0.0, cv::BORDER_CONSTANT);
        const float* src = filtered.ptr<float>();
        for (int i = 0; i < cells; ++i) out.at<float>(i, c) = src[i];
    }

    const int cells3 = h3 * w3;
    cv::Mat pair, upsampled;
    for (int m = 0; m < c3 / 2; ++m) {
        const cv::Mat a(h3, w3, CV_32F,
                        const_cast<float*>(layer3 + static_cast<std::ptrdiff_t>(2 * m) * cells3));
        const cv::Mat b(h3, w3, CV_32F,
                        const_cast<float*>(layer3 + static_cast<std::ptrdiff_t>(2 * m + 1) * cells3));
        cv::addWeighted(a, 0.5, b, 0.5, 0.0, pair);
        cv::filter2D(pair, filtered, CV_32F, kernel3, cv::Point(-1, -1), 0.0, cv::BORDER_CONSTANT);
        const cv::Mat* grid = &filtered;
        if (h3 != h || w3 != w) {
            cv::resize(filtered, upsampled, cv::Size(w, h), 0, 0, cv::INTER_LINEAR);
            grid = &upsampled;
        }
        const float* src = grid->ptr<float>();
        for (int i = 0; i < cells; ++i) out.at<float>(i, c2 + m) = src[i];
    }
    return out;
}

}  // namespace patchcore_detail

class PatchCorePostprocessor : public IPostprocessor<AnomalyResult> {
public:
    /// The threshold is the bank's normal_max times this unless one is configured.
    /// Python: DEFAULT_THRESHOLD_MARGIN.
    static constexpr float kDefaultThresholdMargin = 1.1f;

    PatchCorePostprocessor(int input_width, int input_height, std::string memory_bank,
                           float threshold = 0.0f,
                           float threshold_margin = kDefaultThresholdMargin,
                           std::string model_name = "patchcore_224x224")
        : input_width_(input_width), input_height_(input_height),
          bank_path_(std::move(memory_bank)), model_name_(std::move(model_name)) {
        const std::string build = "    python scripts/build_patchcore_memory_bank.py --variant "
            + model_name_ + " --images <good image folder> --out "
            + (bank_path_.empty() ? std::string("<bank.bin>") : bank_path_) + "\n";
        if (bank_path_.empty()) {
            throw PostprocessConfigError(
                "[DXAPP] [ERROR] PatchCorePostprocessor - no memory bank configured.\n"
                "  PatchCore scores a frame against known-good images; without them there "
                "is no score.\n  Build one from good images and name it in config.json as "
                "\"memory_bank\":\n" + build);
        }
        bank_ = loadMemoryBank(bank_path_);
        if (!bank_.loaded()) {
            throw PostprocessConfigError(
                "[DXAPP] [ERROR] PatchCorePostprocessor - " + bank_.error
                + "\n  Build it with:\n" + build);
        }
        if (!bank_.model.empty() && bank_.model != model_name_) {
            throw PostprocessConfigError(
                "[DXAPP] [ERROR] PatchCorePostprocessor - memory bank '" + bank_.name
                + "' was built by '" + bank_.model + "' but this is '" + model_name_
                + "'.\n  Rows of another backbone have the same width and give scores that "
                "look plausible and mean nothing. Rebuild the bank with this model.\n");
        }
        threshold_ = threshold > 0.0f ? threshold : bank_.normal_max * threshold_margin;
        if (!std::isfinite(threshold_) || threshold_ <= 0.0f) {
            throw PostprocessConfigError(
                "[DXAPP] [ERROR] PatchCorePostprocessor - threshold must be positive.\n");
        }
    }

    std::vector<AnomalyResult> process(const dxrt::TensorPtrs& outputs,
                                       const PreprocessContext& ctx) override {
        // The two (1, C, H, W) feature maps, the finer one (layer2) first.
        const dxrt::Tensor* maps[2] = {nullptr, nullptr};
        int found = 0;
        for (const auto& o : outputs) {
            const auto& s = o->shape();
            if (s.size() != 4 || s[0] != 1) continue;
            if (found < 2) maps[found] = o.get();
            ++found;
        }
        if (found != 2) {
            std::ostringstream msg;
            msg << "[DXAPP] [ERROR] PatchCorePostprocessor - expected two (1, C, H, W) "
                   "feature maps (layer2 and layer3).\n"
                << postprocess_utils::format_tensor_shapes(outputs);
            throw PostprocessConfigError(msg.str());
        }
        const auto area = [](const dxrt::Tensor* t) { return t->shape()[2] * t->shape()[3]; };
        if (area(maps[0]) < area(maps[1])) std::swap(maps[0], maps[1]);
        const auto& s2 = maps[0]->shape();
        const auto& s3 = maps[1]->shape();
        const int c2 = static_cast<int>(s2[1]), h = static_cast<int>(s2[2]), w = static_cast<int>(s2[3]);
        const int c3 = static_cast<int>(s3[1]), h3 = static_cast<int>(s3[2]), w3 = static_cast<int>(s3[3]);
        const int dim = c2 + c3 / 2;
        if (c3 % 2 != 0 || dim != bank_.rows.cols) {
            std::ostringstream msg;
            msg << "[DXAPP] [ERROR] PatchCorePostprocessor - the model's patch embedding is "
                << dim << "-d and memory bank '" << bank_.name << "' is " << bank_.rows.cols
                << "-d.\n" << postprocess_utils::format_tensor_shapes(outputs)
                << "  A bank belongs to the model that built it; rebuild it with "
                   "scripts/build_patchcore_memory_bank.py --variant " << model_name_ << "\n";
            throw PostprocessConfigError(msg.str());
        }

        const cv::Mat embedding = patchcore_detail::embedding(
            static_cast<const float*>(maps[0]->data()), c2, h, w,
            static_cast<const float*>(maps[1]->data()), c3, h3, w3);

        // Squared L2 to the nearest bank row, for each of the h*w patches.
        cv::Mat nearest, index;
        cv::batchDistance(embedding, bank_.rows, nearest, CV_32F, index, cv::NORM_L2SQR, 1);
        double low = 0.0, high = 0.0;
        cv::minMaxLoc(nearest, &low, &high);

        cv::Mat score_map;
        cv::resize(nearest.reshape(1, h), score_map, cv::Size(input_width_, input_height_),
                   0, 0, cv::INTER_LINEAR);
        // upstream: scipy.ndimage.gaussian_filter(sigma=4), truncate 4.0 -> 33 taps, reflect
        cv::GaussianBlur(score_map, score_map, cv::Size(33, 33), 4.0, 4.0, cv::BORDER_REFLECT);

        // The threshold sits at the middle of the colour scale: what is as far from the
        // good set as a good image gets is mid-scale, twice that saturates.
        score_map.convertTo(score_map, CV_32F, 1.0 / (2.0 * threshold_));

        AnomalyResult result;
        cv::Mat seen;
        result.heatmap = anomaly_detail::mapOnImage(score_map, ctx, seen);
        result.score = static_cast<float>(high);
        result.channels = dim;
        result.threshold = threshold_;
        return {std::move(result)};
    }

    std::string getModelName() const override { return "patchcore"; }
    float threshold() const { return threshold_; }

private:
    int input_width_;
    int input_height_;
    std::string bank_path_;
    std::string model_name_;
    PatchCoreMemoryBank bank_;
    float threshold_{0.0f};
};

}  // namespace dxapp

#endif  // PATCHCORE_POSTPROCESSOR_HPP
