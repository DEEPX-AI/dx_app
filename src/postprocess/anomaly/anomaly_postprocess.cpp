#include "anomaly_postprocess.h"

#include <algorithm>
#include <limits>
#include <cmath>
#include <cstddef>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace {

std::string format_shapes(const dxrt::TensorPtrs& outputs) {
    std::ostringstream s;
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        s << (i ? ", " : "") << "(";
        const auto& shape = outputs[i]->shape();
        for (std::size_t d = 0; d < shape.size(); ++d) {
            s << (d ? ", " : "") << shape[d];
        }
        s << ")";
    }
    return s.str();
}

// One float feature map, either layout. The spatial grid of these networks is
// square (64x64 at 256x256, 28x28 at 224x224), which is what tells the layouts
// apart: (1, H, W, C) has the equal pair FIRST, (1, C, H, W) has it LAST.
// Channels-first wins when all three are equal, as in the Python postprocessors.
struct FeatureMap {
    const float* data{nullptr};
    int channels{0};
    int height{0};
    int width{0};
    bool channels_last{false};

    float at(int c, int y, int x) const {
        const std::ptrdiff_t idx =
            channels_last
                ? (static_cast<std::ptrdiff_t>(y) * width + x) * channels + c
                : (static_cast<std::ptrdiff_t>(c) * height + y) * width + x;
        return data[idx];
    }
};

bool to_feature_map(const dxrt::TensorPtr& tensor, FeatureMap* out) {
    const auto& s = tensor->shape();
    if (s.size() != 4 || s[0] != 1 || tensor->type() != dxrt::DataType::FLOAT) {
        return false;
    }
    const int a = static_cast<int>(s[1]);
    const int b = static_cast<int>(s[2]);
    const int c = static_cast<int>(s[3]);
    out->data = static_cast<const float*>(tensor->data());
    out->channels_last = (a == b && b != c);
    out->channels = out->channels_last ? c : a;
    out->height = out->channels_last ? a : b;
    out->width = out->channels_last ? b : c;
    return true;
}

// Frame-relative 0..1. A flat response stays at 0 rather than becoming all-hot.
std::vector<float> normalise(const std::vector<float>& response) {
    const auto mm = std::minmax_element(response.begin(), response.end());
    const float low = *mm.first;
    const float span = *mm.second - low;
    std::vector<float> out(response.size(), 0.0f);
    if (span > 1e-12f) {
        for (std::size_t i = 0; i < response.size(); ++i) {
            out[i] = (response[i] - low) / span;
        }
    }
    return out;
}

// numpy.percentile rejects q outside [0, 100] with ValueError; a q past 100 would
// index past the end below. std::invalid_argument becomes ValueError in Python.
float checked_percentile(const char* owner, float q) {
    if (!(q >= 0.0f && q <= 100.0f)) {  // also rejects NaN
        std::ostringstream msg;
        msg << "[DXAPP] [ERROR] " << owner << " - score_percentile must be in [0, 100], got "
            << q;
        throw std::invalid_argument(msg.str());
    }
    return q;
}

// numpy.percentile(values, q) with its default linear interpolation; q in [0, 100].
float linear_percentile(std::vector<float> values, double q) {
    if (values.empty()) return 0.0f;
    const double pos = (q / 100.0) * static_cast<double>(values.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(pos));
    const std::size_t hi = static_cast<std::size_t>(std::ceil(pos));
    std::nth_element(values.begin(), values.begin() + lo, values.end());
    const double low = values[lo];
    if (hi == lo) return static_cast<float>(low);
    const double high = *std::min_element(values.begin() + lo + 1, values.end());
    return static_cast<float>(low + (high - low) * (pos - static_cast<double>(lo)));
}

}  // namespace

EfficientADPostProcess::EfficientADPostProcess(std::vector<std::string> roles,
                                               float st_weight, float ae_weight,
                                               float score_percentile)
    : roles_(std::move(roles)),
      st_weight_(st_weight),
      ae_weight_(ae_weight),
      score_percentile_(checked_percentile("EfficientADPostProcess", score_percentile)) {}

void EfficientADPostProcess::set_calibration(double q_st_start, double q_st_end,
                                             double q_ae_start, double q_ae_end,
                                             int map_width, int map_height) {
    if (!(q_st_end > q_st_start) || !(q_ae_end > q_ae_start)) {
        throw std::invalid_argument(
            "[DXAPP] [ERROR] EfficientADPostProcess - each calibration q_*_end must be "
            "above its q_*_start");
    }
    q_st_start_ = q_st_start;
    q_st_end_ = q_st_end;
    q_ae_start_ = q_ae_start;
    q_ae_end_ = q_ae_end;
    map_width_ = std::max(0, map_width);
    map_height_ = std::max(0, map_height);
    calibrated_ = true;
}

AnomalyMapResult EfficientADPostProcess::postprocess(const dxrt::TensorPtrs& outputs) {
    if (outputs.size() != 3) {
        std::ostringstream msg;
        msg << "[DXAPP] [ERROR] EfficientADPostProcess - needs all three EfficientAD "
               "networks, got "
            << outputs.size() << " output(s): " << format_shapes(outputs) << "\n"
            << "  Expected a 768-channel student plus a 384-channel teacher and a "
               "384-channel autoencoder.";
        throw std::runtime_error(msg.str());
    }

    std::vector<FeatureMap> maps(outputs.size());
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        if (!to_feature_map(outputs[i], &maps[i])) {
            throw std::runtime_error(
                "[DXAPP] [ERROR] EfficientADPostProcess - expected float (1, C, H, W) "
                "feature maps, got " + format_shapes(outputs));
        }
    }

    const FeatureMap* student = nullptr;
    const FeatureMap* teacher = nullptr;
    const FeatureMap* autoencoder = nullptr;
    if (roles_.size() == maps.size()) {
        for (std::size_t i = 0; i < maps.size(); ++i) {
            if (roles_[i] == "student") student = &maps[i];
            else if (roles_[i] == "teacher") teacher = &maps[i];
            else if (roles_[i] == "autoencoder") autoencoder = &maps[i];
        }
        if (student == nullptr || teacher == nullptr || autoencoder == nullptr) {
            std::ostringstream msg;
            msg << "[DXAPP] [ERROR] EfficientADPostProcess - roles do not name every "
                   "network:";
            for (const auto& r : roles_) msg << " " << r;
            throw std::runtime_error(msg.str());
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
            else autoencoder = &maps[i];
        }
    }

    if (student->channels != teacher->channels + autoencoder->channels ||
        teacher->channels != autoencoder->channels ||
        teacher->height != student->height || teacher->width != student->width ||
        autoencoder->height != student->height || autoencoder->width != student->width) {
        std::ostringstream msg;
        msg << "[DXAPP] [ERROR] EfficientADPostProcess - the student does not split into "
               "its two targets: student " << student->channels << "x" << student->height
            << "x" << student->width << ", teacher " << teacher->channels << "x"
            << teacher->height << "x" << teacher->width << ", autoencoder "
            << autoencoder->channels << "x" << autoencoder->height << "x"
            << autoencoder->width;
        throw std::runtime_error(msg.str());
    }

    const int half = teacher->channels;
    const int h = teacher->height;
    const int w = teacher->width;
    std::vector<float> st(static_cast<std::size_t>(h) * w);
    std::vector<float> ae(st.size());
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            double sum_st = 0.0;
            double sum_ae = 0.0;
            for (int c = 0; c < half; ++c) {
                const double d_st = teacher->at(c, y, x) - student->at(c, y, x);
                const double d_ae = autoencoder->at(c, y, x) - student->at(c + half, y, x);
                sum_st += d_st * d_st;
                sum_ae += d_ae * d_ae;
            }
            const std::size_t i = static_cast<std::size_t>(y) * w + x;
            st[i] = static_cast<float>(sum_st / half);
            ae[i] = static_cast<float>(sum_ae / half);
        }
    }

    const bool same_models = (map_width_ == 0 || map_height_ == 0)
                             || (w == map_width_ && h == map_height_);
    if (calibrated_ && same_models) {
        // Each branch on the scale of the good images, then mixed; the score is the
        // largest cell.
        const double st_scale = 0.1 / (q_st_end_ - q_st_start_);
        const double ae_scale = 0.1 / (q_ae_end_ - q_ae_start_);
        AnomalyMapResult result;
        result.anomaly_map.resize(st.size());
        float best = -std::numeric_limits<float>::infinity();
        for (std::size_t i = 0; i < st.size(); ++i) {
            const float value = static_cast<float>(
                st_weight_ * (st[i] - q_st_start_) * st_scale
                + ae_weight_ * (ae[i] - q_ae_start_) * ae_scale);
            result.anomaly_map[i] = value;
            best = std::max(best, value);
        }
        result.width = w;
        result.height = h;
        result.score = best;
        result.channels = student->channels;
        return result;
    }

    // The map is normalised per frame so a hot region shows whatever the
    // magnitudes; the score reads the raw disagreement so frames can be ranked.
    const std::vector<float> st_norm = normalise(st);
    const std::vector<float> ae_norm = normalise(ae);
    std::vector<float> raw(st.size());
    AnomalyMapResult result;
    result.anomaly_map.resize(st.size());
    for (std::size_t i = 0; i < st.size(); ++i) {
        result.anomaly_map[i] = st_weight_ * st_norm[i] + ae_weight_ * ae_norm[i];
        raw[i] = st_weight_ * st[i] + ae_weight_ * ae[i];
    }
    result.width = w;
    result.height = h;
    result.score = linear_percentile(std::move(raw), score_percentile_);
    result.channels = student->channels;
    return result;
}

AnomalyFeaturePostProcess::AnomalyFeaturePostProcess(float score_percentile)
    : score_percentile_(checked_percentile("AnomalyFeaturePostProcess", score_percentile)) {}

AnomalyMapResult AnomalyFeaturePostProcess::postprocess(const dxrt::TensorPtrs& outputs) {
    FeatureMap features;
    bool found = false;
    for (const auto& tensor : outputs) {
        if (to_feature_map(tensor, &features)) {
            found = true;
            break;
        }
    }
    if (!found) {
        throw std::runtime_error(
            "[DXAPP] [ERROR] AnomalyFeaturePostProcess - no float (1, C, H, W) feature "
            "map in the model outputs: " + format_shapes(outputs));
    }

    // Per-pixel L2 norm across channels: the magnitude of the feature response,
    // which is what every distance-based anomaly method reduces to per location.
    const int h = features.height;
    const int w = features.width;
    std::vector<float> response(static_cast<std::size_t>(h) * w);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            double sum = 0.0;
            for (int c = 0; c < features.channels; ++c) {
                const double v = features.at(c, y, x);
                sum += v * v;
            }
            response[static_cast<std::size_t>(y) * w + x] = static_cast<float>(std::sqrt(sum));
        }
    }

    AnomalyMapResult result;
    result.anomaly_map = normalise(response);
    result.width = w;
    result.height = h;
    result.score = linear_percentile(result.anomaly_map, score_percentile_);
    result.channels = features.channels;
    return result;
}

namespace {

// 3x3 correlation of one plane, zero padded: `side` on the eight neighbours and
// `centre` on the cell itself.
void correlate3(const std::vector<float>& plane, int h, int w, float side, float centre,
                std::vector<float>* out) {
    out->assign(plane.size(), 0.0f);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float sum = 0.0f;
            for (int dy = -1; dy <= 1; ++dy) {
                const int yy = y + dy;
                if (yy < 0 || yy >= h) continue;
                for (int dx = -1; dx <= 1; ++dx) {
                    const int xx = x + dx;
                    if (xx < 0 || xx >= w) continue;
                    sum += ((dy == 0 && dx == 0) ? centre : side)
                         * plane[static_cast<std::size_t>(yy) * w + xx];
                }
            }
            (*out)[static_cast<std::size_t>(y) * w + x] = sum;
        }
    }
}

// Bilinear source taps with half-pixel centres (torch align_corners=False,
// cv::resize INTER_LINEAR): out[i] = (1 - weight) * in[lower] + weight * in[upper].
struct LinearTap {
    int lower;
    int upper;
    float weight;
};

std::vector<LinearTap> linear_taps(int n_in, int n_out) {
    std::vector<LinearTap> taps(static_cast<std::size_t>(n_out));
    const double scale = static_cast<double>(n_in) / n_out;
    for (int i = 0; i < n_out; ++i) {
        const double x = std::max(scale * (i + 0.5) - 0.5, 0.0);
        const int lower = std::min(static_cast<int>(std::floor(x)), n_in - 1);
        taps[static_cast<std::size_t>(i)] = {lower, std::min(lower + 1, n_in - 1),
                                             static_cast<float>(x - lower)};
    }
    return taps;
}

}  // namespace

PatchEmbeddingResult PatchCoreEmbeddingPostProcess::postprocess(const dxrt::TensorPtrs& outputs) {
    std::vector<FeatureMap> maps;
    for (const auto& tensor : outputs) {
        FeatureMap map;
        if (to_feature_map(tensor, &map)) maps.push_back(map);
    }
    if (maps.size() != 2) {
        throw std::runtime_error(
            "[DXAPP] [ERROR] PatchCoreEmbeddingPostProcess - expected two float "
            "(1, C, H, W) feature maps (layer2 and layer3), got: " + format_shapes(outputs));
    }
    // layer2 is the finer grid.
    if (maps[0].height * maps[0].width < maps[1].height * maps[1].width) {
        std::swap(maps[0], maps[1]);
    }
    const FeatureMap& layer2 = maps[0];
    const FeatureMap& layer3 = maps[1];
    if (layer3.channels % 2 != 0) {
        throw std::runtime_error(
            "[DXAPP] [ERROR] PatchCoreEmbeddingPostProcess - layer3 needs an even channel "
            "count, got: " + format_shapes(outputs));
    }
    const int h = layer2.height, w = layer2.width;
    const int h3 = layer3.height, w3 = layer3.width;
    const int half = layer3.channels / 2;

    PatchEmbeddingResult result;
    result.grid_height = h;
    result.grid_width = w;
    result.rows = h * w;
    result.dim = layer2.channels + half;
    result.embedding.assign(static_cast<std::size_t>(result.rows) * result.dim, 0.0f);

    std::vector<float> plane(static_cast<std::size_t>(h) * w), filtered;
    for (int c = 0; c < layer2.channels; ++c) {
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                plane[static_cast<std::size_t>(y) * w + x] = layer2.at(c, y, x);
            }
        }
        correlate3(plane, h, w, 0.1f, 0.2f, &filtered);
        for (int i = 0; i < result.rows; ++i) {
            result.embedding[static_cast<std::size_t>(i) * result.dim + c] =
                filtered[static_cast<std::size_t>(i)];
        }
    }

    const std::vector<LinearTap> rows = linear_taps(h3, h);
    const std::vector<LinearTap> cols = linear_taps(w3, w);
    std::vector<float> pair(static_cast<std::size_t>(h3) * w3);
    for (int m = 0; m < half; ++m) {
        for (int y = 0; y < h3; ++y) {
            for (int x = 0; x < w3; ++x) {
                pair[static_cast<std::size_t>(y) * w3 + x] =
                    0.5f * (layer3.at(2 * m, y, x) + layer3.at(2 * m + 1, y, x));
            }
        }
        correlate3(pair, h3, w3, 1.0f / 9.0f, 1.0f / 9.0f, &filtered);
        for (int y = 0; y < h; ++y) {
            const LinearTap& r = rows[static_cast<std::size_t>(y)];
            for (int x = 0; x < w; ++x) {
                const LinearTap& k = cols[static_cast<std::size_t>(x)];
                const float top = (1.0f - k.weight) * filtered[static_cast<std::size_t>(r.lower) * w3 + k.lower]
                                + k.weight * filtered[static_cast<std::size_t>(r.lower) * w3 + k.upper];
                const float bottom = (1.0f - k.weight) * filtered[static_cast<std::size_t>(r.upper) * w3 + k.lower]
                                   + k.weight * filtered[static_cast<std::size_t>(r.upper) * w3 + k.upper];
                result.embedding[(static_cast<std::size_t>(y) * w + x) * result.dim
                                 + layer2.channels + m] = (1.0f - r.weight) * top + r.weight * bottom;
            }
        }
    }
    return result;
}
