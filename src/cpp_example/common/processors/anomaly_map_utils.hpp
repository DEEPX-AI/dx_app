/**
 * @file anomaly_map_utils.hpp
 * @brief What the anomaly postprocessors share: the percentile and the map-on-image step
 *
 * Kept apart from the postprocessors so that each of them can include it without
 * including another one.
 */

#ifndef ANOMALY_MAP_UTILS_HPP
#define ANOMALY_MAP_UTILS_HPP

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

#include "common/base/i_processor.hpp"

namespace dxapp {

/**
 * @brief numpy.percentile with its default linear interpolation.
 *
 * Written out rather than approximated with a single index, because the cross-tree
 * comparison against the Python peer is exact to float precision and a nearest-rank
 * percentile drifts from numpy by a whole order statistic.
 */
inline float linearPercentile(std::vector<float> values, double q) {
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

namespace anomaly_detail {

/// A model-resolution map -> a 0..1 heatmap at the original image size, laid on the
/// part of the frame the model saw: all of it, or -- after a resize + centre crop
/// (ctx.view_*) -- that rectangle, with the cut-away margins left at 0. Stretching the
/// map over the whole frame would draw every response outward of where it is. `seen`
/// is the part the model looked at. Python: anomaly_map_on_image().
inline cv::Mat mapOnImage(const cv::Mat& map, const PreprocessContext& ctx, cv::Mat& seen) {
    const cv::Rect view = ctx.viewRect();
    cv::resize(map, seen, view.size(), 0, 0, cv::INTER_LINEAR);
    cv::threshold(seen, seen, 1.0, 1.0, cv::THRESH_TRUNC);
    cv::threshold(seen, seen, 0.0, 0.0, cv::THRESH_TOZERO);
    cv::Mat heatmap = cv::Mat::zeros(ctx.original_height, ctx.original_width, CV_32FC1);
    seen.copyTo(heatmap(view));
    return heatmap;
}

}  // namespace anomaly_detail

}  // namespace dxapp

#endif  // ANOMALY_MAP_UTILS_HPP
