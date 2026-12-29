/**
 * FastSAM's optional original-image-space binary mask refinement.
 * This is a postprocessor operation: the returned mask, not just its rendering,
 * receives a foreground-preserving centered CLOSE(3).
 */
#ifndef DXAPP_MASK_REFINEMENT_HPP
#define DXAPP_MASK_REFINEMENT_HPP

#include <stdexcept>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

namespace dxapp {

inline void refineFastSAMMask(cv::Mat& mask) {
    if (mask.empty()) return;
    if (mask.type() != CV_8UC1)
        throw std::invalid_argument("FastSAM refinement requires a binary CV_8UC1 mask");
    // A centered odd kernel fills small holes without shifting objects.
    // OR retains every original foreground pixel, including tiny/thin objects.
    const cv::Mat original = mask.clone();
    static const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel, cv::Point(1, 1));
    cv::bitwise_or(mask, original, mask);
}

}  // namespace dxapp

#endif
