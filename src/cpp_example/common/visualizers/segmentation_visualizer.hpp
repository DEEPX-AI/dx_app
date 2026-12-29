/**
 * @file segmentation_visualizer.hpp
 * @brief Semantic and instance segmentation result visualizers
 */

#ifndef SEGMENTATION_VISUALIZER_HPP
#define SEGMENTATION_VISUALIZER_HPP

#include "common/base/i_visualizer.hpp"
#include "common/trackers/iou_tracker.hpp"
#include <algorithm>
#include <numeric>

namespace dxapp {

// Cityscapes-like color palette for segmentation
static const std::vector<cv::Vec3b> SEGMENTATION_COLORS = {
    {128, 64, 128}, {244, 35, 232}, {70, 70, 70}, {102, 102, 156},
    {190, 153, 153}, {153, 153, 153}, {250, 170, 30}, {220, 220, 0},
    {107, 142, 35}, {152, 251, 152}, {70, 130, 180}, {220, 20, 60},
    {255, 0, 0}, {0, 0, 142}, {0, 0, 70}, {0, 60, 100},
    {0, 80, 100}, {0, 0, 230}, {119, 11, 32}, {0, 0, 0}
};

static const std::vector<cv::Vec3b> INSTANCE_COLORS = {
    {255,56,56},{255,157,151},{255,112,31},{255,178,29},
    {207,210,49},{72,249,10},{146,204,23},{61,219,134},
    {26,147,52},{0,212,187},{44,153,168},{0,194,255},
    {52,69,147},{100,115,255},{0,24,236},{132,56,255},
    {82,0,133},{203,56,255},{255,149,200},{255,55,199}
};

/**
 * @brief Visualizer for semantic segmentation results
 */
class SemanticSegmentationVisualizer : public IVisualizer<SegmentationResult> {
public:
    SemanticSegmentationVisualizer() = default;

    /**
     * @brief Construct with a custom color palette.
     * @param palette  Custom color palette (index = class id).
     * @param skip_bg  When true, class 0 is treated as background and not drawn.
     */
    SemanticSegmentationVisualizer(std::vector<cv::Vec3b> palette, bool skip_bg = true)
        : custom_palette_(std::move(palette)), skip_background_(skip_bg) {}

    cv::Mat draw(const cv::Mat& frame,
                 const std::vector<SegmentationResult>& results,
                 const PreprocessContext& ctx) override {
        if (results.empty()) return frame.clone();
        
        const auto& seg = results[0];  // Typically one result for semantic seg
        const auto& palette = custom_palette_.empty() ? SEGMENTATION_COLORS : custom_palette_;
        
        // Create colored mask
        cv::Mat colored_mask(seg.height, seg.width, CV_8UC3);
        auto* dst = colored_mask.ptr<cv::Vec3b>();
        int total = seg.height * seg.width;
        int psize = static_cast<int>(palette.size());
        for (int i = 0; i < total; ++i) {
            int class_id = seg.mask[i];
            const auto& c = palette[class_id % psize];
            if (skip_background_ && c == cv::Vec3b(0, 0, 0))
                dst[i] = cv::Vec3b(0, 0, 0);
            else
                dst[i] = c;
        }
        
        // Remove letterbox padding before resize (matching original)
        cv::Mat unpadded_mask;
        // A mask already in image coordinates (every semantic postprocessor
        // returns one now) has no padding left to cut.
        const bool image_sized = seg.width == ctx.original_width && seg.height == ctx.original_height;
        if (!image_sized && (ctx.pad_x > 0 || ctx.pad_y > 0 || ctx.pad_edge)) {
            int unpad_w = seg.width - 2 * ctx.pad_x;
            int unpad_h = seg.height - 2 * ctx.pad_y;
            // Safety check to prevent ROI assertion errors
            if (unpad_w > 0 && unpad_h > 0 &&
                ctx.pad_x + unpad_w <= colored_mask.cols &&
                ctx.pad_y + unpad_h <= colored_mask.rows) {
                cv::Rect crop_region(ctx.pad_x, ctx.pad_y, unpad_w, unpad_h);
                unpadded_mask = colored_mask(crop_region).clone();
            } else {
                unpadded_mask = colored_mask;
            }
        } else {
            unpadded_mask = colored_mask;
        }
        
        // Resize mask to match frame size. Use linear interpolation to reduce
        // blocky appearance when upscaling low-res segmentation outputs.
        cv::Mat resized_mask;
        cv::resize(unpadded_mask, resized_mask, frame.size(), 0, 0, cv::INTER_LINEAR);
        
        // Blend with original frame
        cv::Mat output;
        cv::addWeighted(frame, 1.0 - alpha_, resized_mask, alpha_, 0, output);
        
        return output;
    }

    void setParameters(int line_thickness = 2,
                       double font_scale = 0.5,
                       float alpha = 0.6f) override {
        (void)line_thickness;
        (void)font_scale;
        alpha_ = alpha;
    }

private:
    float alpha_{0.6f};
    std::vector<cv::Vec3b> custom_palette_;
    bool skip_background_{false};
};

/**
 * @brief Visualizer for instance segmentation results
 */
class InstanceSegmentationVisualizer : public IVisualizer<InstanceSegmentationResult> {
public:
    /**
     * @param show_boxes draw boxes + labels (false -> mask-only, e.g. FastSAM).
     * @param enable_tracking when true (default) bind color to a stable
     *        per-object track_id from an IoU tracker so colors stay consistent
     *        across frames; when false, color follows detection index.
     */
    InstanceSegmentationVisualizer(bool show_boxes = true,
                                   bool enable_tracking = true, bool mask_area_order = false)
        : show_boxes_(show_boxes), enable_tracking_(enable_tracking),
          mask_area_order_(mask_area_order) {}

    cv::Mat draw(const cv::Mat& frame,
                 const std::vector<InstanceSegmentationResult>& results,
                 const PreprocessContext& ctx) override {
        if (mask_area_order_) return drawAreaOrdered(frame, results);
        cv::Mat output = frame.clone();

        // Assign stable track ids for this frame so an object's mask and box
        // share one color, consistent across frames regardless of order.
        std::vector<int> track_ids;
        if (enable_tracking_) {
            std::vector<std::vector<float>> boxes;
            boxes.reserve(results.size());
            for (const auto& r : results) boxes.push_back(r.box);
            track_ids = tracker_.update(boxes);
        }

        // Scale factor from original image space to display frame space.
        // ctx.original_width/height reflect the source image dimensions that the
        // postprocessor used when mapping boxes back from model space.  When
        // displayResize() has down-scaled the frame (e.g. 1920x1080 → 960x540)
        // the box coordinates must be scaled accordingly before drawing.
        float disp_scale = 1.0f;
        if (ctx.original_width > 0 && ctx.original_height > 0 &&
            (ctx.original_width > output.cols || ctx.original_height > output.rows)) {
            disp_scale = std::min(static_cast<float>(output.cols) / ctx.original_width,
                                  static_cast<float>(output.rows) / ctx.original_height);
        }
        const float x_off = (ctx.original_width > 0)
            ? (output.cols - ctx.original_width * disp_scale) / 2.0f : 0.0f;
        const float y_off = (ctx.original_height > 0)
            ? (output.rows - ctx.original_height * disp_scale) / 2.0f : 0.0f;

        for (size_t i = 0; i < results.size(); ++i) {
            const auto& inst = results[i];

            // Color key: stable track_id when tracking, else detection index.
            // Binding color to identity keeps the same object the same color
            // across frames for both its mask and its box.
            size_t color_key = i;
            int tid = -1;
            if (enable_tracking_ && i < track_ids.size() && track_ids[i] >= 0) {
                tid = track_ids[i];
                color_key = static_cast<size_t>(tid);
            }
            cv::Vec3b color = SEGMENTATION_COLORS[color_key % SEGMENTATION_COLORS.size()];
            cv::Scalar box_color(color[0], color[1], color[2]);
            
            // Draw mask overlay first (so boxes appear on top). The postprocessor
            // zeroes each mask outside its bbox, so blend only within the box ROI
            // (frame space) instead of running full-frame color-mat / addWeighted /
            // copyTo per instance. Output-identical, far cheaper for many objects.
            if (!inst.mask.empty()) {
                cv::Mat binary_mask = convertToBinaryMask(inst.mask);

                if (binary_mask.size() != output.size()) {
                    cv::resize(binary_mask, binary_mask, output.size());
                }

                cv::Rect roi = boxRoiInFrame(inst.box, disp_scale, x_off, y_off,
                                             output.size(), /*margin=*/2);
                if (roi.width > 0 && roi.height > 0) {
                    blendMaskRegion(binary_mask(roi), color, alpha_, output, roi);
                }
            }

            // Draw bounding box and label
            if (show_boxes_ && inst.box.size() >= 4) {
                cv::Point pt1(static_cast<int>(inst.box[0] * disp_scale + x_off), static_cast<int>(inst.box[1] * disp_scale + y_off));
                cv::Point pt2(static_cast<int>(inst.box[2] * disp_scale + x_off), static_cast<int>(inst.box[3] * disp_scale + y_off));
                cv::rectangle(output, pt1, pt2, box_color, line_thickness_);
                
                std::string id_prefix = (tid >= 0) ? ("#" + std::to_string(tid) + " ") : "";
                std::string label = id_prefix + inst.class_name + ": " +
                    std::to_string(static_cast<int>(inst.confidence * 100)) + "%";
                int baseline;
                cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, font_scale_, 1, &baseline);
                cv::putText(output, label, cv::Point(pt1.x, std::max(pt1.y - 5, 15)),
                           cv::FONT_HERSHEY_SIMPLEX, font_scale_, box_color, 1);
            }
        }

        return output;
    }

    void setParameters(int line_thickness = 2,
                       double font_scale = 0.5,
                       float alpha = 0.6f) override {
        line_thickness_ = line_thickness;
        font_scale_ = font_scale;
        alpha_ = alpha;
    }

private:
    int line_thickness_{2};
    double font_scale_{0.5};
    float alpha_{0.4f};
    bool show_boxes_{true};
    bool enable_tracking_{true};
    bool mask_area_order_{false};
    IouTracker tracker_;  // persists across frames for stable per-object colors

    cv::Mat drawAreaOrdered(const cv::Mat& frame,
            const std::vector<InstanceSegmentationResult>& results) {
        if (frame.empty()) return frame.clone();
        std::vector<int> track_ids;
        if (enable_tracking_) {
            std::vector<std::vector<float>> boxes;
            for (const auto& r: results) boxes.push_back(r.box);
            track_ids=tracker_.update(boxes);
        }
        std::vector<size_t> order(results.size());
        std::iota(order.begin(),order.end(),0);
        std::vector<cv::Mat> masks;
        std::vector<int> areas;
        for (const auto& r: results) {
            masks.push_back(r.mask.empty()?cv::Mat():convertToBinaryMask(r.mask));
            areas.push_back(masks.back().empty()?0:cv::countNonZero(masks.back()));
        }
        std::stable_sort(order.begin(),order.end(),[&](size_t a,size_t b) {
            return areas[a]>areas[b];
        });
        cv::Mat overlay=frame.clone();
        for (size_t i:order) {
            if (masks[i].empty()) continue;
            cv::Mat mask=masks[i];
            if (mask.size()!=frame.size())
                cv::resize(mask,mask,frame.size(),0,0,cv::INTER_NEAREST);
            const size_t key=(i<track_ids.size() && track_ids[i]>=0)
                ? static_cast<size_t>(track_ids[i]) : i;
            const auto color=INSTANCE_COLORS[key%INSTANCE_COLORS.size()];
            overlay.setTo(cv::Scalar(color[0],color[1],color[2]),mask);
        }
        cv::Mat output;
        cv::addWeighted(frame,1.0-alpha_,overlay,alpha_,0,output);
        return output;
    }

    /** Convert mask to binary uint8 format. */
    static cv::Mat convertToBinaryMask(const cv::Mat& mask) {
        cv::Mat binary_mask;
        if (mask.type() == CV_32FC1 || mask.type() == CV_64FC1) {
            mask.convertTo(binary_mask, CV_8UC1, 255.0);
            cv::threshold(binary_mask, binary_mask, 127, 255, cv::THRESH_BINARY);
        } else {
            mask.convertTo(binary_mask, CV_8UC1);
        }
        return binary_mask;
    }

    /** Frame-space bbox rectangle (with margin), clamped to the frame. */
    static cv::Rect boxRoiInFrame(const std::vector<float>& box, float scale,
                                  float x_off, float y_off,
                                  const cv::Size& sz, int margin) {
        if (box.size() < 4) return cv::Rect();
        int x1 = static_cast<int>(box[0] * scale + x_off) - margin;
        int y1 = static_cast<int>(box[1] * scale + y_off) - margin;
        int x2 = static_cast<int>(box[2] * scale + x_off) + margin;
        int y2 = static_cast<int>(box[3] * scale + y_off) + margin;
        x1 = std::max(0, x1);
        y1 = std::max(0, y1);
        x2 = std::min(sz.width, x2);
        y2 = std::min(sz.height, y2);
        if (x2 <= x1 || y2 <= y1) return cv::Rect();
        return cv::Rect(x1, y1, x2 - x1, y2 - y1);
    }

    /** Blend a color into target(roi) where mask_roi > 0 (mask_roi covers roi). */
    static void blendMaskRegion(const cv::Mat& mask_roi, const cv::Vec3b& color,
                                float alpha, cv::Mat& target, const cv::Rect& roi) {
        cv::Mat tgt = target(roi);
        cv::Mat color_mat(tgt.size(), CV_8UC3, cv::Scalar(color[0], color[1], color[2]));
        cv::Mat blended;
        cv::addWeighted(tgt, 1.0 - alpha, color_mat, alpha, 0, blended);
        blended.copyTo(tgt, mask_roi);
    }
};

}  // namespace dxapp

#endif  // SEGMENTATION_VISUALIZER_HPP
