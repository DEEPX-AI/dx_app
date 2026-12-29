/**
 * Original-image binary mask using the Python full-resolution operation order.
 * FastSAM uses this exact path; generic YOLO retains its ROI optimization.
 */
#ifndef DXAPP_ORIGINAL_INSTANCE_MASK_HPP
#define DXAPP_ORIGINAL_INSTANCE_MASK_HPP
#include <algorithm>
#include <cmath>
#include <vector>
#include <opencv2/opencv.hpp>
#include "common/base/i_processor.hpp"
namespace dxapp {
inline cv::Mat originalInstanceMask(const std::vector<float>& coefs,
    const float* proto, int channels, int height, int width,
    float x1, float y1, float x2, float y2, int input_w, int input_h,
    const PreprocessContext& ctx) {
    if (ctx.original_width <= 0 || ctx.original_height <= 0) return {};
    cv::Mat out = cv::Mat::zeros(ctx.original_height, ctx.original_width, CV_8UC1);
    if (!proto || channels <= 0 || height <= 0 || width <= 0 ||
        input_w <= 0 || input_h <= 0 || coefs.size() != static_cast<size_t>(channels) ||
        !std::isfinite(ctx.scale) || ctx.scale <= 0 ||
        !std::isfinite(x1) || !std::isfinite(y1) || !std::isfinite(x2) || !std::isfinite(y2))
        return out;
    // Clamp in float first to keep integer conversion safe, then truncate,
    // matching Python int(box_coordinate), followed by bounds clipping.
    auto bound = [](float v, int limit) {
        return static_cast<int>(std::max(0.0f, std::min(v, static_cast<float>(limit))));
    };
    const int left=bound(x1,input_w), top=bound(y1,input_h);
    const int right=bound(x2,input_w), bottom=bound(y2,input_h);
    if (right<=left || bottom<=top) return out;
    const int plane=height*width;
    cv::Mat prob(height,width,CV_32FC1);
    for (int y=0;y<height;++y) {
        float* row=prob.ptr<float>(y);
        for (int x=0;x<width;++x) {
            float value=0;
            for (int c=0;c<channels;++c) value+=coefs[c]*proto[c*plane+y*width+x];
            row[x]=1.0f/(1.0f+std::exp(-value));
        }
    }
    cv::Mat full;
    cv::resize(prob,full,cv::Size(input_w,input_h),0,0,cv::INTER_LINEAR);
    cv::Mat cropped=cv::Mat::zeros(input_h,input_w,CV_32FC1);
    const cv::Rect box(left,top,right-left,bottom-top);
    full(box).copyTo(cropped(box));
    cv::Mat unpadded=cropped;
    if (ctx.pad_x>0 || ctx.pad_y>0 || ctx.pad_edge) {
        const int px=std::max(0,ctx.pad_x), py=std::max(0,ctx.pad_y);
        // nearbyint uses nearest-even, matching Python round for half ties.
        const int uw=static_cast<int>(std::min(static_cast<double>(input_w),
            std::nearbyint(ctx.original_width*static_cast<double>(ctx.scale))));
        const int uh=static_cast<int>(std::min(static_cast<double>(input_h),
            std::nearbyint(ctx.original_height*static_cast<double>(ctx.scale))));
        const int rw=std::min(uw,input_w-px), rh=std::min(uh,input_h-py);
        if (rw<=0 || rh<=0) return out;
        unpadded=cropped(cv::Rect(px,py,rw,rh));
    }
    cv::Mat resized;
    cv::resize(unpadded,resized,out.size(),0,0,cv::INTER_LINEAR);
    cv::compare(resized,0.5,out,cv::CMP_GT);
    return out;
}
} // namespace dxapp
#endif
