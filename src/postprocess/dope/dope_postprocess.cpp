#include "dope_postprocess.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

constexpr int DOPEPostProcess::NUM_BELIEFS;

DOPEPostProcess::DOPEPostProcess() : input_width_(640), input_height_(480) {}

DOPEPostProcess::DOPEPostProcess(int input_w, int input_h)
    : input_width_(input_w), input_height_(input_h) {}

// 3x3 belief-weighted sub-pixel centroid refinement around (iy, ix).
// Mirrors DopeDecode._subpixel() from dx-modelzoo dope/custom_ops.py.
static std::pair<float, float> subpixel_refine(const float *hm, int h, int w,
                                               int iy, int ix) {
    const int y0 = std::max(iy - 1, 0), y1 = std::min(iy + 2, h);
    const int x0 = std::max(ix - 1, 0), x1 = std::min(ix + 2, w);
    float s = 0.0f, cx = 0.0f, cy = 0.0f;
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            const float v = std::max(0.0f, hm[y * w + x]);
            s += v;
            cx += v * static_cast<float>(x);
            cy += v * static_cast<float>(y);
        }
    }
    if (s <= 1e-9f)
        return {static_cast<float>(ix), static_cast<float>(iy)};
    return {cx / s, cy / s};
}

DopeResult DOPEPostProcess::postprocess(const dxrt::TensorPtrs &outputs) {
    if (outputs.empty()) {
        throw std::runtime_error("DOPEPostProcess: no output tensors");
    }

    // dxrt returns a single merged tensor [1, 25, H, W]:
    //   channels  0– 8: 9 belief maps (8 vertices + centroid) — conv2d_84
    //   channels  9–24: 16 affinity fields                    — conv2d_91
    //   (unused)
    const auto &t0 = outputs[0];
    const auto &shape = t0->shape();

    int total_ch, hm_h, hm_w;
    if (shape.size() == 4) {
        total_ch = static_cast<int>(shape[1]);
        hm_h = static_cast<int>(shape[2]);
        hm_w = static_cast<int>(shape[3]);
    } else if (shape.size() == 3) {
        total_ch = static_cast<int>(shape[0]);
        hm_h = static_cast<int>(shape[1]);
        hm_w = static_cast<int>(shape[2]);
    } else {
        throw std::runtime_error("DOPEPostProcess: unexpected tensor rank");
    }

    if (total_ch < NUM_BELIEFS) {
        throw std::runtime_error(
            "DOPEPostProcess: output has fewer than 9 channels");
    }

    const float *data = static_cast<const float *>(t0->data());
    const int plane = hm_h * hm_w;

    DopeResult result;
    result.peaks.reserve(NUM_BELIEFS);

    for (int k = 0; k < NUM_BELIEFS; ++k) {
        const float *hm = data + k * plane;
        const int flat_idx =
            static_cast<int>(std::max_element(hm, hm + plane) - hm);
        const int iy = flat_idx / hm_w;
        const int ix = flat_idx % hm_w;
        // Sub-pixel refinement: 3x3 belief-weighted centroid
        const std::pair<float, float> refined =
            subpixel_refine(hm, hm_h, hm_w, iy, ix);
        const float rfx = refined.first;
        const float rfy = refined.second;
        // +0.5 pixel-center offset → heatmap-space coords (not yet image-space)
        result.peaks.emplace_back(rfx + 0.5f, rfy + 0.5f, hm[flat_idx]);
    }

    return result;
}

#include <cstdlib>
#include <limits>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

namespace {
std::vector<DopePeak> local_peaks(const float *p, int h, int w) {
    cv::Mat plane(h, w, CV_32F, const_cast<float *>(p)), smooth, maximum;
    cv::GaussianBlur(plane, smooth, cv::Size(), 3, 3, cv::BORDER_REFLECT);
    cv::dilate(smooth, maximum, cv::Mat::ones(3, 3, CV_8U));
    std::vector<DopePeak> found;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            if (smooth.at<float>(y, x) < maximum.at<float>(y, x) ||
                smooth.at<float>(y, x) <= .01f || p[y * w + x] < .1f)
                continue;
            double sx = 0, sy = 0, total = 0;
            for (int yy = std::max(0, y - 5); yy < std::min(h, y + 6); ++yy)
                for (int xx = std::max(0, x - 5); xx < std::min(w, x + 6);
                     ++xx) {
                    const double v = std::max(0.f, p[yy * w + xx]);
                    total += v;
                    sx += v * xx;
                    sy += v * yy;
                }
            found.emplace_back((total > 1e-9 ? sx / total : x) + .5,
                               (total > 1e-9 ? sy / total : y) + .5,
                               p[y * w + x]);
        }
    return found;
}
cv::Mat read_matrix(const cv::FileNode &node) {
    if (!node.isSeq() || node.size() != 3)
        throw std::runtime_error("DOPE camera_matrix must be 3x3");
    cv::Mat k(3, 3, CV_64F);
    int r = 0;
    for (auto row : node) {
        if (!row.isSeq() || row.size() != 3)
            throw std::runtime_error("DOPE camera_matrix must be 3x3");
        int c = 0;
        for (auto v : row)
            k.at<double>(r, c++) = double(v);
        ++r;
    }
    return k;
}
} // namespace

std::vector<DopePoseResult> dope_group_maps(const float *raw, int h, int w) {
    if (!raw || h <= 0 || w <= 0)
        throw std::runtime_error("DOPE invalid tensor");
    std::vector<DopePeak> candidates[9];
    const int plane = h * w;
    for (int c = 0; c < 9; ++c)
        candidates[c] = local_peaks(raw + c * plane, h, w);
    std::vector<DopePoseResult> out;
    for (const auto &center : candidates[8]) {
        DopePoseResult item;
        item.peaks.resize(9);
        item.valid.assign(9, 0);
        item.peaks[8] = center;
        item.valid[8] = 1;
        out.push_back(std::move(item));
    }
    for (int c = 0; c < 8; ++c)
        for (const auto &p : candidates[c]) {
            const int x = std::min(w - 1, std::max(0, int(p.x))),
                      y = std::min(h - 1, std::max(0, int(p.y)));
            double ax = raw[(9 + 2 * c) * plane + y * w + x],
                   ay = raw[(10 + 2 * c) * plane + y * w + x];
            const double norm = std::hypot(ax, ay);
            if (norm < 1e-9)
                continue;
            ax /= norm;
            ay /= norm;
            int best = -1;
            double best_distance = std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < out.size(); ++i) {
                const auto &center = out[i].peaks[8];
                const double dx = center.x - p.x, dy = center.y - p.y,
                             d = std::hypot(dx, dy);
                if (d > 1e-9 && std::hypot(dx / d - ax, dy / d - ay) < .5 &&
                    d < best_distance) {
                    best = int(i);
                    best_distance = d;
                }
            }
            if (best >= 0 && (!out[best].valid[c] ||
                              p.confidence > out[best].peaks[c].confidence)) {
                out[best].peaks[c] = p;
                out[best].valid[c] = 1;
            }
        }
    for (auto &item : out)
        for (int i = 0; i < 9; ++i) {
            item.peaks[i].x /= w;
            item.peaks[i].y /= h;
        }
    return out;
}

void dope_solve_pose(DopePoseResult &result, int image_width, int image_height,
                     bool solve_pnp) {
    result.has_pose = false;
    result.R.release();
    result.t.release();
    result.rvec.release();
    result.camera_matrix.release();
    result.distortion.release();
    if (image_width <= 0 || image_height <= 0)
        throw std::runtime_error("DOPE image dimensions must be positive");
    const char *path = std::getenv("DOPE_CAMERA_CONFIG");
    result.pose_status = "unavailable_no_calibration";
    if (path && *path) {
        cv::FileStorage fs(path, cv::FileStorage::READ);
        if (!fs.isOpened())
            throw std::runtime_error("DOPE cannot open calibration JSON");
        cv::FileNode cfg = fs.root();
        if (!cfg["camera"].empty())
            cfg = cfg["camera"];
        auto node = cfg["camera_matrix"];
        if (node.empty())
            node = cfg["intrinsics"];
        cv::Mat K = read_matrix(node);
        if (!cv::checkRange(K) || K.at<double>(0, 0) <= 0 ||
            K.at<double>(1, 1) <= 0 || std::abs(K.at<double>(2, 0)) > 1e-9 ||
            std::abs(K.at<double>(2, 1)) > 1e-9 ||
            std::abs(K.at<double>(2, 2) - 1) > 1e-9)
            throw std::runtime_error("DOPE invalid calibrated camera matrix");
        auto dn = cfg["distortion"];
        if (dn.empty())
            dn = cfg["dist_coeffs"];
        std::vector<double> ds;
        if (dn.empty())
            ds.assign(4, 0);
        else
            for (auto v : dn)
                ds.push_back(double(v));
        if (ds.size() != 4 && ds.size() != 5 && ds.size() != 8 &&
            ds.size() != 12 && ds.size() != 14)
            throw std::runtime_error("DOPE invalid distortion length");
        cv::Mat dist(ds, true);
        if (!cv::checkRange(dist))
            throw std::runtime_error("DOPE invalid distortion");
        const double rw = cfg["width"].empty() ? image_width
                                               : double(cfg["width"]),
                     rh = cfg["height"].empty() ? image_height
                                                : double(cfg["height"]);
        if (!std::isfinite(rw) || !std::isfinite(rh) || rw <= 0 || rh <= 0 ||
            image_width <= 0 || image_height <= 0)
            throw std::runtime_error("DOPE invalid camera dimensions");
        K.row(0) *= image_width / rw;
        K.row(1) *= image_height / rh;
        result.camera_matrix = K;
        result.distortion = dist;
        result.pose_status = "calibrated";
    }
    if (result.valid.size() != 9 ||
        std::find(result.valid.begin(), result.valid.end(), 0) !=
            result.valid.end()) {
        result.pose_status = "incomplete_cuboid";
        return;
    }
    if (!solve_pnp) {
        result.pose_status = "disabled";
        return;
    }
    if (result.camera_matrix.empty())
        return;
    const double w = 14.860799789428711 / 2, h = 4.3368000984191895 / 2,
                 d = 6.4513998031616211 / 2;
    const std::vector<cv::Point3d> obj = {
        {w, -h, d},   {-w, -h, d}, {-w, h, d}, {w, h, d}, {w, -h, -d},
        {-w, -h, -d}, {-w, h, -d}, {w, h, -d}, {0, 0, 0}};
    std::vector<cv::Point2d> pts;
    for (const auto &p : result.peaks)
        pts.emplace_back(p.x * image_width, p.y * image_height);
    cv::Mat r, t;
    if (!cv::solvePnP(obj, pts, result.camera_matrix, result.distortion, r, t,
                      false, cv::SOLVEPNP_EPNP) ||
        !cv::checkRange(t) || t.at<double>(2) <= 0) {
        result.pose_status = "pnp_failed";
        return;
    }
    cv::Mat R;
    cv::Rodrigues(r, R);
    for (const auto &p : obj)
        if (R.at<double>(2, 0) * p.x + R.at<double>(2, 1) * p.y +
                R.at<double>(2, 2) * p.z + t.at<double>(2) <=
            0) {
            result.pose_status = "pnp_failed";
            return;
        }
    result.R = R;
    result.t = t;
    result.rvec = r;
    result.has_pose = true;
}
