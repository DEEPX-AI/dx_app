#ifndef DOPE_HOPE_KETCHUP_480X640_FACTORY_HPP
#define DOPE_HOPE_KETCHUP_480X640_FACTORY_HPP
#include "common/base/i_factory.hpp"
#include "common/config/model_config.hpp"
#include "common/processors/simple_resize_preprocessor.hpp"
#include "dope_postprocess.h"
#include <opencv2/calib3d.hpp>
namespace dxapp {
namespace v_dope_hope_ketchup_480x640 {
class DopePostprocessorWrapper : public IPostprocessor<PoseResult> {
  public:
    DopePostprocessorWrapper(int, int, bool solve = true, double threshold = 0)
        : solve_(solve), threshold_(threshold) {}

  private:
    bool solve_;
    double threshold_;

  public:
    std::vector<PoseResult> process(const dxrt::TensorPtrs &outputs,
                                    const PreprocessContext &ctx) override {
        if (outputs.empty())
            throw std::runtime_error("DOPE missing output");
        const auto &t = outputs[0];
        const auto &s = t->shape();
        int h, w;
        if (s.size() == 4 && s[0] == 1 && s[1] == 25) {
            h = s[2];
            w = s[3];
        } else if (s.size() == 3 && s[0] == 25) {
            h = s[1];
            w = s[2];
        } else
            throw std::runtime_error("DOPE requires [1,25,H,W]");
        auto groups =
            dope_group_maps(static_cast<const float *>(t->data()), h, w);
        std::vector<PoseResult> results;
        // Validate explicit calibration even when no belief peaks are found.
        if (groups.empty()) {
            DopePoseResult empty;
            dope_solve_pose(empty, ctx.original_width, ctx.original_height);
        }
        for (auto &g : groups) {
            if (g.peaks[8].confidence < threshold_)
                continue;
            dope_solve_pose(g, ctx.original_width, ctx.original_height, solve_);
            PoseResult p;
            p.confidence = g.peaks[8].confidence;
            p.dope_pose_status = g.pose_status;
            p.dope_valid = g.valid;
            p.dope_R = g.R;
            p.dope_t = g.t;
            p.dope_camera_matrix = g.camera_matrix;
            p.dope_distortion = g.distortion;
            for (const auto &k : g.peaks)
                p.keypoints.emplace_back(k.x * ctx.original_width,
                                         k.y * ctx.original_height,
                                         k.confidence);
            if (g.has_pose) {
                const double a = 14.860799789428711 / 2,
                             b = 4.3368000984191895 / 2,
                             c = 6.4513998031616211 / 2;
                const std::vector<cv::Point3d> obj = {
                    {a, -b, c},  {-a, -b, c}, {-a, b, c},
                    {a, b, c},   {a, -b, -c}, {-a, -b, -c},
                    {-a, b, -c}, {a, b, -c},  {0, 0, 0}};
                cv::projectPoints(obj, g.rvec, g.t, g.camera_matrix,
                                  g.distortion, p.dope_projected);
            }
            results.push_back(std::move(p));
        }
        return results;
    }
    std::string getModelName() const override { return "DOPE Hope-Ketchup"; }
};
class DopeCuboidVisualizer : public IVisualizer<PoseResult> {
  public:
    cv::Mat draw(const cv::Mat &image, const std::vector<PoseResult> &results,
                 const PreprocessContext &) override {
        cv::Mat out = image.clone();
        bool pose = false;
        const int edges[][2] = {{1, 0}, {0, 3}, {3, 2}, {2, 1}, {5, 4},
                                {4, 7}, {7, 6}, {6, 5}, {2, 6}, {1, 5},
                                {3, 7}, {0, 4}, {0, 5}, {1, 4}};
        for (const auto &p : results) {
            pose = pose || !p.dope_R.empty();
            std::vector<cv::Point2d> points;
            for (size_t i = 0; i < p.keypoints.size(); ++i) {
                const auto &k = p.keypoints[i];
                points.emplace_back(k.x, k.y);
                if (i < p.dope_valid.size() && p.dope_valid[i])
                    cv::circle(out, cv::Point(k.x, k.y), 4,
                               cv::Scalar(255, 0, 255), -1, cv::LINE_AA);
            }
            const bool projected = p.dope_projected.size() == 9;
            if (projected)
                points = p.dope_projected;
            for (const auto &e : edges)
                if (points.size() == 9 &&
                    (projected || (p.dope_valid[e[0]] && p.dope_valid[e[1]])))
                    cv::line(out, points[e[0]], points[e[1]],
                             cv::Scalar(0, 255, 0), 2, cv::LINE_AA);
        }
        cv::putText(
            out, pose ? "DOPE calibrated pose" : "DOPE 2D - pose unavailable",
            cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, .8,
            cv::Scalar(0, 255, 255), 2);
        return out;
    }
    void setParameters(int, double, float) override {}
};
class DopeFactory : public IPoseFactory {
    bool solve_{true};
    double threshold_{0};

  public:
    PreprocessorPtr createPreprocessor(int w, int h) override {
        return std::make_unique<SimpleResizePreprocessor>(w, h);
    }
    PostprocessorPtr<PoseResult> createPostprocessor(int w, int h,
                                                     bool = false) override {
        return std::make_unique<DopePostprocessorWrapper>(w, h, solve_,
                                                          threshold_);
    }
    VisualizerPtr<PoseResult> createVisualizer() override {
        return std::make_unique<DopeCuboidVisualizer>();
    }
    void loadConfig(const dxapp::ModelConfig &config) override {
        solve_ = config.get<bool>("solve_pnp", true);
        threshold_ = config.get<double>("conf_threshold", 0.0);
        if (config.get<std::string>("focal_length", "null") != "null")
            throw std::runtime_error(
                "DOPE requires full calibrated K, not focal_length");
        const auto &arrays = config.rawArrays();
        auto it = arrays.find("object_size_cm");
        if (it != arrays.end()) {
            cv::FileStorage fs("{\"size\":" + it->second + "}",
                               cv::FileStorage::READ | cv::FileStorage::MEMORY |
                                   cv::FileStorage::FORMAT_JSON);
            auto a = fs["size"];
            const double expected[] = {14.860799789428711, 4.3368000984191895,
                                       6.4513998031616211};
            if (a.size() != 3)
                throw std::runtime_error(
                    "DOPE supports only fixed Ketchup dimensions");
            int i = 0;
            for (auto v : a)
                if (!std::isfinite(double(v)) || std::abs(double(v) - expected[i++]) > 1e-6)
                    throw std::runtime_error(
                        "DOPE supports only fixed Ketchup dimensions");
        }
    }
    std::string getModelName() const override {
        return "dope-hope-ketchup_480x640";
    }
    std::string getTaskType() const override {
        return "object_pose_estimation";
    }
};
}  // namespace v_dope_hope_ketchup_480x640
}  // namespace dxapp
#endif // DOPE_HOPE_KETCHUP_480X640_FACTORY_HPP
