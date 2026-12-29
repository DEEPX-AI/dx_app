#ifndef ANOMALY_POSTPROCESS_H
#define ANOMALY_POSTPROCESS_H

#include <dxrt/dxrt_api.h>

#include <string>
#include <vector>

/**
 * @brief Anomaly-detection result at the feature-map resolution
 *
 * The map is not resized to the input image: this library has no OpenCV, so the
 * caller resizes it and clips it to 0..1 (the Python examples use cv2.resize with
 * INTER_LINEAR).
 */
struct AnomalyMapResult {
    std::vector<float> anomaly_map;  // H x W row-major, frame-relative
    int width{0};
    int height{0};
    float score{0.0f};
    int channels{0};

    AnomalyMapResult() = default;
    ~AnomalyMapResult() = default;
};

/**
 * @brief EfficientAD anomaly map from its teacher, student and autoencoder
 *
 * Input: three float feature maps, (1, C, H, W) or (1, H, W, C) - a 2C-channel
 * student plus a C-channel teacher and autoencoder. `roles` names them in arrival
 * order; when it does not name all three, the widest map is the student and the
 * other two are the teacher and the autoencoder as they arrive.
 *
 *   st    = mean_c((teacher - student[:C])^2)
 *   ae    = mean_c((autoencoder - student[C:])^2)
 *   map   = st_weight * norm(st) + ae_weight * norm(ae)   (norm: per-frame min-max)
 *   score = percentile(st_weight * st + ae_weight * ae, score_percentile)
 *
 * Same computation as EfficientADPostprocessor in the Python and C++ examples.
 * The score is frame-comparable for this model set only: the published EfficientAD
 * score divides by training-set quantiles that a .dxnn does not carry.
 */
class EfficientADPostProcess {
   private:
    std::vector<std::string> roles_;
    float st_weight_{0.5f};
    float ae_weight_{0.5f};
    float score_percentile_{99.0f};
    bool calibrated_{false};
    double q_st_start_{0.0}, q_st_end_{1.0}, q_ae_start_{0.0}, q_ae_end_{1.0};
    int map_width_{0}, map_height_{0};

   public:
    /**
     * @brief Constructor
     * @param roles Output roles in arrival order ("student", "teacher", "autoencoder")
     * @param st_weight Weight of the student-teacher branch
     * @param ae_weight Weight of the autoencoder branch
     * @param score_percentile Percentile of the raw combination reported as score,
     *        in [0, 100]; anything else throws std::invalid_argument
     */
    explicit EfficientADPostProcess(std::vector<std::string> roles = {},
                                    float st_weight = 0.5f, float ae_weight = 0.5f,
                                    float score_percentile = 99.0f);
    ~EfficientADPostProcess() = default;

    /**
     * @brief Switch to the reference implementation's scoring
     *
     * The four quantiles of a calibration file (scripts/calibrate_efficientad.py).
     * With them each branch is scaled so the good images' 90 % point is 0 and their
     * 99.5 % point is 0.1, the map is the weighted sum of the two at feature
     * resolution (not normalised per frame, not clipped), and the score is its
     * largest cell. Each end must be above its start, or std::invalid_argument.
     *
     * map_width / map_height: the size of the map the calibrated models give (the
     * file's map_width / map_height). A map of another size comes from other model
     * files -- the Model Zoo's untrained ones give 64x64 -- and is scored as without
     * a calibration. 0 applies the calibration to every map.
     */
    void set_calibration(double q_st_start, double q_st_end, double q_ae_start,
                         double q_ae_end, int map_width = 0, int map_height = 0);
    bool is_calibrated() const { return calibrated_; }

    AnomalyMapResult postprocess(const dxrt::TensorPtrs& outputs);

    const std::vector<std::string>& get_roles() const { return roles_; }
    float get_score_percentile() const { return score_percentile_; }
};

/**
 * @brief Feature-response map of a single anomaly network (PatchCore backbone)
 *
 * Input: the first float (1, C, H, W) or (1, H, W, C) map in the outputs.
 * map = per-pixel L2 norm across channels, min-max normalised to 0..1.
 * score = score_percentile of that map at feature resolution. It is a relative
 * severity, not a PatchCore distance: for that see PatchCoreEmbeddingPostProcess.
 * The Python example recomputes it on the map resized to the image.
 */
class AnomalyFeaturePostProcess {
   private:
    float score_percentile_{99.0f};

   public:
    /**
     * @brief Constructor
     * @param score_percentile Percentile of the normalised map reported as score,
     *        in [0, 100]; anything else throws std::invalid_argument
     */
    explicit AnomalyFeaturePostProcess(float score_percentile = 99.0f);
    ~AnomalyFeaturePostProcess() = default;

    AnomalyMapResult postprocess(const dxrt::TensorPtrs& outputs);

    float get_score_percentile() const { return score_percentile_; }
};

/**
 * @brief PatchCore patch embeddings of one frame
 */
struct PatchEmbeddingResult {
    std::vector<float> embedding;  // rows x dim, row-major over the grid
    int rows{0};                   // grid_height * grid_width
    int dim{0};                    // layer2 channels + layer3 channels / 2
    int grid_height{0};
    int grid_width{0};
};

/**
 * @brief PatchCore patch embedding: backbone features -> one vector per patch
 *
 * Input: the two float (1, C, H, W) feature maps of the PatchCore backbone,
 * layer2 (the finer grid) and layer3. Follows amazon-science/patchcore-inspection
 * (patchsize 3, 1024/1024 dimensions), whose pooling chain reduces to
 *   first half   layer2, per channel: a 3x3 sum weighted 0.1 (0.2 at the centre)
 *   second half  layer3: the mean of adjacent channel pairs, a 3x3 mean,
 *                bilinear to layer2's grid (half-pixel centres)
 * both zero padded. The anomaly score is the squared distance of each row to its
 * nearest row of a memory bank of good images; that lookup needs the bank file
 * and stays with the caller (PatchCorePostprocessor.score_embedding in Python).
 */
class PatchCoreEmbeddingPostProcess {
   public:
    PatchCoreEmbeddingPostProcess() = default;
    ~PatchCoreEmbeddingPostProcess() = default;

    PatchEmbeddingResult postprocess(const dxrt::TensorPtrs& outputs);
};

#endif  // ANOMALY_POSTPROCESS_H
