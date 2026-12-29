/**
 * @file restoration_runner.hpp
 * @brief Synchronous image restoration runner using factory pattern
 *
 * Provides a generic runner that accepts any IRestorationFactory implementation.
 */

#ifndef RESTORATION_RUNNER_HPP
#define RESTORATION_RUNNER_HPP

#include <dxrt/dxrt_api.h>
#include <chrono>
#include <cxxopts.hpp>
#include <thread>
#include <iomanip>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <opencv2/opencv.hpp>
#include <tuple>
#include <vector>

#include "common/base/i_factory.hpp"
#include "common/utility/colorspace.hpp"
#include "common/utility/common_util.hpp"
#include "common/utility/progress.hpp"
#include "common/utility/display_pump.hpp"
#include "common/utility/sr_tiling.hpp"
#include "common/utility/run_dir.hpp"
#include "common/utility/verify_serialize.hpp"
#include "sync_detection_runner.hpp"

namespace dxapp {

template <typename FactoryT>
class SyncRestorationRunner {
    bool verbose_ = false;
    /// Tile layout for the current frame, produced by srtiling::planTiles.
    std::vector<dxapp::srtiling::TilePlan> tile_plans_;
    /// Tile halo sources; -1 = not given. See srtiling::resolveHaloFrom.
    int cli_halo_ = -1;   ///< --sr-tile-halo (bound directly by parseCommandLine)
    int cfg_halo_ = -1;   ///< config.json "sr_tile_halo"
    int sr_halo_ = 0;     ///< resolved halo (0 is a valid value, hence the flag)
    bool sr_halo_resolved_ = false;
    bool tiling_logged_ = false;  ///< tiles-per-frame line is printed once per run

public:
    explicit SyncRestorationRunner(std::unique_ptr<FactoryT> factory)
        : factory_(std::move(factory)) {}

    int run(int argc, char* argv[]) {
        DXRT_TRY_CATCH_BEGIN
        installSignalHandlers();
        int processCount = 0;

        CommandLineArgs args = parseCommandLine(argc, argv);
        verbose_ = args.verbose;

        if (verbose_) {
            std::cout << "[DXAPP] [INFO] --show-log: This task produces image-based output. "
                         "Use --save or display mode to view results." << std::endl;
        }
        // Apply default sample image if no input specified
        if (args.imageFilePath.empty() && args.videoFile.empty() && args.cameraIndex < 0 && args.rtspUrl.empty()) {
            args.imageFilePath = dxapp::getDefaultSampleImage(factory_->getTaskType(),
                                                             factory_->getModelName());
            std::cout << "[DXAPP] [INFO] No input specified. Using default sample: " << args.imageFilePath << std::endl;
        }
        dxapp::resolveAndValidateModel(args.modelPath, argv[0]);
        validateArguments(args);

        std::vector<std::string> imageFiles;
        bool is_image = !args.imageFilePath.empty();
        int loopTest = args.loopTest;
        if (is_image) {
            auto result = processImagePath(args.imageFilePath, loopTest);
            imageFiles = result.first;
            loopTest = result.second;
        } else if (loopTest == -1) {
            loopTest = 1;
        }

        model_path_ = args.modelPath;
        dxrt::InferenceOption io;
        dxapp::ApplyDeviceSelection(io);
        dxrt::InferenceEngine ie(args.modelPath, io);

        if (!dxapp::minversionforRTandCompiler(&ie)) {
            return -1;
        }

        auto input_shape = ie.GetInputs().front().shape();
        int input_height, input_width;
        parseInputShape(input_shape, input_width, input_height);

        // Detect input layout and channels
        bool is_nhwc = isInputNHWC(input_shape);
        int input_channels = 1;
        if (input_shape.size() >= 4) {
            input_channels = static_cast<int>(is_nhwc ? input_shape[3] : input_shape[1]);
        }

        // Detect if model expects float input (e.g. Zero-DCE)
        bool is_float_input = (ie.GetInputs().front().type() == dxrt::DataType::FLOAT);

        // Load model configuration if provided
        if (!args.configPath.empty()) {
            dxapp::ModelConfig config(args.configPath);
            cfg_halo_ = config.get<int>("sr_tile_halo", -1);
            factory_->loadConfig(config);
        }

        auto preprocessor = factory_->createPreprocessor(input_width, input_height);
        auto postprocessor = factory_->createPostprocessor(input_width, input_height);
        auto visualizer = factory_->createVisualizer();

        std::cout << "[DXAPP] [INFO] Task: " << factory_->getTaskType() << std::endl;
        std::cout << "[DXAPP] [INFO] Model loaded: " << args.modelPath << std::endl;
        std::cout << "[DXAPP] [INFO] Model input size (WxH): " << input_width << "x" << input_height << std::endl;
        std::cout << std::endl;

        SyncProfilingMetrics metrics;
        cv::VideoCapture video;
        cv::VideoWriter writer;
        std::string run_dir;
        std::string video_save_path;

        if (!is_image) {
            if (!openVideoCapture(video, args)) {
                std::cerr << "[DXAPP] [ERROR] Failed to open input source." << std::endl;
                return -1;
            }

            auto frame_width = static_cast<int>(video.get(cv::CAP_PROP_FRAME_WIDTH));
            auto frame_height = static_cast<int>(video.get(cv::CAP_PROP_FRAME_HEIGHT));
            double fps = video.get(cv::CAP_PROP_FPS);
            auto total_frames = static_cast<int>(video.get(cv::CAP_PROP_FRAME_COUNT));

            std::string source_info;
            if (args.cameraIndex >= 0) {
                source_info = "Camera index: " + std::to_string(args.cameraIndex);
            } else if (!args.rtspUrl.empty()) {
                source_info = "RTSP URL: " + args.rtspUrl;
            } else {
                source_info = "Video file: " + args.videoFile;
                std::cout << "loopTest is set to 1 when a video file is provided." << std::endl;
                loopTest = 1;
            }

            if (args.verbose) {
                std::cout << "[DXAPP] [INFO] " << source_info << std::endl;
                std::cout << "[DXAPP] [INFO] Input source resolution (WxH): " << frame_width << "x" << frame_height << std::endl;
                std::cout << "[DXAPP] [INFO] Input source FPS: " << std::fixed << std::setprecision(2) << fps << std::endl;
            }
            if (!args.videoFile.empty()) {
                if (args.verbose) {
                    std::cout << "[DXAPP] [INFO] Total frames: " << total_frames << std::endl;
                }
            }
            std::cout << std::endl;

            if (args.saveMode || args.dumpTensors) {  // --dump-tensors needs the run directory too
                std::string run_name;
                if (args.cameraIndex >= 0) run_name = "camera" + std::to_string(args.cameraIndex);
                else if (!args.rtspUrl.empty()) run_name = "rtsp";
                else run_name = fs::path(args.videoFile).stem().string();
                std::string input_src = buildInputSourceString(
                    args.imageFilePath, args.videoFile, args.cameraIndex, args.rtspUrl);
                run_dir = makeRunDir(args.saveDir, factory_->getModelName() + "_sync",
                                     "stream", run_name);
                fs::create_directories(run_dir);
                writeRunInfo(run_dir, argv[0], args.modelPath, input_src);

                if (args.saveMode) writer = initVideoWriter(
                    run_dir, fps > 0 ? fps : 30.0,
                    cv::Size(SHOW_WINDOW_SIZE_W, SHOW_WINDOW_SIZE_H),
                    video_save_path);
                if (args.saveMode && !writer.isOpened()) {
                    std::cerr << "[DXAPP] [ERROR] Failed to open video writer." << std::endl;
                    return -1;
                }
            }
        }

        std::cout << "[DXAPP] [INFO] Starting inference..." << std::endl;
        if (args.no_display) {
            std::cout << "Processing... Only FPS will be displayed." << std::endl;
        }

        cv::Mat display_image;

        // Image mode: create run_dir when saving
        if (is_image && (args.saveMode || args.dumpTensors)) {
            std::string run_kind = fs::is_directory(args.imageFilePath) ? "image-dir" : "image";
            std::string run_name = fs::path(args.imageFilePath).filename().string();
            std::string input_src = buildInputSourceString(
                args.imageFilePath, args.videoFile, args.cameraIndex, args.rtspUrl);
            run_dir = makeRunDir(args.saveDir, factory_->getModelName() + "_sync",
                                 run_kind, run_name);
            fs::create_directories(run_dir);
            writeRunInfo(run_dir, argv[0], args.modelPath, input_src);
        }

        std::string dumpTensorsBaseDir;
        if (args.dumpTensors && !is_image && !run_dir.empty()) {
            dumpTensorsBaseDir = run_dir + "/dump_tensors";
            fs::create_directories(dumpTensorsBaseDir);
            if (args.verbose) {
                std::cout << "[DXAPP] [INFO] Dumping tensors to: " << dumpTensorsBaseDir << std::endl;
            }
        }

        auto s_time = std::chrono::high_resolution_clock::now();

        if (is_image) {
            processImageFrames(imageFiles, loopTest, display_image,
                               ie, *preprocessor, *postprocessor, *visualizer, metrics,
                               processCount, writer, args.no_display, args.saveMode,
                               input_channels, is_float_input, is_nhwc,
                               run_dir, args.dumpTensors);
        } else {
            processVideoFrames(video, display_image,
                               ie, *preprocessor, *postprocessor, *visualizer, metrics,
                               processCount, writer, args.no_display, args.saveMode,
                               input_channels, is_float_input, is_nhwc,
                               loopTest, args.videoFile,
                               dumpTensorsBaseDir);
        }

        auto e_time = std::chrono::high_resolution_clock::now();
        double total_time = std::chrono::duration<double>(e_time - s_time).count();

        if (g_interrupted().load()) {
            std::cout << "\n[DXAPP] [INFO] Interrupted by user (Ctrl+C)" << std::endl;
        }
        if (writer.isOpened()) {
            writer.release();
            if (!video_save_path.empty() && processCount > 0) {
                if (args.verbose) {
                    std::cout << "\n[DXAPP] [INFO] Saved output video: " << fs::absolute(video_save_path).string() << std::endl;
                }
            }
        }

        printPerformanceSummary(metrics, processCount, total_time, !args.no_display, args.saveMode);

        {
            const int emptyStreamStatusCode = emptyStreamStatus(is_image, processCount);
            if (emptyStreamStatusCode != 0) return emptyStreamStatusCode;
        }

        DXRT_TRY_CATCH_END
        return 0;
    }

private:
    std::unique_ptr<FactoryT> factory_;
    std::string model_path_;  // Stored for DXAPP_VERIFY
    std::string save_image_path_;  ///< per-image run-dir output path ("" = not saving)

    /** Dump input image on postprocessing exception for debugging. */
    static void dumpInputOnError(const cv::Mat& image) {
        std::string errDir = "error_tensors";
        fs::create_directories(errDir);
        std::string errPath = errDir + "/exception_input.bin";
        writeInputTensor(errPath, image);
        std::cerr << "[DXAPP] [ERROR] Auto-dumped input to: " << errPath << std::endl;
    }

    CommandLineArgs parseCommandLine(int argc, char* argv[]) {
        CommandLineArgs args;
        std::string app_name = factory_->getModelName() + " Image Restoration Sync Example";
        cxxopts::Options options(app_name, app_name + " application usage ");
        options.add_options()
            ("m, model_path", "restoration model file (.dxnn, required)",
             cxxopts::value<std::string>(args.modelPath))
            ("i, image_path", "input image file path or directory",
             cxxopts::value<std::string>(args.imageFilePath))
            ("v, video_path", "input video file path",
             cxxopts::value<std::string>(args.videoFile))
            ("c, camera_index", "camera device index",
             cxxopts::value<int>(args.cameraIndex))
            ("r, rtsp_url", "RTSP stream URL",
             cxxopts::value<std::string>(args.rtspUrl))
            ("s, save", "Save rendered output to disk",
             cxxopts::value<bool>(args.saveMode)->default_value("false"))
            ("save-dir", "Base directory for run outputs when using --save/--dump-tensors.",
             cxxopts::value<std::string>(args.saveDir)->default_value("artifacts/cpp_example"))
            ("dump-tensors", "(Debug) Always dump input/output tensors as .bin files.",
             cxxopts::value<bool>(args.dumpTensors)->default_value("false"))
            ("l, loop", "Number of inference iterations",
             cxxopts::value<int>(args.loopTest)->default_value("-1"))
            ("no-display", "will not visualize, only show fps",
             cxxopts::value<bool>(args.no_display)->default_value("false"))
            ("drop-frames", "display: drop stale frames instead of pacing the pipeline (default: off, every frame is shown)",
             cxxopts::value<bool>(args.drop_frames)->default_value("false"))
            ("config", "Model configuration JSON file path",
             cxxopts::value<std::string>(args.configPath))
            ("show-log", "Enable verbose log output (default: quiet)",
             cxxopts::value<bool>(args.verbose)->default_value("false"))
            // Bound straight to this runner's own member: the halo is specific to
            // tiled super-resolution, so it stays out of the CommandLineArgs
            // struct that every runner (detection included) shares.
            ("sr-tile-halo", "Tile overlap in LR pixels for tiled super-resolution, "
                             "0..4 (default: 4 = the ESPCN receptive-field radius, the "
                             "most context an output pixel can use; 0 = no overlap, "
                             "fastest but seams appear). Overrides config.json "
                             "'sr_tile_halo' and DXAPP_SR_TILE_HALO.",
             cxxopts::value<int>(cli_halo_)->default_value("-1"))
            ("d, device", "NPU device id(s) to run on, e.g. 0 or 0,1, or all; see dxcli -s (default: all, or DXAPP_DEVICE)",
             cxxopts::value<std::string>(dxapp::DeviceSpec()))
            ("h, help", "print usage");

        auto cmd = options.parse(argc, argv);

        dxapp::configureDisplayPump(dxapp::syncPreviewPump(), args.drop_frames);
        if (cmd.count("help")) {
            std::cout << options.help() << std::endl;
            exit(0);
        }
        return args;
    }

    void validateArguments(const CommandLineArgs& args) {
        // Model resolved/validated in Run() via dxapp::resolveAndValidateModel().

        int sourceCount = 0;
        if (!args.imageFilePath.empty()) sourceCount++;
        if (!args.videoFile.empty()) sourceCount++;
        if (args.cameraIndex >= 0) sourceCount++;
        if (!args.rtspUrl.empty()) sourceCount++;
        if (sourceCount != 1) {
            dxapp::fatal_error("[DXAPP] [ERROR] Please specify exactly one input source.");
        }
        // Explicit input must exist (SDKREQ-529): wrong -v/-i errors out; no auto-download.
        dxapp::requireInputExists(args.videoFile);
        dxapp::requireInputExists(args.imageFilePath);

        // Validate that --video is not given an image file
        if (!args.videoFile.empty()) {
            std::string ext = fs::path(args.videoFile).extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
            if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp" || ext == ".tiff") {
                dxapp::fatal_error("[DXAPP] [ERROR] Image file detected for --video (-v) option. "
                                  "Use --image (-i) for image files.\nUse -h or --help for usage information.");
            }
        }
    }

    std::pair<std::vector<std::string>, int> processImagePath(
        const std::string& imageFilePath, int loopTest) {
        std::vector<std::string> imageFiles;
        if (fs::is_directory(imageFilePath)) {
            for (const auto& entry : fs::directory_iterator(imageFilePath)) {
                if (!fs::is_regular_file(entry.path())) continue;
                std::string ext = entry.path().extension().string();
                std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
                if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp") {
                    imageFiles.push_back(entry.path().string());
                }
            }
            std::sort(imageFiles.begin(), imageFiles.end());
            if (imageFiles.empty()) {
                dxapp::fatal_error("[DXAPP] [ERROR] No image files found in directory: " + imageFilePath);
            }
            if (loopTest == -1) loopTest = static_cast<int>(imageFiles.size());
        } else if (fs::is_regular_file(imageFilePath)) {
            imageFiles.push_back(imageFilePath);
            if (loopTest == -1) loopTest = 1;
        } else {
            dxapp::fatal_error("[DXAPP] [ERROR] Input file not found: " + imageFilePath);
        }
        return {imageFiles, loopTest};
    }

    bool openVideoCapture(cv::VideoCapture& video, const CommandLineArgs& args) {
        if (args.cameraIndex >= 0) dxapp::openCameraCapture(video, args.cameraIndex);
        else if (!args.rtspUrl.empty()) video.open(args.rtspUrl);
        else video.open(args.videoFile);
        return video.isOpened();
    }

    /** Tile halo for the tiled SR path, resolved once per run.
     *
     *  --sr-tile-halo > config.json "sr_tile_halo" > DXAPP_SR_TILE_HALO > default.
     *  A halo the model cannot use is a configuration mistake, so it ends the run
     *  with one actionable line rather than throwing from inside planTiles(). */
    int resolveTileHalo(int tile_h, int tile_w) {
        if (sr_halo_resolved_) return sr_halo_;
        std::string source, error;
        const int halo = dxapp::srtiling::resolveHaloFrom(
            cli_halo_, cfg_halo_, tile_h, tile_w, source, error);
        if (!error.empty()) {
            dxapp::fatal_error("[DXAPP] [ERROR] " + error);
        }
        if (verbose_) {
            std::cout << "[DXAPP] [INFO] SR tile halo: " << halo
                      << " px (from " << source << ")" << std::endl;
        }
        sr_halo_ = halo;
        sr_halo_resolved_ = true;
        return sr_halo_;
    }

    /** Run tiled super-resolution and return side-by-side result canvas. */
    cv::Mat runSuperResolution(
        dxrt::InferenceEngine& ie, const cv::Mat& lr_bgr, const cv::Mat& lr_gray,
        int tile_w, int tile_h, int out_tile_w, int out_tile_h,
        int target_out_w, int target_out_h, int orig_w, int orig_h,
        double& t_inference_total, double& t_postprocess_total,
        const std::string& dumpDir = std::string()) {
        int scale_x = out_tile_w / tile_w, scale_y = out_tile_h / tile_h;
        int lr_w = lr_bgr.cols, lr_h = lr_bgr.rows;
        int padded_out_w = lr_w * scale_x, padded_out_h = lr_h * scale_y;
        cv::Mat sr_y_padded;
        int tiles_done = 0;

        // Tiles are cut with a halo and only their valid centres are stitched, so
        // with halo >= the receptive-field radius (4 px for ESPCN) no tile seams
        // remain. Tiles go through RunAsync so the per-call overhead — which
        // dominates a 17x17 forward pass — is pipelined away, and each is
        // stitched as it arrives instead of holding every output of the frame.
        auto ti0 = std::chrono::high_resolution_clock::now();
        tiles_done = dxapp::srtiling::runAndAssembleTiles(
            ie, lr_gray, tile_plans_, tile_h, tile_w, padded_out_h, padded_out_w,
            scale_y, scale_x, out_tile_w, sr_y_padded,
            dxapp::srtiling::kDefaultInflight, dumpDir);
        t_inference_total = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - ti0).count();

        auto tp0 = std::chrono::high_resolution_clock::now();
        cv::Mat sr_y = sr_y_padded(cv::Rect(0, 0, target_out_w, target_out_h)).clone();
        cv::Mat orig_bgr = lr_bgr(cv::Rect(0, 0, orig_w, orig_h));
        // sr_y is a limited-range Y (ESPCN is trained on MATLAB rgb2ycbcr), so
        // the chroma planes and the inverse matrix stay on that convention.
        cv::Mat sr_bgr = dxapp::srtiling::mergeSrLuma(orig_bgr, sr_y);
        // DXAPP_VERIFY: the stitched, label-free SR output at the input size.
        {
            RestorationResult sr_result;
            sr_result.restored_image = sr_bgr;
            sr_result.width = sr_bgr.cols;
            sr_result.height = sr_bgr.rows;
            verify::dumpVerifyJson(std::vector<RestorationResult>(1, sr_result), model_path_,
                                   "restoration", orig_h, orig_w);
        }
        t_postprocess_total = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - tp0).count();

        cv::Mat lr_upscaled;
        cv::resize(orig_bgr, lr_upscaled, cv::Size(target_out_w, target_out_h), 0, 0, cv::INTER_CUBIC);
        cv::Mat canvas(target_out_h, target_out_w * 2 + 4, CV_8UC3, cv::Scalar(0, 0, 0));
        lr_upscaled.copyTo(canvas(cv::Rect(0, 0, target_out_w, target_out_h)));
        sr_bgr.copyTo(canvas(cv::Rect(target_out_w + 4, 0, target_out_w, target_out_h)));
        cv::putText(canvas, cv::format("Bicubic (%dx%d)", orig_w, orig_h),
                    cv::Point(10, 25), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 200, 255), 2);
        cv::putText(canvas,
                    cv::format("ESPCN x%d (%dx%d, %d tiles)", scale_x, target_out_w, target_out_h, tiles_done),
                    cv::Point(target_out_w + 14, 25), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 100), 2);
        // Also save the upscaled output on its own (no Bicubic panel / labels), next to
        // the side-by-side image — matches the Python runner. Written next to the
        // run-dir image (save_image_path_) and next to the caller's DXAPP_SAVE_IMAGE.
        dxapp::saveOutputOnlyImage(save_image_path_, sr_bgr);
        return canvas;
    }

    /** Run single-inference denoising/enhancement path.
     *  Returns: {false, Mat{}} -> postprocess error (caller should stop)
     *           {true, Mat{}} -> outputs empty (caller accumulates metrics and continues)
     *           {true, non-empty Mat} -> success
     */
    std::pair<bool, cv::Mat> runSingleInference(
        const cv::Mat& input_frame, cv::Mat& display_image,
        dxrt::InferenceEngine& ie,
        IPreprocessor& preprocessor,
        IPostprocessor<RestorationResult>& postprocessor,
        IVisualizer<RestorationResult>& visualizer,
        bool is_float_input, bool is_nhwc,
        double& t_preprocess, double& t_inference_total, double& t_postprocess_total,
        const std::string& dumpDir = std::string()) {
        // Preprocess using the ORIGINAL input frame so that PreprocessContext::source_image
        // (when stored by preprocessors like GrayscaleResizePreprocessor) contains the
        // full-resolution BGR image required by postprocessors (ESPCN color restoration).
        PreprocessContext ctx;
        cv::Mat preprocessed;
        auto tp0 = std::chrono::high_resolution_clock::now();
        preprocessor.process(input_frame, preprocessed, ctx);
        t_preprocess = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - tp0).count();

        // Prepare a resized image for display (window) separately.
        dxapp::displayResize(input_frame, display_image, SHOW_WINDOW_SIZE_W, SHOW_WINDOW_SIZE_H);

        std::vector<float> float_buf;
        void* run_data = preprocessed.data;
        if (is_float_input && !preprocessed.empty()) {
            float_buf = convertToFloatBuffer(preprocessed, is_nhwc);
            run_data = float_buf.data();
        }

        auto ti0 = std::chrono::high_resolution_clock::now();
        auto outputs = ie.Run(run_data, nullptr, nullptr);
        t_inference_total = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - ti0).count();

        if (outputs.empty())
            return {true, cv::Mat{}};  // signal: no outputs, continue normally
        if (!dumpDir.empty()) dumpTensorsToFiles(dumpDir, preprocessed, outputs);

        auto tpp0 = std::chrono::high_resolution_clock::now();
        std::vector<RestorationResult> results;
        try { results = postprocessor.process(outputs, ctx); }
        catch (const std::exception& e) {
            std::cerr << "[DXAPP] [ERROR] Postprocess error: " << e.what() << std::endl;
            // Auto-dump on exception
            dumpInputOnError(display_image);
            return {false, cv::Mat{}};  // signal: fatal error, stop processing
        }
        t_postprocess_total = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - tpp0).count();

        // --- Numerical verification dump (DXAPP_VERIFY=1), as the async runner ---
        verify::dumpVerifyJson(results, model_path_, "restoration",
                              display_image.rows, display_image.cols);

        // Super-resolution: also save the upscaled output on its own (no
        // side-by-side panel / labels), next to the DXAPP_SAVE_IMAGE canvas.
        // Full-color SR models (e.g. RealESRGAN) take this standard 3-channel
        // path instead of the tiled ESPCN path, so mirror its _output_only save.
        // Suffix: <name>_output_only.<ext>.
        if (!results.empty() && !results[0].restored_image.empty() &&
            factory_->getTaskType() == "super_resolution") {
            dxapp::saveOutputOnlyImage(save_image_path_, results[0].restored_image);
        }
        return {true, visualizer.draw(display_image, results, ctx)};
    }

    bool processSingleFrame(
        const cv::Mat& input_frame, cv::Mat& display_image,
        dxrt::InferenceEngine& ie,
        IPreprocessor& preprocessor,
        IPostprocessor<RestorationResult>& postprocessor,
        IVisualizer<RestorationResult>& visualizer,
        SyncProfilingMetrics& metrics,
        cv::VideoWriter& writer, bool no_display, bool saveMode, double t_read,
        int input_channels = 1, bool is_float_input = false, bool is_nhwc = false,
        int frameIdx = 0,
        const std::string& dumpTensorsDir = "",
        bool dumpPerFrameDir = false) {

        if (input_frame.empty()) return false;

        int tile_w = preprocessor.getInputWidth();
        int tile_h = preprocessor.getInputHeight();

        cv::Mat result_frame;
        double t_preprocess = 0.0, t_inference_total = 0.0, t_postprocess_total = 0.0;

        // --dump-tensors: the model's input and output tensors (per tile for tiled
        // SR), as the other runners write them -- it used to write the source
        // frame only.
        const std::string dumpDir = dumpTensorsDir.empty() ? std::string()
            : frameDumpDir(dumpTensorsDir, frameIdx, dumpPerFrameDir);
        bool is_sr = false;
        if (input_channels <= 1) {
            auto t0 = std::chrono::high_resolution_clock::now();
            int orig_w = input_frame.cols;
            int orig_h = input_frame.rows;

            // Probe with a zero tile: only the output shape decides whether this
            // is an upscaling model. Non-SR 1-channel models (e.g. DnCNN) fall
            // straight through to runSingleInference below, untouched.
            std::pair<int,int> scale_xy = dxapp::srtiling::probeOutputScale(ie, tile_w, tile_h);
            int scale_x = scale_xy.first;
            int scale_y = scale_xy.second;
            is_sr = (scale_x > 1 || scale_y > 1);

            if (is_sr) {
                // Halo-aware tiling: windows overlap by `halo`, only valid centres
                // are stitched. See common/utility/sr_tiling.hpp.
                // --sr-tile-halo > config.json "sr_tile_halo" > env > default.
                const int halo = resolveTileHalo(tile_h, tile_w);
                int padded_h = 0, padded_w = 0;
                dxapp::srtiling::planTiles(orig_h, orig_w, tile_h, tile_w, halo,
                                           padded_h, padded_w, tile_plans_);
                // Report the tiling plan once: at a fixed 17x17 input the per-frame
                // cost is driven by how many tiles the frame is cut into, i.e. how
                // many inferences run per frame. Printed once (the plan only changes
                // with input size/halo), so a stream does not repeat it every frame.
                if (!tiling_logged_) {
                    tiling_logged_ = true;
                    std::cout << "[DXAPP] [INFO] SR tiling: " << orig_w << "x" << orig_h
                              << " -> " << tile_plans_.size() << " tiles of " << tile_w
                              << "x" << tile_h << " (halo=" << halo << " px), so "
                              << tile_plans_.size() << " inferences per frame"
                              << std::endl;
                }
                if (tile_plans_.size() > 400) {
                    std::cerr << "[DXAPP] [WARN] SR: large input (" << orig_w << "x" << orig_h
                              << ") produces " << tile_plans_.size()
                              << " tiles; processing may be slow.\n";
                }

                // ESPCN is trained on MATLAB rgb2ycbcr Y, so feed limited-range Y
                // rather than OpenCV's full-range grayscale.
                cv::Mat lr_bgr, lr_gray;
                dxapp::srtiling::prepareLowRes(input_frame, padded_h, padded_w, lr_bgr, lr_gray);
                t_preprocess = std::chrono::duration<double, std::milli>(
                    std::chrono::high_resolution_clock::now() - t0).count();

                int out_tile_w = tile_w * scale_x, out_tile_h = tile_h * scale_y;
                int target_out_w = orig_w * scale_x;
                int target_out_h = orig_h * scale_y;
                result_frame = runSuperResolution(ie, lr_bgr, lr_gray, tile_w, tile_h,
                    out_tile_w, out_tile_h, target_out_w, target_out_h, orig_w, orig_h,
                    t_inference_total, t_postprocess_total, dumpDir);
                display_image = result_frame;
            } else {
                t_preprocess = std::chrono::duration<double, std::milli>(
                    std::chrono::high_resolution_clock::now() - t0).count();
            }
        }

        if (!is_sr) {
            auto maybe = runSingleInference(input_frame, display_image, ie,
                preprocessor, postprocessor, visualizer,
                is_float_input, is_nhwc,
                t_preprocess, t_inference_total, t_postprocess_total, dumpDir);
            if (!maybe.first) return false;  // postprocess error
            if (maybe.second.empty()) {
                // outputs were empty: accumulate metrics and continue
                metrics.sum_read += t_read;
                metrics.sum_preprocess += t_preprocess;
                metrics.sum_inference += t_inference_total;
                metrics.infer_completed++;
                dxapp::progressTick(metrics);   // [PROGRESS] for front ends (DXAPP_PROGRESS=1)
                return true;
            }
            result_frame = std::move(maybe.second);
        }


        auto render_start = std::chrono::high_resolution_clock::now();
        const std::tuple<bool, double, double> render_result =
            renderAndDisplay_(result_frame, writer, no_display, saveMode);
        const bool quit_requested = std::get<0>(render_result);
        const double t_save = std::get<1>(render_result);
        const double t_display = std::get<2>(render_result);
        auto render_end = std::chrono::high_resolution_clock::now();
        // Note: result_frame is already rendered by visualizer.draw() in runSingleInference;
        // render_start..render_end captures the renderAndDisplay_ overhead (negligible clone/resize).
        // The actual render (visualizer.draw) time is included in postprocess.
        double t_render = std::chrono::duration<double, std::milli>(render_end - render_start).count()
                          - t_save - t_display;  // subtract save/display to isolate overhead
        if (t_render < 0.0) t_render = 0.0;

        metrics.sum_read += t_read;
        metrics.sum_preprocess += t_preprocess;
        metrics.sum_inference += t_inference_total;
        metrics.sum_postprocess += t_postprocess_total;
        metrics.sum_render += t_render;
        metrics.sum_save += t_save;
        metrics.sum_display += t_display;
        metrics.infer_completed++;
        dxapp::progressTick(metrics);   // [PROGRESS] for front ends (DXAPP_PROGRESS=1)

        return !quit_requested;
    }

    // Render result frame: save video, save image, display.
    // Returns {quit_requested, t_save_ms, t_display_ms}.
    std::tuple<bool, double, double> renderAndDisplay_(const cv::Mat& result_frame, cv::VideoWriter& writer,
                           bool no_display, bool saveMode) const {
        bool quit_requested = false;
        double t_save = 0.0;
        double t_display = 0.0;
        if (result_frame.empty()) return {false, 0.0, 0.0};

        if (saveMode) {
            auto save_start = std::chrono::high_resolution_clock::now();
            if (result_frame.cols != static_cast<int>(SHOW_WINDOW_SIZE_W) ||
                result_frame.rows != static_cast<int>(SHOW_WINDOW_SIZE_H)) {
                cv::Mat write_frame;
                cv::resize(result_frame, write_frame,
                           cv::Size(SHOW_WINDOW_SIZE_W, SHOW_WINDOW_SIZE_H));
                dxapp::writeToVideo(writer, write_frame, SHOW_WINDOW_SIZE_W, SHOW_WINDOW_SIZE_H);
            } else {
                dxapp::writeToVideo(writer, result_frame, SHOW_WINDOW_SIZE_W, SHOW_WINDOW_SIZE_H);
            }
            auto save_end = std::chrono::high_resolution_clock::now();
            t_save = std::chrono::duration<double, std::milli>(save_end - save_start).count();
        }
        if (!save_image_path_.empty()) cv::imwrite(save_image_path_, result_frame);
        dxapp::saveDebugImage(result_frame);  // caller's path, independent of --save

if (!no_display) {
    // 10 fps, not the 60 fps default: that default assumes the display sits
    // OFF the critical path, which holds for the async runner. The sync
    // pipeline is serial, so every imshow is charged to frame time.
    // Lossless (default): every frame is shown. --drop-frames keeps the
    // 10 fps preview slot so waitKey is not on every frame of this loop.
    auto& pump = dxapp::syncPreviewPump();  // shared, configured in run()
    if (pump.wouldShow()) {
    auto display_start = std::chrono::high_resolution_clock::now();
    pump.offer(result_frame);
    if (!pump.pump()) quit_requested = true;
    auto display_end = std::chrono::high_resolution_clock::now();
    t_display = std::chrono::duration<double, std::milli>(display_end - display_start).count();
    }
}
        return {quit_requested, t_save, t_display};
    }

    void processImageFrames(
        const std::vector<std::string>& imageFiles, int loopTest,
        cv::Mat& display_image, dxrt::InferenceEngine& ie,
        IPreprocessor& preprocessor, IPostprocessor<RestorationResult>& postprocessor,
        IVisualizer<RestorationResult>& visualizer, SyncProfilingMetrics& metrics,
        int& processCount, cv::VideoWriter& writer, bool no_display, bool saveMode,
        int input_channels = 1, bool is_float_input = false, bool is_nhwc = false,
        const std::string& runDir = "", bool dumpEnabled = false) {
        for (int i = 0; i < loopTest; ++i) {
            std::string currentImagePath = imageFiles[i % imageFiles.size()];
            // Set per-image save path for this frame when saveMode is enabled
            if (!runDir.empty() && saveMode) {
                std::string savePath = dxapp::buildPerImageSavePath(runDir, factory_->getModelName() + "_sync", currentImagePath, i);
                // Run-dir path travels as state, NOT via DXAPP_SAVE_IMAGE:
                // that env var belongs to the caller and must stay intact.
                save_image_path_ = savePath;
            }
            auto tr0 = std::chrono::high_resolution_clock::now();
            cv::Mat img = cv::imread(currentImagePath);
            auto tr1 = std::chrono::high_resolution_clock::now();
            double t_read = std::chrono::duration<double, std::milli>(tr1 - tr0).count();
            if (img.empty()) continue;
            // Per-frame dump directory
            std::string frameDumpPath;
            if (dumpEnabled && !runDir.empty()) {
                std::string fname = fs::path(currentImagePath).filename().string();
                frameDumpPath = runDir + "/" + fname + "/dump_tensors";
            }
            if (!processSingleFrame(img, display_image, ie, preprocessor, postprocessor,
                                    visualizer, metrics, writer, no_display, saveMode, t_read,
                                    input_channels, is_float_input, is_nhwc,
                                    i, frameDumpPath, false)) break;
            processCount++;
            if (!no_display && dxapp::hasDisplay()) {
                while (!dxapp::windowShouldClose("Output")) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
            }
        }
    }

    void processVideoFrames(
        cv::VideoCapture& video, cv::Mat& display_image, dxrt::InferenceEngine& ie,
        IPreprocessor& preprocessor, IPostprocessor<RestorationResult>& postprocessor,
        IVisualizer<RestorationResult>& visualizer, SyncProfilingMetrics& metrics,
        int& processCount, cv::VideoWriter& writer, bool no_display, bool saveMode,
        int input_channels = 1, bool is_float_input = false, bool is_nhwc = false,
        int loopTest = 1, const std::string& videoFile = "",
        const std::string& dumpTensorsBaseDir = "") {
        for (int loop_idx = 0; loop_idx < loopTest && !g_interrupted().load(); ++loop_idx) {
            if (loopTest > 1) {
                if (verbose_) {
                    std::cout << "\n" << std::string(50, '=') << std::endl;
                    std::cout << "[DXAPP] [INFO] Loop " << (loop_idx + 1) << "/" << loopTest << std::endl;
                    std::cout << std::string(50, '=') << std::endl;
                }
            }
            double t_read = 0.0;
            auto readFrame = [&video, &t_read](cv::Mat& f) {
                auto t0 = std::chrono::high_resolution_clock::now();
                const bool frameReady = readFrameInterruptible(video, f);
                auto t1 = std::chrono::high_resolution_clock::now();
                t_read = std::chrono::duration<double, std::milli>(t1 - t0).count();
                return frameReady;
            };
            cv::Mat frame;
            while (!g_interrupted().load() && readFrame(frame)) {
                if (!processSingleFrame(frame, display_image, ie, preprocessor, postprocessor,
                                        visualizer, metrics, writer, no_display, saveMode, t_read,
                                        input_channels, is_float_input, is_nhwc,
                                    processCount, dumpTensorsBaseDir, true)) break;
                processCount++;
            }
            // Reopen video for next loop
            if (loop_idx + 1 >= loopTest || videoFile.empty()) continue;
            video.release();
            video.open(videoFile);
            if (!video.isOpened()) {
                std::cerr << "[DXAPP] [ERROR] Failed to reopen video for loop " << (loop_idx + 2) << std::endl;
                break;
            }
        }
    }

    void printPerformanceSummary(const SyncProfilingMetrics& metrics, int total_frames,
                                double total_time_sec, bool display_on, bool save_on = false) {
        if (metrics.infer_completed == 0) return;

        double avg_read = metrics.sum_read / metrics.infer_completed;
        double avg_pre = metrics.sum_preprocess / metrics.infer_completed;
        double avg_inf = metrics.sum_inference / metrics.infer_completed;
        double avg_post = metrics.sum_postprocess / metrics.infer_completed;

        double read_fps = avg_read > 0 ? 1000.0 / avg_read : 0.0;
        double pre_fps = avg_pre > 0 ? 1000.0 / avg_pre : 0.0;
        double infer_fps = avg_inf > 0 ? 1000.0 / avg_inf : 0.0;
        double post_fps = avg_post > 0 ? 1000.0 / avg_post : 0.0;

        std::cout << "\n==================================================" << std::endl;
        std::cout << "               PERFORMANCE SUMMARY                " << std::endl;
        std::cout << "==================================================" << std::endl;
        std::cout << " Pipeline Step   Avg Latency     Throughput     " << std::endl;
        std::cout << "--------------------------------------------------" << std::endl;
        std::cout << " " << std::left << std::setw(15) << "Read" << std::right << std::setw(8)
                  << std::fixed << std::setprecision(2) << avg_read << " ms     " << std::setw(6)
                  << std::setprecision(1) << read_fps << " FPS" << std::endl;
        std::cout << " " << std::left << std::setw(15) << "Preprocess" << std::right << std::setw(8)
                  << std::fixed << std::setprecision(2) << avg_pre << " ms     " << std::setw(6)
                  << std::setprecision(1) << pre_fps << " FPS" << std::endl;
        std::cout << " " << std::left << std::setw(15) << "Inference" << std::right << std::setw(8)
                  << std::fixed << std::setprecision(2) << avg_inf << " ms     " << std::setw(6)
                  << std::setprecision(1) << infer_fps << " FPS" << std::endl;
        std::cout << " " << std::left << std::setw(15) << "Postprocess" << std::right << std::setw(8)
                  << std::fixed << std::setprecision(2) << avg_post << " ms     " << std::setw(6)
                  << std::setprecision(1) << post_fps << " FPS" << std::endl;

        if (display_on && metrics.sum_render > 0) {
            double avg_render = metrics.sum_render / metrics.infer_completed;
            double render_fps = avg_render > 0 ? 1000.0 / avg_render : 0.0;
            std::cout << " " << std::left << std::setw(15) << "Render" << std::right << std::setw(8)
                      << std::fixed << std::setprecision(2) << avg_render << " ms     " << std::setw(6)
                      << std::setprecision(1) << render_fps << " FPS" << std::endl;
        }
        if (save_on && metrics.sum_save > 0) {
            double avg_save = metrics.sum_save / metrics.infer_completed;
            double save_fps = avg_save > 0 ? 1000.0 / avg_save : 0.0;
            std::cout << " " << std::left << std::setw(15) << "Save" << std::right << std::setw(8)
                      << std::fixed << std::setprecision(2) << avg_save << " ms     " << std::setw(6)
                      << std::setprecision(1) << save_fps << " FPS" << std::endl;
        }
        if (display_on && metrics.sum_display > 0) {
            double avg_display = metrics.sum_display / metrics.infer_completed;
            double display_fps = avg_display > 0 ? 1000.0 / avg_display : 0.0;
            std::cout << " " << std::left << std::setw(15) << "Display" << std::right << std::setw(8)
                      << std::fixed << std::setprecision(2) << avg_display << " ms     " << std::setw(6)
                      << std::setprecision(1) << display_fps << " FPS" << std::endl;
        }
        std::cout << "--------------------------------------------------" << std::endl;
        std::cout << " " << std::left << std::setw(19) << "Total Frames"
                  << " :    " << total_frames << std::endl;
        std::cout << " " << std::left << std::setw(19) << "Total Time"
                  << " :    " << std::fixed << std::setprecision(1) << total_time_sec << " s" << std::endl;
        double overall_fps = (total_time_sec > 0) ? total_frames / total_time_sec : 0.0;
        std::cout << " " << std::left << std::setw(19) << "Overall FPS"
                  << " :   " << std::fixed << std::setprecision(1) << overall_fps << " FPS" << std::endl;
        std::cout << "==================================================" << std::endl;
    }
};

}  // namespace dxapp

#endif  // RESTORATION_RUNNER_HPP
