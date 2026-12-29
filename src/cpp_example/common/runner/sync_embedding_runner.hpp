/**
 * @file sync_embedding_runner.hpp
 * @brief Synchronous embedding/feature extraction runner using factory pattern
 *
 * Provides a generic runner that accepts any IEmbeddingFactory implementation.
 */

#ifndef EMBEDDING_RUNNER_HPP
#define EMBEDDING_RUNNER_HPP

#include <dxrt/dxrt_api.h>
#include <chrono>
#include <cxxopts.hpp>
#include <thread>
#include <iomanip>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <opencv2/opencv.hpp>
#include <vector>

#include "common/base/i_factory.hpp"
#include "common/utility/common_util.hpp"
#include "common/utility/progress.hpp"
#include "common/utility/run_dir.hpp"
#include "common/utility/verify_serialize.hpp"
#include "sync_detection_runner.hpp"

// NOTE: DisplayPump is deliberately NOT used here. The embedding runners are
// image-pair viewers -- they collect the rendered frames and show them one after the
// other -- and a depth-1 lossy sink drops all but the newest by design, which would
// discard the first image of the pair. Embedding tasks (face_recognition,
// zero_shot_image_classification) are image_only and have no video path, so the
// display-pacing ceiling that DisplayPump removes cannot arise here. Only the
// headless wait-loop guard below is needed.

namespace dxapp {

template <typename FactoryT>
class SyncEmbeddingRunner {
    bool verbose_ = false;
    // The reference-frame explanation is printed once per run, not once per frame.
    bool nothing_rendered_warned_ = false;

public:
    explicit SyncEmbeddingRunner(std::unique_ptr<FactoryT> factory)
        : factory_(std::move(factory)) {}

    int run(int argc, char* argv[]) {
        DXRT_TRY_CATCH_BEGIN
        installSignalHandlers();
        int processCount = 0;

        CommandLineArgs args = parseCommandLine(argc, argv);
        verbose_ = args.verbose;
        // No display server: run as --no-display. The first window would end the
        // process (Qt: qFatal on the xcb plugin; GTK on OpenCV < 4.5: exit(1)
        // in gtk_init()), and neither can be caught.
        if (!dxapp::hasDisplay()) args.no_display = true;

        if (verbose_) {
            std::cout << "[DXAPP] [INFO] --show-log: This task produces image-based output. "
                         "Use --save or display mode to view results." << std::endl;
        }
        // Image-only tasks: if no input was given, show a hint and exit normally
        // (do not auto-run inference on a default sample).
        std::string task = factory_->getTaskType();
        bool hasStreamInput = !args.videoFile.empty() || args.cameraIndex >= 0 || !args.rtspUrl.empty();
        if (dxapp::isComparisonOnlyTask(task) && hasStreamInput) {
            dxapp::fatal_error("[DXAPP] [ERROR] Task '" + task + "' supports image input only (-i / --image_path). "
                "Video/camera input requires a detection crop pipeline and is not supported in single-model examples. "
                "Use -i (--image_path) to provide an image file or directory.");
        }
        if (dxapp::isComparisonOnlyTask(task)
            && args.imageFilePath.empty()) {
            std::cout << "[DXAPP] [INFO] Task '" << task << "' takes image input only." << std::endl;
            std::cout << "        -> Provide an image with -i (--image_path), e.g. -i "
                      << dxapp::getDefaultSampleImage(task) << std::endl;
            return 0;
        }
        // Apply default sample image if no input specified
        if (args.imageFilePath.empty()) {
            args.imageFilePath = dxapp::getDefaultSampleImage(factory_->getTaskType());
            std::cout << "[DXAPP] [INFO] No input specified. Using default sample: " << args.imageFilePath << std::endl;
        }
        dxapp::resolveAndValidateModel(args.modelPath, argv[0]);
        validateArguments(args);

        std::vector<std::string> imageFiles;
        int loopTest = args.loopTest;
        auto imageResult = processImagePath(args.imageFilePath, loopTest);
        imageFiles = imageResult.first;
        loopTest = imageResult.second;

        dxrt::InferenceOption io;
        dxapp::ApplyDeviceSelection(io);
        dxrt::InferenceEngine ie(args.modelPath, io);
        model_path_ = args.modelPath;

        if (!dxapp::minversionforRTandCompiler(&ie)) {
            return -1;
        }

        auto input_shape = ie.GetInputs().front().shape();
        int input_height, input_width;
        parseInputShape(input_shape, input_width, input_height);

        // Load model configuration if provided
        if (!args.configPath.empty()) {
            dxapp::ModelConfig config(args.configPath);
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
        std::string run_dir;

        std::cout << "[DXAPP] [INFO] Starting inference..." << std::endl;
        if (args.no_display) {
            std::cout << "Processing... Only FPS will be displayed." << std::endl;
        }

        cv::Mat display_image;

        // Image mode: create run_dir when saving or dumping tensors
        if (args.saveMode || args.dumpTensors) {
            std::string run_kind = fs::is_directory(args.imageFilePath) ? "image-dir" : "image";
            std::string run_name = fs::path(args.imageFilePath).filename().string();
            std::string input_src = buildInputSourceString(
                args.imageFilePath, args.videoFile, args.cameraIndex, args.rtspUrl);
            run_dir = makeRunDir(args.saveDir, factory_->getModelName() + "_sync",
                                 run_kind, run_name);
            fs::create_directories(run_dir);
            writeRunInfo(run_dir, argv[0], args.modelPath, input_src);
        }

        auto s_time = std::chrono::high_resolution_clock::now();

        processImageFrames(imageFiles, loopTest, display_image,
                           ie, *preprocessor, *postprocessor, *visualizer, metrics,
                           processCount, args.no_display, args.saveMode,
                           run_dir, args.dumpTensors);

        auto e_time = std::chrono::high_resolution_clock::now();
        double total_time = std::chrono::duration<double>(e_time - s_time).count();

        if (g_interrupted().load()) {
            std::cout << "\n[DXAPP] [INFO] Interrupted by user (Ctrl+C)" << std::endl;
        }

        printPerformanceSummary(metrics, processCount, total_time, !args.no_display, args.saveMode);

        DXRT_TRY_CATCH_END
        return 0;
    }

private:
    std::unique_ptr<FactoryT> factory_;
    std::string model_path_;

    CommandLineArgs parseCommandLine(int argc, char* argv[]) {
        CommandLineArgs args;
        std::string app_name = factory_->getModelName() + " Embedding Sync Example";
        cxxopts::Options options(app_name, app_name + " application usage ");
        options.add_options()
            ("m, model_path", "embedding model file (.dxnn, required)",
             cxxopts::value<std::string>(args.modelPath))
            ("i, image_path", "input image file path or directory (image only)",
             cxxopts::value<std::string>(args.imageFilePath))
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
            ("config", "Model configuration JSON file path",
             cxxopts::value<std::string>(args.configPath))
            ("show-log", "Enable verbose log output (default: quiet)",
             cxxopts::value<bool>(args.verbose)->default_value("false"))
            ("d, device", "NPU device id(s) to run on, e.g. 0 or 0,1, or all; see dxcli -s (default: all, or DXAPP_DEVICE)",
             cxxopts::value<std::string>(dxapp::DeviceSpec()))
            ("h, help", "print usage");

        auto cmd = options.parse(argc, argv);
        if (cmd.count("help")) {
            std::cout << options.help() << std::endl;
            exit(0);
        }
        return args;
    }

    void validateArguments(const CommandLineArgs& args) {
        // Model resolved/validated in Run() via dxapp::resolveAndValidateModel().

        if (args.imageFilePath.empty()) {
            dxapp::fatal_error("[DXAPP] [ERROR] Please specify an image input source with -i or --image_path.");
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

    bool processSingleFrame(
        const cv::Mat& input_frame, cv::Mat& display_image,
        dxrt::InferenceEngine& ie,
        IPreprocessor& preprocessor,
        IPostprocessor<EmbeddingResult>& postprocessor,
        IVisualizer<EmbeddingResult>& visualizer,
        SyncProfilingMetrics& metrics,
        bool no_display, double t_read,
        int frameIdx = 0,
        const std::string& dumpTensorsDir = "",
        bool dumpPerFrameDir = false,
        bool is_image_mode = false,
        const std::string& saveImagePath = "") {

        if (input_frame.empty()) return false;

        auto t0 = std::chrono::high_resolution_clock::now();
        dxapp::displayResize(input_frame, display_image, SHOW_WINDOW_SIZE_W, SHOW_WINDOW_SIZE_H);
        PreprocessContext ctx;
        cv::Mat preprocessed;
        preprocessor.process(display_image, preprocessed, ctx);
        auto t1 = std::chrono::high_resolution_clock::now();
        double t_preprocess = std::chrono::duration<double, std::milli>(t1 - t0).count();

        const InputNormalizationParams input_norm = factory_->getInputNormalization();
        auto outputs = runSyncInferenceTyped(ie, preprocessed, input_norm.apply_mean_std,
                                             input_norm.mean, input_norm.std);
        auto t2 = std::chrono::high_resolution_clock::now();
        double t_inference = std::chrono::duration<double, std::milli>(t2 - t1).count();

        if (outputs.empty()) {
            metrics.sum_read += t_read;
            metrics.sum_preprocess += t_preprocess;
            metrics.sum_inference += t_inference;
            metrics.infer_completed++;
            dxapp::progressTick(metrics);   // [PROGRESS] for front ends (DXAPP_PROGRESS=1)
            return true;
        }

        // Dump tensors if requested (normal path)
        if (!dumpTensorsDir.empty()) {
            std::string actualDumpDir = frameDumpDir(dumpTensorsDir, frameIdx, dumpPerFrameDir);
            dumpTensorsToFiles(actualDumpDir, preprocessed, outputs);
            if (verbose_) {
                std::cout << "\n[DXAPP] [INFO] Saved input & output tensors: "
                          << fs::absolute(actualDumpDir).string() << std::endl;
            }
        }

        std::vector<EmbeddingResult> results;
        auto t_post_start = std::chrono::high_resolution_clock::now();
        try {
            results = postprocessor.process(outputs, ctx);
        } catch (const std::exception& e) {
            std::cerr << "[DXAPP] [ERROR] Postprocess error: " << e.what() << std::endl;
            // Auto-dump tensors on exception for debugging
            if (dumpTensorsDir.empty()) {
                static const std::string kErrorDumpDir = "error_tensors";
                dumpTensorsToFiles(kErrorDumpDir, preprocessed, outputs);
                if (verbose_) {
                    std::cout << "[DXAPP] [INFO] Auto-dumped tensors on exception to: "
                              << fs::absolute(kErrorDumpDir).string() << std::endl;
                }
            }
            return false;
        }
        auto t3 = std::chrono::high_resolution_clock::now();
        double t_postprocess = std::chrono::duration<double, std::milli>(t3 - t_post_start).count();


        // --- Numerical verification dump (DXAPP_VERIFY=1) ---
        verify::dumpVerifyJson(results, model_path_,
            "embedding", display_image.rows, display_image.cols);

        auto render_start = std::chrono::high_resolution_clock::now();
        cv::Mat result_frame = visualizer.draw(display_image, results, ctx);
        auto render_end = std::chrono::high_resolution_clock::now();
        double t_render = std::chrono::duration<double, std::milli>(render_end - render_start).count();

        double t_save = 0.0;
        double t_display = 0.0;
        bool quit_requested = false;
        if (result_frame.empty() && !saveImagePath.empty()
                && !nothing_rendered_warned_) {
            nothing_rendered_warned_ = true;
                std::cerr << "[DXAPP] [WARN] No output image for "
                          << fs::path(saveImagePath).filename().string()
                          << ": this task compares against a reference, and the FIRST "
                             "image becomes that reference (nothing to compare it with "
                             "yet). Pass a directory holding 2 or more images so each "
                             "one after the first is compared -- e.g. -i "
                             "sample/img/face_pair (or sample/img/person_pair for "
                             "Re-ID)." << std::endl;
        }
        if (!result_frame.empty()) {
            if (!saveImagePath.empty()) {
                auto save_start = std::chrono::high_resolution_clock::now();
                fs::create_directories(fs::path(saveImagePath).parent_path());
                cv::imwrite(saveImagePath, result_frame);
                auto save_end = std::chrono::high_resolution_clock::now();
                t_save = std::chrono::duration<double, std::milli>(save_end - save_start).count();
                if (verbose_) {
                    std::cout << "\n[DXAPP] [INFO] Saved output image: "
                              << fs::absolute(saveImagePath).string() << std::endl;
                }
            }
            dxapp::saveDebugImage(result_frame);
            if (!no_display) {
                auto display_start = std::chrono::high_resolution_clock::now();
                dxapp::showOutput(result_frame);
                if (!is_image_mode) {
                    if (dxapp::windowShouldClose("Output")) quit_requested = true;
                }
                auto display_end = std::chrono::high_resolution_clock::now();
                t_display = std::chrono::duration<double, std::milli>(display_end - display_start).count();
                if (is_image_mode) {
                    // Wait for user to close window — outside timing.
                    while (dxapp::hasDisplay() && !dxapp::windowShouldClose("Output")) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(10));
                    }
                }
            }
        }

        metrics.sum_read += t_read;
        metrics.sum_preprocess += t_preprocess;
        metrics.sum_inference += t_inference;
        metrics.sum_postprocess += t_postprocess;
        metrics.sum_render += t_render;
        metrics.sum_save += t_save;
        metrics.sum_display += t_display;
        metrics.infer_completed++;
        dxapp::progressTick(metrics);   // [PROGRESS] for front ends (DXAPP_PROGRESS=1)

        return !quit_requested;
    }

    void processImageFrames(
        const std::vector<std::string>& imageFiles, int loopTest,
        cv::Mat& display_image, dxrt::InferenceEngine& ie,
        IPreprocessor& preprocessor, IPostprocessor<EmbeddingResult>& postprocessor,
        IVisualizer<EmbeddingResult>& visualizer, SyncProfilingMetrics& metrics,
        int& processCount, bool no_display, bool saveMode,
        const std::string& runDir = "", bool dumpEnabled = false) {
        for (int i = 0; i < loopTest; ++i) {
            std::string currentImagePath = imageFiles[i % imageFiles.size()];
            std::string savePath;
            if (!runDir.empty() && saveMode) {
                savePath = dxapp::buildPerImageSavePath(runDir, factory_->getModelName() + "_sync", currentImagePath, i, /*createDirs=*/false);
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
                                    visualizer, metrics, no_display, t_read,
                                    i, frameDumpPath, false, true, savePath)) break;
            processCount++;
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

#endif  // EMBEDDING_RUNNER_HPP
