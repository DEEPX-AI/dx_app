/**
 * @file async_anomaly_runner.hpp
 * @brief Asynchronous anomaly-detection runner, with companion engines
 *
 * Provides a generic async runner that accepts any IDepthEstimationFactory implementation.
 */

#ifndef ASYNC_ANOMALY_RUNNER_HPP
#define ASYNC_ANOMALY_RUNNER_HPP

#include <dxrt/dxrt_api.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cxxopts.hpp>
#include <iomanip>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <mutex>
#include <opencv2/opencv.hpp>
#include <queue>
#include <thread>
#include <vector>

#include "common/base/i_factory.hpp"
#include "common/processors/serialized_postprocessor.hpp"
#include "common/utility/common_util.hpp"
#include "common/utility/progress.hpp"
#include "common/utility/run_clock.hpp"
#include "common/utility/display_pump.hpp"
#include "common/utility/frame_reorder.hpp"
#include "common/utility/run_dir.hpp"
#include "common/utility/verify_serialize.hpp"
#include "async_detection_runner.hpp"

namespace dxapp {

struct AsyncDepthDisplayArgs {
    std::shared_ptr<std::vector<AnomalyResult>> results;
    std::shared_ptr<cv::Mat> original_frame;
    std::string save_path;
    double t_read = 0.0;
    double t_preprocess = 0.0;
    double t_inference = 0.0;
    double t_postprocess = 0.0;
    PreprocessContext ctx;
    uint64_t frame_index = 0;  // Monotonic submit order, for in-order display
    AsyncDepthDisplayArgs() = default;
    AsyncDepthDisplayArgs(const AsyncDepthDisplayArgs&) = default;
    AsyncDepthDisplayArgs& operator=(const AsyncDepthDisplayArgs&) = default;
    AsyncDepthDisplayArgs(AsyncDepthDisplayArgs&&) noexcept = default;
    AsyncDepthDisplayArgs& operator=(AsyncDepthDisplayArgs&&) noexcept = default;
};

template <typename FactoryT>
class AsyncAnomalyRunner {
    bool verbose_ = false;

public:
    explicit AsyncAnomalyRunner(std::unique_ptr<FactoryT> factory)
        : factory_(std::move(factory)) {}

    int run(int argc, char* argv[]) {
        DXRT_TRY_CATCH_BEGIN
        installSignalHandlers();
        int processCount = 0;

        CommandLineArgs args = parseCommandLine(argc, argv);

        dxapp::configureDisplayPump(display_pump_, args.drop_frames);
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

        dxrt::InferenceOption io;
        dxapp::ApplyDeviceSelection(io);
        dxrt::InferenceEngine ie(args.modelPath, io);

        // Companion engines: EfficientAD needs all three networks for one frame.
        companions_.clear();
        for (const auto& c : dxapp::resolveCompanionModels(
                 factory_->getCompanionModels(args.modelPath), args.modelPath)) {
            companions_.emplace_back(
                c.first, std::make_unique<dxrt::InferenceEngine>(c.second, io));
            std::cout << "[DXAPP] [INFO] Companion model (" << c.first << "): "
                      << c.second << std::endl;
        }
        model_path_ = args.modelPath;

        if (!dxapp::minversionforRTandCompiler(&ie)) {
            return -1;
        }

        auto input_shape = ie.GetInputs().front().shape();
        int input_height, input_width;
        parseInputShape(input_shape, input_width, input_height);

        // Determine input tensor dtype/layout. Float-input models (e.g. Depth
        // Anything V2) need a float32 buffer; feeding raw uint8 leaves 3/4 of the
        // model input as garbage and produces incorrect depth maps.
        bool is_float_input = (ie.GetInputs().front().type() == dxrt::DataType::FLOAT);
        bool is_nhwc = isInputNHWC(input_shape);
        InputNormalizationParams input_norm = factory_->getInputNormalization();

        // Load model configuration if provided
        if (!args.configPath.empty()) {
            dxapp::ModelConfig config(args.configPath);
            factory_->loadConfig(config);
        }

        auto preprocessor = factory_->createPreprocessor(input_width, input_height);
        // One decoder for every completion callback. dxrt runs the callbacks on
        // its worker pool, so Serialize() lets one process() run at a time
        // (serialized_postprocessor.hpp). It is a shared_ptr: the lambda's copy
        // outlives ie.Wait(), which can return before the last callback finishes.
        auto postprocessor = Serialize(factory_->createPostprocessor(input_width, input_height));
        auto visualizer = factory_->createVisualizer();

        std::cout << "[DXAPP] [INFO] Task: " << factory_->getTaskType() << std::endl;
        std::cout << "[DXAPP] [INFO] Model loaded: " << args.modelPath << std::endl;
        std::cout << "[DXAPP] [INFO] Model input size (WxH): " << input_width << "x" << input_height << std::endl;
        std::cout << std::endl;

        size_t input_size = ie.GetInputSize();
        std::vector<std::vector<uint8_t>> input_buffers(ASYNC_BUFFER_SIZE, std::vector<uint8_t>(input_size));

        // Fill a model-input buffer from the preprocessed image, matching the
        // model's expected dtype/layout (float32 + optional mean/std for
        // float-input models, raw uint8 otherwise).
        auto fillInputBuffer = [&](std::vector<uint8_t>& buf, const cv::Mat& preprocessed) {
            if (is_float_input && !preprocessed.empty()) {
                std::vector<float> fb = input_norm.apply_mean_std
                    ? convertToFloatBufferNormalized(preprocessed, is_nhwc,
                                                     input_norm.mean, input_norm.std)
                    : convertToFloatBuffer(preprocessed, is_nhwc);
                size_t bytes = std::min(buf.size(), fb.size() * sizeof(float));
                std::memcpy(buf.data(), fb.data(), bytes);
            } else {
                size_t bytes = std::min(buf.size(), preprocessed.total() * preprocessed.elemSize());
                std::memcpy(buf.data(), preprocessed.data, bytes);
            }
        };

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
            std::string source_info;
            if (args.cameraIndex >= 0) source_info = "Camera index: " + std::to_string(args.cameraIndex);
            else if (!args.rtspUrl.empty()) source_info = "RTSP URL: " + args.rtspUrl;
            else { source_info = "Video file: " + args.videoFile; }
            if (args.verbose) {
                std::cout << "[DXAPP] [INFO] " << source_info << std::endl;
                std::cout << "[DXAPP] [INFO] Input source resolution (WxH): " << frame_width << "x" << frame_height << std::endl;
                std::cout << "[DXAPP] [INFO] Input source FPS: " << std::fixed << std::setprecision(2) << fps << std::endl;
                std::cout << std::endl;
            }
            if (args.saveMode || args.dumpTensors) {
                std::string run_name;
                if (args.cameraIndex >= 0) run_name = "camera" + std::to_string(args.cameraIndex);
                else if (!args.rtspUrl.empty()) run_name = "rtsp";
                else run_name = fs::path(args.videoFile).stem().string();
                std::string input_src = buildInputSourceString(
                    args.imageFilePath, args.videoFile, args.cameraIndex, args.rtspUrl);
                run_dir = makeRunDir(args.saveDir, factory_->getModelName() + "_async",
                                     "stream", run_name);
                fs::create_directories(run_dir);
                writeRunInfo(run_dir, argv[0], args.modelPath, input_src);
                if (args.dumpTensors) dump_run_dir_ = run_dir;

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

        std::cout << "[DXAPP] [INFO] Starting async inference..." << std::endl;
        if (args.no_display) std::cout << "Processing... Only FPS will be displayed." << std::endl;

        cv::Mat display_image;

        std::thread displayThr([this, &visualizer, &args, &writer]() {
            displayThread(*visualizer, args.no_display, args.saveMode, writer);
        });

        int buffer_index = 0;
        ie.RegisterCallback([this, postprocessor](dxrt::TensorPtrs& outputs, void* user_data) -> int {  // NOSONAR(cpp:S5008)
            if (!user_data) return 0;
            auto* wrapped = static_cast<AnomalyAsyncUserData*>(user_data);
            AsyncUserData* ud = &wrapped->base;
            auto t_post_start = std::chrono::high_resolution_clock::now();

            // Primary first, then the companions in declared order: teacher and
            // autoencoder are the same shape, so the order is the only thing that
            // identifies them.
            dxrt::TensorPtrs combined = outputs;
            combined.insert(combined.end(), wrapped->companion_outputs.begin(),
                            wrapped->companion_outputs.end());
            writeAsyncDump(*ud, combined);  // primary + companions, as the sync runner dumps

            std::vector<AnomalyResult> results;
            try { results = postprocessor->process(combined, ud->ctx); }
            catch (const std::exception& e) { std::cerr << "[DXAPP] [ERROR] Postprocess error: " << e.what() << std::endl; }

            auto t_post_end = std::chrono::high_resolution_clock::now();
            double t_postprocess = std::chrono::duration<double, std::milli>(t_post_end - t_post_start).count();
            { std::lock_guard<std::mutex> lock(metrics_.metrics_mutex); metrics_.sum_postprocess += t_postprocess; }

            auto now = std::chrono::high_resolution_clock::now();
            {
                std::lock_guard<std::mutex> lock(metrics_.metrics_mutex);
                // Measure inference time (submit → callback)
                double t_inf = std::chrono::duration<double, std::milli>(now - ud->submit_ts).count();
                metrics_.sum_inference += t_inf;
                metrics_.inflight_current--;
                if (!metrics_.first_inference) {
                    auto elapsed = std::chrono::duration<double>(now - metrics_.inflight_last_ts).count();
                    metrics_.inflight_time_sum += metrics_.inflight_current * elapsed;
                }
                metrics_.inflight_last_ts = now;
                metrics_.infer_last_ts = now;
                metrics_.infer_completed++;
                dxapp::progressTick(metrics_);   // [PROGRESS] for front ends (DXAPP_PROGRESS=1)
            }
            metrics_.notifySlot();

            AsyncDepthDisplayArgs display_args;
            display_args.original_frame = std::make_shared<cv::Mat>(ud->display_frame);
            display_args.results = std::make_shared<std::vector<AnomalyResult>>(std::move(results));
            display_args.t_postprocess = t_postprocess;
            display_args.ctx = ud->ctx;
            display_args.save_path = std::move(ud->save_path);
            display_args.frame_index = ud->frame_index;
            display_queue_.push(std::move(display_args));
            delete wrapped;
            return 0;
        });

        auto s_time = std::chrono::high_resolution_clock::now();
        int last_job_id = -1;

        auto processFrameAsync = [&](const cv::Mat& frame) {
            auto t_pre_start = std::chrono::high_resolution_clock::now();
            PreprocessContext ctx;
            cv::Mat preprocessed;
            preprocessor->process(frame, preprocessed, ctx);
            dxapp::displayResize(frame, display_image, SHOW_WINDOW_SIZE_W, SHOW_WINDOW_SIZE_H);
            auto t_pre_end = std::chrono::high_resolution_clock::now();
            {
                std::lock_guard<std::mutex> lock(metrics_.metrics_mutex);
                metrics_.sum_preprocess += std::chrono::duration<double, std::milli>(t_pre_end - t_pre_start).count();
            }
            auto& buf = input_buffers[buffer_index % ASYNC_BUFFER_SIZE];
            fillInputBuffer(buf, preprocessed);
            auto user_data_ptr = std::make_unique<AnomalyAsyncUserData>();
            user_data_ptr->base = AsyncUserData{display_image.clone(), ctx, std::string(), {}};
            armAsyncDump(user_data_ptr->base, dump_run_dir_, preprocessed, std::string(), buffer_index);
            void* user_data = user_data_ptr.release();
            metrics_.waitForSlot();
            {
                std::lock_guard<std::mutex> lock(metrics_.metrics_mutex);
                auto now = std::chrono::high_resolution_clock::now();
                if (metrics_.first_inference) {
                    metrics_.infer_first_ts = now; metrics_.inflight_last_ts = now; metrics_.first_inference = false;
                } else {
                    auto elapsed = std::chrono::duration<double>(now - metrics_.inflight_last_ts).count();
                    metrics_.inflight_time_sum += metrics_.inflight_current * elapsed;
                    metrics_.inflight_last_ts = now;
                }
                metrics_.inflight_current++;
                if (metrics_.inflight_current > metrics_.inflight_max) metrics_.inflight_max = metrics_.inflight_current;
            }
            static_cast<AnomalyAsyncUserData*>(user_data)->base.submit_ts = std::chrono::high_resolution_clock::now();
            static_cast<AnomalyAsyncUserData*>(user_data)->base.frame_index = static_cast<uint64_t>(buffer_index);
            // The companions run BEFORE the primary is submitted, on the same
            // buffer. Two reasons, both load-bearing:
            //  * submitting first and filling afterwards is a data race -- the
            //    callback can fire on a fast primary and read companion_outputs while
            //    this loop is still appending to it;
            //  * the callback cannot run them itself, because `buf` is one slot of a
            //    ring of ASYNC_BUFFER_SIZE and is refilled by then.
            // Frames still overlap each other, which is what the async pipeline is
            // for; only the three networks of ONE frame are serialised.
            for (auto& companion : companions_) {
                dxrt::TensorPtrs extra =
                    companion.second->Run(buf.data(), nullptr, nullptr);
                auto* payload = static_cast<AnomalyAsyncUserData*>(user_data);
                payload->companion_outputs.insert(
                    payload->companion_outputs.end(), extra.begin(), extra.end());
            }
            last_job_id = ie.RunAsync(buf.data(), user_data);
            buffer_index++;
            processCount++;
            // This helper is invoked FROM the pipeline, i.e. the worker thread, so it
            // must not pump: OpenCV's Qt backend binds its QApplication to whichever
            // thread first creates a window, and doing that off the main thread
            // deadlocks in BlockingQueuedConnection. The main thread pumps instead
            // (runPipelineWithDisplay).
            if (!running_) return;
        };

        // The pipeline runs on a WORKER thread; the main thread only services the
        // window. Qt requires imshow/waitKey on the process main thread, so the
        // pipeline is what moves: with pollDisplay() on the submit loop, GUI time was
        // charged to frame submission and re-capped throughput on a real display even
        // after DisplayPump removed the blocking back-pressure.
        auto pipeline = [&]() {
            if (is_image) {
                if (args.saveMode || args.dumpTensors) {
                    std::string run_kind = fs::is_directory(args.imageFilePath) ? "image-dir" : "image";
                    std::string run_name = fs::path(args.imageFilePath).filename().string();
                    std::string input_src = buildInputSourceString(
                        args.imageFilePath, args.videoFile, args.cameraIndex, args.rtspUrl);
                    run_dir = makeRunDir(args.saveDir, factory_->getModelName() + "_async",
                                         run_kind, run_name);
                    fs::create_directories(run_dir);
                    writeRunInfo(run_dir, argv[0], args.modelPath, input_src);
                    if (args.dumpTensors) dump_run_dir_ = run_dir;
                }

                for (int i = 0; i < loopTest && running_ && !g_interrupted(); ++i) {
                    auto t_read_start = std::chrono::high_resolution_clock::now();
                    cv::Mat img = cv::imread(imageFiles[i % imageFiles.size()]);
                    auto t_read_end = std::chrono::high_resolution_clock::now();
                    if (img.empty()) continue;
                    PreprocessContext ctx;
                    cv::Mat preprocessed;
                    auto t_pre_start = std::chrono::high_resolution_clock::now();
                    preprocessor->process(img, preprocessed, ctx);
                    dxapp::displayResize(img, display_image, SHOW_WINDOW_SIZE_W, SHOW_WINDOW_SIZE_H);
                    auto t_pre_end = std::chrono::high_resolution_clock::now();
                    {
                        std::lock_guard<std::mutex> lock(metrics_.metrics_mutex);
                        metrics_.sum_read += std::chrono::duration<double, std::milli>(t_read_end - t_read_start).count();
                        metrics_.sum_preprocess += std::chrono::duration<double, std::milli>(t_pre_end - t_pre_start).count();
                    }
                    auto& buf = input_buffers[buffer_index % ASYNC_BUFFER_SIZE];
                    fillInputBuffer(buf, preprocessed);
                    std::string save_path;
                    if (!run_dir.empty() && args.saveMode) {
                        save_path = dxapp::buildPerImageSavePath(run_dir, factory_->getModelName() + "_async", imageFiles[i % imageFiles.size()], i);
                    }
                    // The WRAPPED payload, exactly as the stream path uses: the
                    // callback casts to it unconditionally, so a plain AsyncUserData
                    // submitted here is read as a wrapper and its companion_outputs
                    // is garbage -- a std::bad_alloc inside the callback.
                    auto ud = std::make_unique<AnomalyAsyncUserData>();
                    ud->base = AsyncUserData{display_image.clone(), ctx, std::move(save_path), {}};
                    armAsyncDump(ud->base, dump_run_dir_, preprocessed, imageFiles[i % imageFiles.size()], buffer_index);
                    metrics_.waitForSlot();
                    {
                        std::lock_guard<std::mutex> lock(metrics_.metrics_mutex);
                        auto now = std::chrono::high_resolution_clock::now();
                        if (metrics_.first_inference) {
                            metrics_.infer_first_ts = now; metrics_.inflight_last_ts = now; metrics_.first_inference = false;
                        } else {
                            auto elapsed = std::chrono::duration<double>(now - metrics_.inflight_last_ts).count();
                            metrics_.inflight_time_sum += metrics_.inflight_current * elapsed;
                            metrics_.inflight_last_ts = now;
                        }
                        metrics_.inflight_current++;
                        if (metrics_.inflight_current > metrics_.inflight_max) metrics_.inflight_max = metrics_.inflight_current;
                    }
                    ud->base.submit_ts = std::chrono::high_resolution_clock::now();
                    ud->base.frame_index = static_cast<uint64_t>(buffer_index);
                    // Companions BEFORE the submit, same reasoning as the stream path.
                    for (auto& companion : companions_) {
                        dxrt::TensorPtrs extra =
                            companion.second->Run(buf.data(), nullptr, nullptr);
                        ud->companion_outputs.insert(ud->companion_outputs.end(),
                                                     extra.begin(), extra.end());
                    }
                    last_job_id = ie.RunAsync(buf.data(), static_cast<void*>(ud.release()));
                    buffer_index++;
                    processCount++;
                    // display is pumped by the main thread (runPipelineWithDisplay)
                    if (!running_) break;
                }
            } else {
                for (int loop_idx = 0; loop_idx < loopTest && running_ && !g_interrupted(); ++loop_idx) {
                    if (loopTest > 1) {
                        if (args.verbose) {
                            std::cout << "\n" << std::string(50, '=') << std::endl;
                            std::cout << "[DXAPP] [INFO] Loop " << (loop_idx + 1) << "/" << loopTest << std::endl;
                            std::cout << std::string(50, '=') << std::endl;
                        }
                    }
                    auto readFrame = [&video](cv::Mat& f) { return readFrameInterruptible(video, f); };
                    cv::Mat frame;
                    while (running_ && !g_interrupted()) {
                        auto t_read_start = std::chrono::high_resolution_clock::now();
                        if (!readFrame(frame)) break;
                        auto t_read_end = std::chrono::high_resolution_clock::now();
                        {
                            std::lock_guard<std::mutex> lock(metrics_.metrics_mutex);
                            metrics_.sum_read += std::chrono::duration<double, std::milli>(t_read_end - t_read_start).count();
                        }
                        processFrameAsync(frame);
                    }
                    // Reopen video for next loop
                    if (loop_idx + 1 >= loopTest || args.videoFile.empty()) continue;
                    video.release();
                    video.open(args.videoFile);
                    if (!video.isOpened()) {
                        std::cerr << "[DXAPP] [ERROR] Failed to reopen video for loop " << (loop_idx + 2) << std::endl;
                        break;
                    }
                }
            }

            // Wait for inference completion while keeping display responsive
            if (last_job_id >= 0) {
                if (!running_) display_queue_.shutdown();
                std::atomic<bool> inference_done{false};
                std::thread waitThread([&ie, last_job_id, &inference_done]() {
                    ie.Wait(last_job_id);
                    inference_done.store(true, std::memory_order_release);
                });
                while (!inference_done.load(std::memory_order_acquire) && running_) {
                    // display is pumped by the main thread (runPipelineWithDisplay)
                    if (!running_) break;
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
                waitThread.join();
            }
            // For images: keep display alive until user closes window
            if (is_image && !args.no_display && display_pump_.guiAvailable()) {
                // Drain remaining rendered frames
                while (running_ && !g_interrupted()) {  // one SIGINT/SIGTERM ends the wait
                    if (!running_) break;
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
            }
            // Frames can still be in flight when the reader hits EOF: a completion
            // callback may not have queued its frame yet, and the display thread may
            // hold buffered ones. Wait until every submitted frame has been rendered
            // (and therefore written) before stopping the consumer — otherwise the
            // tail of a --save video is silently lost. The live-display path never
            // showed this because frames are rendered as they arrive. Bail out if no
            // progress is made for 5 s, so a dropped frame cannot hang shutdown.
            {
                auto last_progress = std::chrono::steady_clock::now();
                int last_rendered = -1;
                while (running_ && !g_interrupted()) {
                    int rendered;
                    int received;
                    {
                        std::lock_guard<std::mutex> lock(metrics_.metrics_mutex);
                        rendered = metrics_.render_completed;
                        received = metrics_.display_received;
                    }
                    // received < processCount: a completion callback has not queued its
                    // frame yet. Callbacks finish out of order and ie.Wait(last_job_id)
                    // waits for the last job only, so without this the display thread
                    // could stop before an earlier frame arrived (no render, no dump).
                    const bool pending = !display_queue_.empty() || received < processCount ||
                                         (args.saveMode && rendered < processCount);
                    if (!pending) break;
                    if (rendered + received != last_rendered) {
                        last_rendered = rendered + received;
                        last_progress = std::chrono::steady_clock::now();
                    } else if (std::chrono::steady_clock::now() - last_progress >
                               std::chrono::seconds(5)) {
                        std::cerr << "[DXAPP] [WARN] Output frames stopped draining; "
                                  << (args.saveMode
                                          ? "saved video may be truncated."
                                          : "the last frames may be missing from the display and "
                                            "DXAPP_VERIFY records.")
                                  << std::endl;
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
            }
        };
        runPipelineWithDisplay(pipeline, display_pump_, args.no_display,
                               [&]() {
                                   running_ = false;
                                   display_queue_.shutdown();
                               });
        running_ = false;
        display_queue_.shutdown();
        // Lossless tail: keep pumping until the display thread has offered and
        // the window has shown its last frames, then stop the pump.
        dxapp::pumpUntilJoined(display_pump_, displayThr);
        display_pump_.stop();
        cv::destroyAllWindows();

        // Total Time ends at the last completed frame: the wait, drain and shutdown above are not processing
        auto e_time = dxapp::asyncRunEnd(metrics_);
        double total_time = std::chrono::duration<double>(e_time - s_time).count();
        if (g_interrupted()) {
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

        printPerformanceSummary(processCount, total_time, !args.no_display, args.saveMode);

        {
            const int emptyStreamStatusCode = emptyStreamStatus(is_image, processCount);
            if (emptyStreamStatusCode != 0) return emptyStreamStatusCode;
        }

        DXRT_TRY_CATCH_END
        return 0;
    }

private:
    std::string dump_run_dir_;  // the run dir when --dump-tensors, else empty
    std::unique_ptr<FactoryT> factory_;
    /// AsyncUserData plus this frame's companion outputs. A wrapper, not an extra
    /// field on AsyncUserData: 15 other runners brace-initialise that shared struct.
    struct AnomalyAsyncUserData {
        AsyncUserData base;
        dxrt::TensorPtrs companion_outputs;
    };

    std::vector<std::pair<std::string, std::unique_ptr<dxrt::InferenceEngine>>>
        companions_;
    std::string model_path_;
    std::atomic<bool> running_{true};
    SafeQueue<AsyncDepthDisplayArgs> display_queue_;
    // Lossy, rate-limited display sink. It replaced a bounded BLOCKING
    // SafeQueue<cv::Mat> fed with result_frame.clone(): once the GUI fell behind,
    // push() blocked the render thread, the display queue filled behind it and the
    // back-pressure reached the DXRT completion callback, so reported FPS measured
    // HighGUI rather than the NPU. offer() cannot block -- it replaces the single
    // pending frame with a refcount bump and no pixel copy.
    DisplayPump display_pump_{"Output", DISPLAY_PUMP_DEFAULT_FPS};
    AsyncProfilingMetrics metrics_;

    CommandLineArgs parseCommandLine(int argc, char* argv[]) {
        CommandLineArgs args;
        std::string app_name = factory_->getModelName() + " Anomaly Detection Async Example";
        cxxopts::Options options(app_name, app_name + " application usage ");
        options.add_options()
            ("m, model_path", "model file (.dxnn, required)", cxxopts::value<std::string>(args.modelPath))
            ("i, image_path", "input image file path or directory", cxxopts::value<std::string>(args.imageFilePath))
            ("v, video_path", "input video file path", cxxopts::value<std::string>(args.videoFile))
            ("c, camera_index", "camera device index", cxxopts::value<int>(args.cameraIndex))
            ("r, rtsp_url", "RTSP stream URL", cxxopts::value<std::string>(args.rtspUrl))
            ("s, save", "Save rendered output to disk", cxxopts::value<bool>(args.saveMode)->default_value("false"))
            ("save-dir", "Base directory for run outputs when using --save/--dump-tensors.", cxxopts::value<std::string>(args.saveDir)->default_value("artifacts/cpp_example"))
            ("dump-tensors", "(Debug) Always dump input/output tensors as .bin files.", cxxopts::value<bool>(args.dumpTensors)->default_value("false"))
            ("l, loop", "Number of inference iterations", cxxopts::value<int>(args.loopTest)->default_value("-1"))
            ("no-display", "will not visualize, only show fps", cxxopts::value<bool>(args.no_display)->default_value("false"))
            ("drop-frames", "display: drop stale frames instead of pacing the pipeline (default: off, every frame is shown)",
             cxxopts::value<bool>(args.drop_frames)->default_value("false"))
            ("config", "Model configuration JSON file path",
             cxxopts::value<std::string>(args.configPath))
            ("show-log", "Enable verbose log output (default: quiet)",
             cxxopts::value<bool>(args.verbose)->default_value("false"))
            ("d, device", "NPU device id(s) to run on, e.g. 0 or 0,1, or all; see dxcli -s (default: all, or DXAPP_DEVICE)",
             cxxopts::value<std::string>(dxapp::DeviceSpec()))
            ("h, help", "print usage");
        auto cmd = options.parse(argc, argv);
        if (cmd.count("help")) { std::cout << options.help() << std::endl; exit(0); }
        return args;
    }

    void validateArguments(const CommandLineArgs& args) {
        // Model resolved/validated in Run() via dxapp::resolveAndValidateModel().

        int sourceCount = 0;
        if (!args.imageFilePath.empty()) sourceCount++;
        if (!args.videoFile.empty()) sourceCount++;
        if (args.cameraIndex >= 0) sourceCount++;
        if (!args.rtspUrl.empty()) sourceCount++;
        if (sourceCount != 1) { dxapp::fatal_error("[DXAPP] [ERROR] Please specify exactly one input source."); }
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

    std::pair<std::vector<std::string>, int> processImagePath(const std::string& imageFilePath, int loopTest) {
        std::vector<std::string> imageFiles;
        if (fs::is_directory(imageFilePath)) {
            for (const auto& entry : fs::directory_iterator(imageFilePath)) {
                if (!fs::is_regular_file(entry.path())) continue;
                std::string ext = entry.path().extension().string();
                std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
                if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp")
                    imageFiles.push_back(entry.path().string());
            }
            std::sort(imageFiles.begin(), imageFiles.end());
            if (imageFiles.empty()) { dxapp::fatal_error("[DXAPP] [ERROR] No image files found."); }
            if (loopTest == -1) loopTest = static_cast<int>(imageFiles.size());
        } else if (fs::is_regular_file(imageFilePath)) {
            imageFiles.push_back(imageFilePath);
            if (loopTest == -1) loopTest = 1;
        } else { dxapp::fatal_error("[DXAPP] [ERROR] Input file not found: " + imageFilePath); }
        return {imageFiles, loopTest};
    }

    bool openVideoCapture(cv::VideoCapture& video, const CommandLineArgs& args) {
        if (args.cameraIndex >= 0) dxapp::openCameraCapture(video, args.cameraIndex);
        else if (!args.rtspUrl.empty()) video.open(args.rtspUrl);
        else video.open(args.videoFile);
        return video.isOpened();
    }

    void displayThread(IVisualizer<AnomalyResult>& visualizer, bool no_display,
                       bool save_on, cv::VideoWriter& writer) {
        // Render + save + hand one frame to the main-thread display. Extracted so
        // the reorder buffer below can emit frames strictly in submit order.
        auto renderArgs = [&](AsyncDepthDisplayArgs& args) {
            // DXAPP_VERIFY: here, where the reorder buffer releases the frame (one
            // thread, input order), not in the dxrt completion callback.
            if (args.results && args.original_frame) {
                verify::dumpVerifyJson(*args.results, model_path_, "anomaly_detection",
                                       args.original_frame->rows, args.original_frame->cols);
            }
            if (!args.original_frame || args.original_frame->empty()) return;
            const bool need_render = mustRenderFrame(
                no_display, save_on, args.save_path, display_pump_);
            cv::Mat result_frame;
            if (need_render) {
                auto t_render_start = std::chrono::high_resolution_clock::now();
                result_frame = args.original_frame->clone();
                if (args.results) result_frame = visualizer.draw(result_frame, *args.results, args.ctx);
                auto t_render_end = std::chrono::high_resolution_clock::now();
                {
                    std::lock_guard<std::mutex> lock(metrics_.metrics_mutex);
                    metrics_.sum_render += std::chrono::duration<double, std::milli>(t_render_end - t_render_start).count();
                    metrics_.render_completed++;
                }
            }
            if (!args.save_path.empty() && !result_frame.empty()) {
                cv::imwrite(args.save_path, result_frame);
                if (verbose_) {
                    std::cout << "\n[DXAPP] [INFO] Saved output image: " << fs::absolute(args.save_path).string() << std::endl;
                }
            }
            if (save_on && writer.isOpened() && !result_frame.empty()) dxapp::writeToVideo(writer, result_frame, SHOW_WINDOW_SIZE_W, SHOW_WINDOW_SIZE_H);
            dxapp::saveDebugImage(result_frame);
            // Push rendered frame for main-thread display (imshow must run on main thread for Qt)
            if (!no_display && !result_frame.empty()) {
                display_pump_.offer(result_frame);
            }
        };

        // In-order display: completion order is not submission order, and frames
        // are written to the VideoWriter as they are rendered. See frame_reorder.hpp.
        FrameReorderBuffer<AsyncDepthDisplayArgs> reorder(metrics_.max_inflight * 2);

        while (running_ || !display_queue_.empty()) {
            AsyncDepthDisplayArgs args;
            if (!display_queue_.try_pop(args, std::chrono::milliseconds(100))) continue;
            { std::lock_guard<std::mutex> lock(metrics_.metrics_mutex); metrics_.display_received++; }
            reorder.push(std::move(args), renderArgs);
        }
        reorder.drain(renderArgs);
    }

    /** Service the display once on the main thread. Returns false if the user quit.
     *
     * All HighGUI work happens in DisplayPump::pump(): at most one frame per tick
     * subject to the rate cap, exactly one waitKey, and window creation / close
     * detection inside the pump.
     */
    bool pollDisplay() {
        const auto t0 = std::chrono::high_resolution_clock::now();
        const bool keep_going = display_pump_.pump();
        const auto t1 = std::chrono::high_resolution_clock::now();
        if (display_pump_.guiAvailable()) {
            std::lock_guard<std::mutex> lock(metrics_.metrics_mutex);
            metrics_.sum_display += std::chrono::duration<double, std::milli>(t1 - t0).count();
            metrics_.display_completed++;
        }
        if (!keep_going) {
            running_ = false;
            display_queue_.shutdown();
            display_pump_.stop();
        }
        return keep_going;
    }

    void printPerformanceSummary(int total_frames, double total_time_sec, bool /*display_on*/, bool save_on = false) {
        std::lock_guard<std::mutex> lock(metrics_.metrics_mutex);
        if (metrics_.infer_completed == 0) return;
        double avg_read = metrics_.sum_read / metrics_.infer_completed;
        double avg_pre = metrics_.sum_preprocess / metrics_.infer_completed;
        double avg_inf = metrics_.sum_inference / metrics_.infer_completed;
        double avg_post = metrics_.sum_postprocess / metrics_.infer_completed;
        auto inflight_time_window = std::chrono::duration<double>(metrics_.infer_last_ts - metrics_.infer_first_ts).count();
        double infer_tp = (inflight_time_window > 0) ? metrics_.infer_completed / inflight_time_window : 0.0;
        double inflight_avg = (inflight_time_window > 0) ? metrics_.inflight_time_sum / inflight_time_window : 0.0;
        auto printRow = [&](const char* name, double avg_ms, double fps, const char* suffix = "") {
            std::cout << " " << std::left << std::setw(15) << name << std::right << std::setw(8)
                      << std::fixed << std::setprecision(2) << avg_ms << " ms     " << std::setw(6)
                      << std::setprecision(1) << fps << " FPS" << suffix << std::endl;
        };
        std::cout << "\n==================================================" << std::endl;
        std::cout << "               PERFORMANCE SUMMARY                " << std::endl;
        std::cout << "==================================================" << std::endl;
        std::cout << " Pipeline Step   Avg Latency     Throughput     " << std::endl;
        std::cout << "--------------------------------------------------" << std::endl;
        printRow("Read", avg_read, avg_read > 0 ? 1000.0/avg_read : 0.0);
        printRow("Preprocess", avg_pre, avg_pre > 0 ? 1000.0/avg_pre : 0.0);
        printRow("Inference", avg_inf, infer_tp, "*");
        printRow("Postprocess", avg_post, avg_post > 0 ? 1000.0/avg_post : 0.0);
        if (metrics_.render_completed > 0 && metrics_.sum_render > 0) {
            double avg_render = metrics_.sum_render / metrics_.render_completed;
            printRow("Render", avg_render, avg_render > 0 ? 1000.0/avg_render : 0.0);
        }
        if (save_on && metrics_.sum_save > 0) {
            double avg_save = metrics_.sum_save / metrics_.infer_completed;
            printRow("Save", avg_save, avg_save > 0 ? 1000.0/avg_save : 0.0);
        }
        // Display cost comes from the pump now: the pipeline no longer calls
        // pollDisplay(), so metrics_.sum_display stays empty and the row would vanish.
        // The drop count ships with it -- discarding stale frames is HOW the display
        // stays off the critical path, so it must be visible, not look like lost work.
        if (display_pump_.shown() > 0) {
            const double avg_display = display_pump_.avgShowMs();
            printRow("Display", avg_display, avg_display > 0 ? 1000.0/avg_display : 0.0);
            std::cout << " Display shown    : " << std::setw(6) << display_pump_.shown();
            if (display_pump_.dropStale()) {
                std::cout << "   dropped (stale): " << display_pump_.dropped();
            }
            std::cout << std::endl;
        }
        std::cout << "--------------------------------------------------" << std::endl;
        std::cout << " * Async: turnaround latency (submit to callback)" << std::endl;
        std::cout << "   Throughput measured independently" << std::endl;
        std::cout << "--------------------------------------------------" << std::endl;
        std::cout << " " << std::left << std::setw(19) << "Infer Completed" << " :    " << metrics_.infer_completed << std::endl;
        std::cout << " " << std::left << std::setw(19) << "Infer Inflight Avg" << " :    " << std::fixed << std::setprecision(1) << inflight_avg << std::endl;
        std::cout << " " << std::left << std::setw(19) << "Infer Inflight Max" << " :      " << metrics_.inflight_max << std::endl;
        std::cout << "--------------------------------------------------" << std::endl;
        std::cout << " " << std::left << std::setw(19) << "Total Frames" << " :    " << total_frames << std::endl;
        std::cout << " " << std::left << std::setw(19) << "Total Time" << " :    " << std::fixed << std::setprecision(1) << total_time_sec << " s" << std::endl;
        double overall_fps = (total_time_sec > 0) ? total_frames / total_time_sec : 0.0;
        std::cout << " " << std::left << std::setw(19) << "Overall FPS" << " :   " << std::fixed << std::setprecision(1) << overall_fps << " FPS" << std::endl;
        std::cout << "==================================================" << std::endl;
    }
};

}  // namespace dxapp

#endif  // ASYNC_ANOMALY_RUNNER_HPP
