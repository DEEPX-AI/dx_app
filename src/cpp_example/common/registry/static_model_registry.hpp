/**
 * @file static_model_registry.hpp
 * @brief IModelRegistry backed by the generated tables.
 *
 * Swapping this for a dlopen-based registry changes nothing above it: the
 * graph schema, the executors, the router and the visualizer all name only
 * i_registry.hpp.
 *
 * WHY THIS FILE IS NOT UNDER common/graph/
 * ----------------------------------------
 * This is a CONCRETE registry, and common/graph/ is the engine. Engine code
 * never names or includes a concrete registry, so this one lives outside the
 * engine's directory rather than inside it as an exception: an engine file
 * that included it would have to reach outside the engine's include surface
 * for a path that names a registry.
 *
 * The generated build/generated/graph_registry_*.cpp tables are the
 * translation units that include this header.
 */
#ifndef DXAPP_REGISTRY_STATIC_MODEL_REGISTRY_HPP
#define DXAPP_REGISTRY_STATIC_MODEL_REGISTRY_HPP

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "common/graph/i_registry.hpp"

namespace dxapp {
namespace graph {

/// How the generated tables hand a model's constructor to the registry.
/// Deliberately a plain function pointer, not a std::function: the generated
/// tables hold one per model as static data, and a function pointer costs
/// nothing to store.
typedef std::unique_ptr<IStage> (*StageMaker)(const std::string& model_path,
                                              const ModelInfo& info,
                                              const StageParams& params);

class StaticModelRegistry : public IModelRegistry {
 public:
    /// Populates itself from the generated tables.
    StaticModelRegistry();

    /// Called once per model by the generated tables. maker may be NULL for
    /// a model registered without a usable factory (info.ready is false and
    /// info.not_ready_reason says why).
    void Add(const ModelInfo& info, StageMaker maker);

    const ModelInfo* find(const std::string& model_name) const;
    std::vector<ModelInfo> list() const;
    std::unique_ptr<IStage> createStage(const std::string& model_name,
                                        const std::string& model_path,
                                        const StageParams& params) const;
    /// createStage with the node's buffer count in effect while the engine opens.
    std::unique_ptr<IStage> createStageWith(const std::string& model_name,
                                            const std::string& model_path,
                                            const StageParams& params,
                                            const EngineOptions& engine) const;

 private:
    std::map<std::string, ModelInfo> infos_;
    std::map<std::string, StageMaker> makers_;
    std::vector<std::string> order_;  ///< registration order, for list()
};

/// Defined in the generated graph_registry_all.cpp.
void RegisterAllGraphModels(StaticModelRegistry* registry);

}  // namespace graph
}  // namespace dxapp

#endif  // DXAPP_REGISTRY_STATIC_MODEL_REGISTRY_HPP
