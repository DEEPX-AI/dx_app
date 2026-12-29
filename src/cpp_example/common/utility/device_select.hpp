/**
 * @file device_select.hpp
 * @brief --device: run an example on chosen NPU devices only.
 *
 * A host can carry more than one NPU device (`dxcli -s` lists them as
 * "Device 0", "Device 1", ...). By default DX-RT spreads work over all of
 * them. `--device` (or the DXAPP_DEVICE environment variable, which the
 * option overrides) narrows that to a list of device ids:
 *
 *   --device 1        device 1
 *   --device 0,1      devices 0 and 1
 *   --device all      no restriction (the default)
 *
 * Devices are named by id only, never by type: two devices of the same type
 * can sit in one host.
 *
 * The spec is process-wide: each runner binds the option to DeviceSpec() and
 * every dxrt::InferenceOption the process builds passes through
 * ApplyDeviceSelection(), so a model's companion engines and graph stages land
 * on the same devices as its main engine.
 */
#ifndef DXAPP_UTILITY_DEVICE_SELECT_HPP
#define DXAPP_UTILITY_DEVICE_SELECT_HPP

#include <dxrt/dxrt_api.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace dxapp {

/// The --device value for this process; empty = not given on the command line.
inline std::string& DeviceSpec() {
    static std::string spec;
    return spec;
}

namespace device_select_detail {

inline std::string Trim(const std::string& s) {
    const auto b = s.find_first_not_of(" \t");
    if (b == std::string::npos) return "";
    const auto e = s.find_last_not_of(" \t");
    return s.substr(b, e - b + 1);
}

inline std::string Lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

inline bool IsNumber(const std::string& s) {
    return !s.empty() && s.size() <= 6 &&
           std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isdigit(c) != 0; });
}

}  // namespace device_select_detail

/**
 * Turn a spec into device ids, given how many devices there are.
 * Empty or "all" yields an empty list, which DX-RT reads as "every device".
 * Throws std::invalid_argument on anything that is not an id in range.
 */
inline std::vector<int> ResolveDeviceSpec(const std::string& spec, int device_count) {
    namespace d = device_select_detail;
    const std::string range =
        device_count > 0 ? "0.." + std::to_string(device_count - 1) : std::string("none found");
    std::vector<int> ids;
    std::stringstream ss(spec);
    std::string token;
    while (std::getline(ss, token, ',')) {
        token = d::Trim(token);
        if (token.empty()) continue;
        if (d::Lower(token) == "all") return {};
        if (!d::IsNumber(token)) {
            throw std::invalid_argument("--device " + token +
                                        ": expected device ids such as 0 or 0,1, or all "
                                        "(device ids: " + range + ", see dxcli -s)");
        }
        const int id = std::stoi(token);
        if (id >= device_count) {
            throw std::invalid_argument("--device " + token + ": no such device (device ids: " +
                                        range + ", see dxcli -s)");
        }
        if (std::find(ids.begin(), ids.end(), id) == ids.end()) ids.push_back(id);
    }
    std::sort(ids.begin(), ids.end());
    return ids;
}

/**
 * The device ids this process is restricted to; empty = no restriction.
 * Resolved once from --device, else DXAPP_DEVICE. A bad spec ends the process.
 */
inline const std::vector<int>& SelectedDevices() {
    static const std::vector<int> ids = [] {
        std::string spec = DeviceSpec();
        if (spec.empty()) {
            const char* env = std::getenv("DXAPP_DEVICE");
            if (env) spec = env;
        }
        if (device_select_detail::Trim(spec).empty()) return std::vector<int>{};
        try {
            std::vector<int> resolved =
                ResolveDeviceSpec(spec, dxrt::DeviceStatus::GetDeviceCount());
            if (!resolved.empty()) {
                std::cout << "[DXAPP] [INFO] NPU device selection:";
                for (int id : resolved) std::cout << " " << id;
                std::cout << std::endl;
            }
            return resolved;
        } catch (const std::invalid_argument& e) {
            std::cerr << "[DXAPP] [ERROR] " << e.what() << std::endl;
            std::exit(1);
        }
    }();
    return ids;
}

/// Restrict `option` to the selected devices; leaves it alone when none are selected.
inline void ApplyDeviceSelection(dxrt::InferenceOption& option) {
    const std::vector<int>& ids = SelectedDevices();
    if (!ids.empty()) option.devices = ids;
}

}  // namespace dxapp

#endif  // DXAPP_UTILITY_DEVICE_SELECT_HPP
