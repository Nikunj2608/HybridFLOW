#pragma once
#include <unordered_map>
#include <string>
#include <fstream>
#include <sstream>
#include <mutex>
#include <cstdlib>

namespace hf {
inline std::unordered_map<std::string, std::string>& manifest() {
    static std::unordered_map<std::string, std::string> m;
    static bool loaded = false;
    static std::mutex mu;
    if (!loaded) {
        std::lock_guard<std::mutex> lock(mu);
        if (!loaded) {
            const char* env = std::getenv("HYBRIDFLOW_MANIFEST");
            std::string path = env ? std::string(env) : "manifest.csv";
            std::ifstream in(path);
            std::string line;
            // skip header
            std::getline(in, line);
            while (std::getline(in, line)) {
                std::istringstream ss(line);
                std::string id, decision;
                if (std::getline(ss, id, ',') && std::getline(ss, decision)) {
                    m[id] = decision;
                }
            }
            loaded = true;
        }
    }
    return m;
}

inline bool choose_gpu(const std::string& id) {
    auto& m = manifest();
    auto it = m.find(id);
    if (it == m.end()) return false; // default CPU if unknown
    return (it->second == "GPU");
}

#define HF_STR1(x) #x
#define HF_STR(x) HF_STR1(x)
#define HF_KEY (__FILE__ ":" HF_STR(__LINE__))

#define HF_DISPATCH(cpu_call, gpu_call) \
    do { \
        if (hf::choose_gpu(HF_KEY)) { gpu_call; } else { cpu_call; } \
    } while(0)

} // namespace hf
