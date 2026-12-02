#include <cuda_runtime.h>
#include <nvml.h>

#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>

constexpr int MAX_PWD_LEN = 8;
constexpr int DEFAULT_PWD_LEN = 6;
constexpr int THREADS_PER_BLOCK = 256;
constexpr uint32_t MAX_BATCH_PREFIXES = 1048576;

const char DEFAULT_CHARSET[] =
    "abcdefghijklmnopqrstuvwxyz"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "0123456789"
    "!@#$%^&*-_+=";

__constant__ char d_charset[128];
__constant__ uint32_t d_target_lo;
__constant__ uint32_t d_target_hi;

static volatile std::sig_atomic_t g_interrupted = 0;
void signal_handler(int) { g_interrupted = 1; }

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = call;                                                \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "\n[CUDA Error] %s:%d: %s\n", __FILE__, __LINE__,  \
                    cudaGetErrorString(err));                                  \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

struct GpuTelemetry {
    bool available = false;
    nvmlDevice_t device{};
    std::string device_name = "Unknown GPU";
    int sm_count = 0;
    int compute_major = 0;
    int compute_minor = 0;
    unsigned int gpu_util = 0;
    unsigned int power_w = 0;
    unsigned int temp_c = 0;
    uint64_t mem_used_mb = 0;
    uint64_t mem_total_mb = 0;

    void init(int cuda_device_id) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, cuda_device_id) == cudaSuccess) {
            device_name = prop.name;
            sm_count = prop.multiProcessorCount;
            compute_major = prop.major;
            compute_minor = prop.minor;
        }

        if (nvmlInit_v2() != NVML_SUCCESS) {
            available = false;
            return;
        }

        char pci_bus_id[64];
        if (cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), cuda_device_id) == cudaSuccess) {
            if (nvmlDeviceGetHandleByPciBusId_v2(pci_bus_id, &device) == NVML_SUCCESS) {
                available = true;
                return;
            }
        }

        if (nvmlDeviceGetHandleByIndex_v2(static_cast<unsigned int>(cuda_device_id), &device) == NVML_SUCCESS) {
            available = true;
        } else {
            nvmlShutdown();
            available = false;
        }
    }

    void poll() {
        if (!available) return;

        nvmlUtilization_t util{};
        if (nvmlDeviceGetUtilizationRates(device, &util) == NVML_SUCCESS) {
            gpu_util = util.gpu;
        }

        nvmlMemory_t mem{};
        if (nvmlDeviceGetMemoryInfo(device, &mem) == NVML_SUCCESS) {
            mem_used_mb = mem.used / (1024ULL * 1024ULL);
            mem_total_mb = mem.total / (1024ULL * 1024ULL);
        }

        unsigned int mw = 0;
        if (nvmlDeviceGetPowerUsage(device, &mw) == NVML_SUCCESS) {
            power_w = mw / 1000;
        }

        unsigned int temp = 0;
        if (nvmlDeviceGetTemperature(device, NVML_TEMPERATURE_GPU, &temp) == NVML_SUCCESS) {
            temp_c = temp;
        }
    }

    void shutdown() {
        if (available) {
            nvmlShutdown();
            available = false;
        }
    }
};

__global__ void int32_odometer_search_kernel(
    uint64_t base_prefix_idx,
    uint32_t prefix_count,
    int pwd_len,
    uint32_t charset_len,
    int* __restrict__ d_found_flag,
    uint32_t* __restrict__ d_matched_lo,
    uint32_t* __restrict__ d_matched_hi)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= prefix_count) return;

    uint64_t p_idx = base_prefix_idx + static_cast<uint64_t>(tid);
    uint64_t r64 = static_cast<uint64_t>(charset_len);
    uint32_t r = charset_len;

    uint8_t chars[MAX_PWD_LEN] = {0};

    for (int i = pwd_len - 2; i >= 0; --i) {
        uint64_t q = p_idx / r64;
        chars[i] = static_cast<uint8_t>(d_charset[p_idx - q * r64]);
        p_idx = q;
    }

    uint32_t lo = static_cast<uint32_t>(chars[0]) |
                  (static_cast<uint32_t>(chars[1]) << 8) |
                  (static_cast<uint32_t>(chars[2]) << 16) |
                  (static_cast<uint32_t>(chars[3]) << 24);

    uint32_t hi = static_cast<uint32_t>(chars[4]) |
                  (static_cast<uint32_t>(chars[5]) << 8) |
                  (static_cast<uint32_t>(chars[6]) << 16) |
                  (static_cast<uint32_t>(chars[7]) << 24);

    uint32_t target_lo = d_target_lo;
    uint32_t target_hi = d_target_hi;
    int last_pos = pwd_len - 1;

    if (last_pos < 4) {
        uint32_t shift = static_cast<uint32_t>(last_pos) * 8u;
        uint32_t clear_mask = ~(0xFFu << shift);
        uint32_t lo_base = lo & clear_mask;

        for (uint32_t c_last = 0; c_last < r; ++c_last) {
            uint32_t cand_lo = lo_base | (static_cast<uint32_t>(static_cast<uint8_t>(d_charset[c_last])) << shift);
            if (cand_lo == target_lo && hi == target_hi) {
                if (atomicCAS(d_found_flag, 0, 1) == 0) {
                    *d_matched_lo = cand_lo;
                    *d_matched_hi = hi;
                }
                return;
            }
        }
    } else {
        uint32_t shift = static_cast<uint32_t>(last_pos - 4) * 8u;
        uint32_t clear_mask = ~(0xFFu << shift);
        uint32_t hi_base = hi & clear_mask;

        for (uint32_t c_last = 0; c_last < r; ++c_last) {
            uint32_t cand_hi = hi_base | (static_cast<uint32_t>(static_cast<uint8_t>(d_charset[c_last])) << shift);
            if (lo == target_lo && cand_hi == target_hi) {
                if (atomicCAS(d_found_flag, 0, 1) == 0) {
                    *d_matched_lo = lo;
                    *d_matched_hi = cand_hi;
                }
                return;
            }
        }
    }
}

void pack_password(const std::string& pwd, uint32_t& lo, uint32_t& hi) {
    uint8_t bytes[MAX_PWD_LEN] = {0};
    for (size_t i = 0; i < pwd.size() && i < MAX_PWD_LEN; ++i) {
        bytes[i] = static_cast<uint8_t>(pwd[i]);
    }
    lo = static_cast<uint32_t>(bytes[0]) |
         (static_cast<uint32_t>(bytes[1]) << 8) |
         (static_cast<uint32_t>(bytes[2]) << 16) |
         (static_cast<uint32_t>(bytes[3]) << 24);

    hi = static_cast<uint32_t>(bytes[4]) |
         (static_cast<uint32_t>(bytes[5]) << 8) |
         (static_cast<uint32_t>(bytes[6]) << 16) |
         (static_cast<uint32_t>(bytes[7]) << 24);
}

std::string unpack_password(uint32_t lo, uint32_t hi, int pwd_len) {
    char buf[MAX_PWD_LEN + 1] = {0};
    uint8_t bytes[MAX_PWD_LEN];
    bytes[0] = static_cast<uint8_t>(lo & 0xFFu);
    bytes[1] = static_cast<uint8_t>((lo >> 8) & 0xFFu);
    bytes[2] = static_cast<uint8_t>((lo >> 16) & 0xFFu);
    bytes[3] = static_cast<uint8_t>((lo >> 24) & 0xFFu);
    bytes[4] = static_cast<uint8_t>(hi & 0xFFu);
    bytes[5] = static_cast<uint8_t>((hi >> 8) & 0xFFu);
    bytes[6] = static_cast<uint8_t>((hi >> 16) & 0xFFu);
    bytes[7] = static_cast<uint8_t>((hi >> 24) & 0xFFu);

    for (int i = 0; i < pwd_len; ++i) {
        buf[i] = static_cast<char>(bytes[i]);
    }
    buf[pwd_len] = '\0';
    return std::string(buf);
}

std::string format_duration(double seconds) {
    if (seconds < 0.0 || std::isnan(seconds) || std::isinf(seconds)) {
        return "--:--:--";
    }
    uint64_t total_sec = static_cast<uint64_t>(seconds);
    uint64_t hrs = total_sec / 3600;
    uint64_t mins = (total_sec % 3600) / 60;
    uint64_t secs = total_sec % 60;

    char buf[32];
    if (hrs > 99) {
        snprintf(buf, sizeof(buf), "%lluh %02llum",
                 static_cast<unsigned long long>(hrs),
                 static_cast<unsigned long long>(mins));
    } else {
        snprintf(buf, sizeof(buf), "%02llu:%02llu:%02llu",
                 static_cast<unsigned long long>(hrs),
                 static_cast<unsigned long long>(mins),
                 static_cast<unsigned long long>(secs));
    }
    return std::string(buf);
}

std::string format_rate(double ops_per_sec) {
    char buf[32];
    if (ops_per_sec >= 1e9) {
        snprintf(buf, sizeof(buf), "%.3f GH/s", ops_per_sec / 1e9);
    } else if (ops_per_sec >= 1e6) {
        snprintf(buf, sizeof(buf), "%.2f MH/s", ops_per_sec / 1e6);
    } else if (ops_per_sec >= 1e3) {
        snprintf(buf, sizeof(buf), "%.2f KH/s", ops_per_sec / 1e3);
    } else {
        snprintf(buf, sizeof(buf), "%.0f H/s", ops_per_sec);
    }
    return std::string(buf);
}

std::string format_commas(uint64_t val) {
    std::string s = std::to_string(val);
    int insert_pos = static_cast<int>(s.length()) - 3;
    while (insert_pos > 0) {
        s.insert(insert_pos, ",");
        insert_pos -= 3;
    }
    return s;
}

std::string generate_random_password(const std::string& charset, int length) {
    std::random_device rd;
    std::mt19937_64 gen(rd());
    std::uniform_int_distribution<size_t> dist(0, charset.size() - 1);

    std::string pwd;
    pwd.reserve(length);
    for (int i = 0; i < length; ++i) {
        pwd.push_back(charset[dist(gen)]);
    }
    return pwd;
}

void render_dashboard(
    uint64_t completed,
    uint64_t total,
    double elapsed_sec,
    double inst_rate,
    double avg_rate,
    double peak_rate,
    const GpuTelemetry& telemetry,
    bool first_draw)
{
    if (!first_draw) {
        printf("\033[6A");
    }

    double pct = (total > 0) ? (100.0 * static_cast<double>(completed) / static_cast<double>(total)) : 0.0;
    if (pct > 100.0) pct = 100.0;

    double eta_sec = (avg_rate > 0.0 && completed < total)
                         ? static_cast<double>(total - completed) / avg_rate
                         : 0.0;

    const int bar_width = 36;
    int filled = static_cast<int>((pct / 100.0) * bar_width);
    std::string bar;
    for (int i = 0; i < bar_width; ++i) {
        if (i < filled) bar += "\xE2\x96\x88";
        else if (i == filled && pct < 100.0) bar += "\xE2\x96\x92";
        else bar += "\xE2\x96\x91";
    }

    std::string telemetry_str;
    if (telemetry.available) {
        char tbuf[128];
        snprintf(tbuf, sizeof(tbuf), "Util: %3u%% | Power: %3u W | Temp: %2u C | VRAM: %llu/%llu MB",
                 telemetry.gpu_util,
                 telemetry.power_w,
                 telemetry.temp_c,
                 static_cast<unsigned long long>(telemetry.mem_used_mb),
                 static_cast<unsigned long long>(telemetry.mem_total_mb));
        telemetry_str = tbuf;
    } else {
        telemetry_str = "NVML Telemetry Unavailable";
    }

    printf("\033[2K  \033[1;36mProgress  :\033[0m %6.2f%% |%s|\n", pct, bar.c_str());
    printf("\033[2K  \033[1;37mChecked   :\033[0m %s / %s\n",
           format_commas(completed).c_str(), format_commas(total).c_str());
    printf("\033[2K  \033[1;37mTiming    :\033[0m Elapsed %s  |  ETA %s\n",
           format_duration(elapsed_sec).c_str(), format_duration(eta_sec).c_str());
    printf("\033[2K  \033[1;32mThroughput:\033[0m %s (Inst) | %s (Avg) | %s (Peak)\n",
           format_rate(inst_rate).c_str(), format_rate(avg_rate).c_str(), format_rate(peak_rate).c_str());
    printf("\033[2K  \033[1;33mTelemetry :\033[0m %s\n", telemetry_str.c_str());
    printf("\033[2K  ------------------------------------------------------------------------------\n");

    fflush(stdout);
}

int main(int argc, char** argv) {
    std::signal(SIGINT, signal_handler);

    int pwd_len = DEFAULT_PWD_LEN;
    int device_id = 0;
    std::string charset = DEFAULT_CHARSET;
    std::string custom_target;

    if (argc >= 2) {
        pwd_len = std::atoi(argv[1]);
        if (pwd_len < 1 || pwd_len > MAX_PWD_LEN) {
            fprintf(stderr, "Error: Password length must be between 1 and %d.\n", MAX_PWD_LEN);
            return EXIT_FAILURE;
        }
    }
    if (argc >= 3) {
        device_id = std::atoi(argv[2]);
    }
    if (argc >= 4) {
        custom_target = argv[3];
        pwd_len = static_cast<int>(custom_target.size());
        if (pwd_len < 1 || pwd_len > MAX_PWD_LEN) {
            fprintf(stderr, "Error: Target length must be between 1 and %d.\n", MAX_PWD_LEN);
            return EXIT_FAILURE;
        }
        for (char c : custom_target) {
            if (charset.find(c) == std::string::npos) {
                fprintf(stderr, "Error: Character '%c' is outside active charset.\n", c);
                return EXIT_FAILURE;
            }
        }
    }

    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_id < 0 || device_id >= device_count) {
        fprintf(stderr, "Error: Invalid CUDA device ID %d (Available: 0..%d).\n",
                device_id, device_count - 1);
        return EXIT_FAILURE;
    }

    CUDA_CHECK(cudaSetDevice(device_id));

    GpuTelemetry telemetry;
    telemetry.init(device_id);
    telemetry.poll();

    uint32_t charset_len = static_cast<uint32_t>(charset.size());
    uint64_t total_prefixes = 1;
    for (int i = 0; i < pwd_len - 1; ++i) {
        total_prefixes *= charset_len;
    }
    uint64_t total_combinations = total_prefixes * charset_len;

    std::string target_pwd = custom_target.empty()
                                 ? generate_random_password(charset, pwd_len)
                                 : custom_target;

    uint32_t target_lo = 0;
    uint32_t target_hi = 0;
    pack_password(target_pwd, target_lo, target_hi);

    CUDA_CHECK(cudaMemcpyToSymbol(d_charset, charset.c_str(), charset_len));
    CUDA_CHECK(cudaMemcpyToSymbol(d_target_lo, &target_lo, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_target_hi, &target_hi, sizeof(uint32_t)));

    int* d_found_flag = nullptr;
    uint32_t* d_matched_lo = nullptr;
    uint32_t* d_matched_hi = nullptr;
    int* h_found_flag_pinned = nullptr;

    CUDA_CHECK(cudaMalloc(&d_found_flag, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_matched_lo, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_matched_hi, sizeof(uint32_t)));
    CUDA_CHECK(cudaHostAlloc(&h_found_flag_pinned, sizeof(int), cudaHostAllocDefault));

    CUDA_CHECK(cudaMemset(d_found_flag, 0, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_matched_lo, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_matched_hi, 0, sizeof(uint32_t)));
    *h_found_flag_pinned = 0;

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    printf("\n");
    printf("  ==============================================================================\n");
    printf("   CUDA INT32 ODOMETER KEYSPACE SEARCH & BENCHMARK\n");
    printf("  ==============================================================================\n");
    printf("   Device [%d]      : %s (CC %d.%d, %d SMs)\n",
           device_id, telemetry.device_name.c_str(),
           telemetry.compute_major, telemetry.compute_minor, telemetry.sm_count);
    printf("   Kernel Profile  : Pure INT32 Register Odometer + 32-Bit SWAR Compare\n");
    printf("   Charset Size (R): %u characters\n", charset_len);
    printf("   Password Len (L): %d characters\n", pwd_len);
    printf("   Keyspace (R^L)  : %s combinations\n", format_commas(total_combinations).c_str());
    printf("   Target Password : \033[1;35m%s\033[0m\n", target_pwd.c_str());
    printf("  ------------------------------------------------------------------------------\n");

    printf("\033[?25l");

    auto start_time = std::chrono::steady_clock::now();
    auto last_ui_time = start_time;
    uint64_t last_ui_checked = 0;

    uint64_t current_prefix = 0;
    uint64_t checked_combinations = 0;
    double peak_rate = 0.0;
    bool first_draw = true;

    render_dashboard(0, total_combinations, 0.0, 0.0, 0.0, 0.0, telemetry, first_draw);
    first_draw = false;

    while (current_prefix < total_prefixes && *h_found_flag_pinned == 0 && !g_interrupted) {
        uint64_t remaining_prefixes = total_prefixes - current_prefix;
        uint32_t batch_prefixes = (remaining_prefixes < MAX_BATCH_PREFIXES)
                                      ? static_cast<uint32_t>(remaining_prefixes)
                                      : MAX_BATCH_PREFIXES;

        uint32_t blocks = (batch_prefixes + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
        int32_odometer_search_kernel<<<blocks, THREADS_PER_BLOCK, 0, stream>>>(
            current_prefix,
            batch_prefixes,
            pwd_len,
            charset_len,
            d_found_flag,
            d_matched_lo,
            d_matched_hi);

        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(h_found_flag_pinned, d_found_flag, sizeof(int),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        current_prefix += batch_prefixes;
        checked_combinations += static_cast<uint64_t>(batch_prefixes) * charset_len;

        auto now = std::chrono::steady_clock::now();
        double since_last_ui = std::chrono::duration<double>(now - last_ui_time).count();

        if (since_last_ui >= 0.10 || *h_found_flag_pinned != 0 || current_prefix >= total_prefixes) {
            double total_elapsed = std::chrono::duration<double>(now - start_time).count();
            double inst_rate = (since_last_ui > 0.0)
                                   ? static_cast<double>(checked_combinations - last_ui_checked) / since_last_ui
                                   : 0.0;
            double avg_rate = (total_elapsed > 0.0)
                                  ? static_cast<double>(checked_combinations) / total_elapsed
                                  : 0.0;

            if (total_elapsed > 0.15 && inst_rate > peak_rate) {
                peak_rate = inst_rate;
            }

            telemetry.poll();
            render_dashboard(checked_combinations, total_combinations, total_elapsed,
                             inst_rate, avg_rate, peak_rate, telemetry, first_draw);

            last_ui_time = now;
            last_ui_checked = checked_combinations;
        }
    }

    printf("\033[?25h");

    auto end_time = std::chrono::steady_clock::now();
    double total_sec = std::chrono::duration<double>(end_time - start_time).count();
    double avg_rate = (total_sec > 0.0) ? static_cast<double>(checked_combinations) / total_sec : 0.0;
    double normalized_score = avg_rate / 1e9;
    double efficiency_per_sm = (telemetry.sm_count > 0)
                                   ? (normalized_score / static_cast<double>(telemetry.sm_count))
                                   : 0.0;

    if (*h_found_flag_pinned != 0) {
        uint32_t h_matched_lo = 0;
        uint32_t h_matched_hi = 0;
        CUDA_CHECK(cudaMemcpy(&h_matched_lo, d_matched_lo, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_matched_hi, d_matched_hi, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        std::string recovered_pwd = unpack_password(h_matched_lo, h_matched_hi, pwd_len);

        printf("\n  ==============================================================================\n");
        printf("   SEARCH & BENCHMARK SUMMARY\n");
        printf("  ==============================================================================\n");
        printf("   Status              : MATCH FOUND\n");
        printf("   Recovered Password  : \033[1;35m%s\033[0m (%s)\n",
               recovered_pwd.c_str(), (target_pwd == recovered_pwd) ? "Exact Match" : "Mismatch");
        printf("   Device              : %s (CC %d.%d, %d SMs)\n",
               telemetry.device_name.c_str(), telemetry.compute_major,
               telemetry.compute_minor, telemetry.sm_count);
        printf("   Candidates Checked  : %s / %s\n",
               format_commas(checked_combinations).c_str(), format_commas(total_combinations).c_str());
        printf("   Elapsed Time        : %.3f seconds\n", total_sec);
        printf("   Sustained Throughput: %s\n", format_rate(avg_rate).c_str());
        printf("   Peak Throughput     : %s\n", format_rate(peak_rate).c_str());
        printf("   Per-SM Scaling      : %.4f GH/s per SM\n", efficiency_per_sm);
        printf("   Benchmark Score     : %.2f pts (1 pt = 1.00 GH/s)\n", normalized_score);
        printf("  ==============================================================================\n\n");
    } else if (g_interrupted) {
        printf("\n  [ABORTED] Search interrupted after %s combinations (%.3f s).\n\n",
               format_commas(checked_combinations).c_str(), total_sec);
    } else {
        printf("\n  [EXHAUSTED] Keyspace searched without match in %.3f seconds.\n\n", total_sec);
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFreeHost(h_found_flag_pinned));
    CUDA_CHECK(cudaFree(d_found_flag));
    CUDA_CHECK(cudaFree(d_matched_lo));
    CUDA_CHECK(cudaFree(d_matched_hi));
    telemetry.shutdown();

    return EXIT_SUCCESS;
}
