// GPU lossless encoder, with a CPU decoder for the receiver. Single Int16
// rasters use tile_codec.h; stacks of UInt16 bands use band_codec.h.
#include <cuda_runtime.h>

#include "band_codec_host.h"
#include "tile_codec_host.h"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <type_traits>

namespace {

using namespace tilecodec;
using Clock = std::chrono::steady_clock;

constexpr int kEncodeThreadsPerBlock = 32;
constexpr int kGatherThreadsPerBlock = 64;

double elapsedMs(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void checkCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(status));
    }
}

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) {
        checkCuda(cudaMalloc(reinterpret_cast<void**>(&data_), count * sizeof(T)),
                  "Allocating GPU buffer");
    }
    ~DeviceBuffer() { cudaFree(data_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    T* get() const { return data_; }

private:
    T* data_ = nullptr;
};

template <typename T>
class PinnedBuffer {
public:
    explicit PinnedBuffer(std::size_t count) {
        checkCuda(cudaMallocHost(reinterpret_cast<void**>(&data_),
                                 count * sizeof(T)),
                  "Allocating pinned host buffer");
    }
    ~PinnedBuffer() { cudaFreeHost(data_); }
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    T* get() const { return data_; }

private:
    T* data_ = nullptr;
};

// Least-squares sums for one band unit per block. Threads first compute the
// predictor inputs of one pixel each, then share out the products, so that
// every thread keeps only a few running sums in registers.
__global__ void bandSumsKernel(const std::uint16_t* pixels, BandSpec spec,
                               int tiles, std::int64_t* sums) {
    constexpr int kSumsPerThread =
        (kBandSums + kBandTile - 1) / kBandTile;
    __shared__ int inputs[kBandTaps + 1][kBandTile];
    const int unit = blockIdx.x;
    const int thread = threadIdx.x;
    const BandTile tile = bandTile(spec, pixels, unit % tiles, unit / tiles);
    const int taps = tapCount(tile.index);

    int rows[kSumsPerThread];
    int columns[kSumsPerThread];
    std::int64_t totals[kSumsPerThread];
    for (int i = 0; i < kSumsPerThread; ++i) {
        const int index = thread + i * kBandTile;
        int row = 0;
        while (sumIndex(row + 1, 0) <= index) {
            ++row;
        }
        rows[i] = row;
        columns[i] = index - sumIndex(row, 0);
        totals[i] = 0;
    }
    for (int y = 0; y < tile.height; y += kFitRowStep) {
        int tap[kBandTaps];
        const bool used = thread < tile.width && isFitted(y, thread);
        if (used) {
            tile.inputs(y, thread, tap);
        }
        for (int i = 0; i < kBandTaps; ++i) {
            inputs[i][thread] = used && i < taps ? tap[i] : 0;
        }
        inputs[kBandTaps][thread] =
            used ? tile.at(0, y, thread) - tile.base(0, y, thread) : 0;
        __syncthreads();
        for (int i = 0; i < kSumsPerThread; ++i) {
            if (thread + i * kBandTile < kBandSums) {
                const int* left = inputs[rows[i]];
                const int* right = inputs[columns[i]];
                std::int64_t total = totals[i];
                for (int x = 0; x < kBandTile; ++x) {
                    total += static_cast<std::int64_t>(left[x]) * right[x];
                }
                totals[i] = total;
            }
        }
        __syncthreads();
    }
    for (int i = 0; i < kSumsPerThread; ++i) {
        const int index = thread + i * kBandTile;
        if (index < kBandSums) {
            sums[static_cast<std::size_t>(unit) * kBandSums + index] = totals[i];
        }
    }
}

__global__ void encodeBandsKernel(const std::uint16_t* pixels, BandSpec spec,
                                  int tiles, int unit_count,
                                  const std::int64_t* sums,
                                  std::uint32_t slot_words,
                                  std::uint32_t* slots, TileEntry* entries) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index < unit_count) {
        entries[index] = encodeBandTile(
            bandTile(spec, pixels, index % tiles, index / tiles),
            sums + static_cast<std::size_t>(index) * kBandSums,
            slots + static_cast<std::size_t>(slot_words) * index);
    }
}

// One thread per unit: coding is sequential within a unit, parallel across.
__global__ void encodeUnitsKernel(const std::int16_t* pixels, RasterSpec spec,
                                  int unit_count, std::uint32_t slot_words,
                                  std::uint32_t* slots, TileEntry* entries) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index < unit_count) {
        entries[index] =
            encodeUnit(spec, pixels, index,
                       slots + static_cast<std::size_t>(slot_words) * index);
    }
}

// One block per unit: packs the variable-length units together.
__global__ void gatherUnitsKernel(const std::uint32_t* slots,
                                  std::uint32_t slot_words,
                                  const TileEntry* entries,
                                  const std::uint32_t* offsets,
                                  std::uint32_t* payload) {
    const int index = blockIdx.x;
    const std::uint32_t words = entries[index].info >> 2;
    const std::uint32_t* source =
        slots + static_cast<std::size_t>(slot_words) * index;
    for (std::uint32_t word = threadIdx.x; word < words; word += blockDim.x) {
        payload[offsets[index] + word] = source[word];
    }
}

struct Timing {
    double upload_ms;
    double encode_ms;
    double pack_ms;
    double download_ms;
    double total_ms;
};

template <typename Spec>
class GpuEncoder {
public:
    using Pixel = typename Spec::Pixel;

    explicit GpuEncoder(const Spec& spec)
        : spec_(spec),
          count_(spec.unitCount()),
          slot_words_(static_cast<std::uint32_t>(spec.slotWords())),
          input_(spec.pixelCount()),
          file_(payloadStart(spec) + spec.slotWords() * count_ * 4),
          offsets_(count_),
          device_pixels_(spec.pixelCount()),
          device_slots_(spec.slotWords() * count_),
          device_payload_(spec.slotWords() * count_),
          device_entries_(count_),
          device_offsets_(count_),
          device_sums_(kIsBands ? std::size_t{kBandSums} * count_ : 1) {}

    // Pinned buffer the raster must be written to before encode().
    Pixel* input() { return input_.get(); }

    // Encoded file in pinned memory, valid until the next encode().
    const std::uint8_t* file() const { return file_.get(); }
    std::size_t fileBytes() const { return file_bytes_; }

    Timing encode() {
        Timing timing{};
        const auto start = Clock::now();
        checkCuda(cudaMemcpy(device_pixels_.get(), input_.get(),
                             spec_.pixelCount() * sizeof(Pixel),
                             cudaMemcpyHostToDevice),
                  "Uploading raster");
        checkCuda(cudaDeviceSynchronize(), "Waiting for upload");
        timing.upload_ms = elapsedMs(start);

        auto stage = Clock::now();
        const int blocks =
            (count_ + kEncodeThreadsPerBlock - 1) / kEncodeThreadsPerBlock;
        if constexpr (kIsBands) {
            const int tiles = spec_.tileCount();
            bandSumsKernel<<<count_, kBandTile>>>(device_pixels_.get(), spec_,
                                                  tiles, device_sums_.get());
            checkCuda(cudaGetLastError(), "Launching weight-fitting kernel");
            encodeBandsKernel<<<blocks, kEncodeThreadsPerBlock>>>(
                device_pixels_.get(), spec_, tiles, count_, device_sums_.get(),
                slot_words_, device_slots_.get(), device_entries_.get());
        } else {
            encodeUnitsKernel<<<blocks, kEncodeThreadsPerBlock>>>(
                device_pixels_.get(), spec_, count_, slot_words_,
                device_slots_.get(), device_entries_.get());
        }
        checkCuda(cudaGetLastError(), "Launching encode kernel");
        checkCuda(cudaDeviceSynchronize(), "Running encode kernel");
        timing.encode_ms = elapsedMs(stage);

        stage = Clock::now();
        TileEntry* entries =
            reinterpret_cast<TileEntry*>(
            file_.get() + sizeof(typename Spec::Header));
        checkCuda(cudaMemcpy(entries, device_entries_.get(),
                             count_ * sizeof(TileEntry), cudaMemcpyDeviceToHost),
                  "Downloading tile index");
        const std::uint32_t words =
            payloadOffsets(entries, count_, offsets_.get());
        checkCuda(cudaMemcpy(device_offsets_.get(), offsets_.get(),
                             count_ * sizeof(std::uint32_t),
                             cudaMemcpyHostToDevice),
                  "Uploading payload offsets");
        gatherUnitsKernel<<<count_, kGatherThreadsPerBlock>>>(
            device_slots_.get(), slot_words_, device_entries_.get(),
            device_offsets_.get(), device_payload_.get());
        checkCuda(cudaGetLastError(), "Launching gather kernel");
        checkCuda(cudaDeviceSynchronize(), "Running gather kernel");
        timing.pack_ms = elapsedMs(stage);

        stage = Clock::now();
        const std::size_t payload_start = payloadStart(spec_);
        if (words != 0) {
            checkCuda(cudaMemcpy(file_.get() + payload_start,
                                 device_payload_.get(), std::size_t{words} * 4,
                                 cudaMemcpyDeviceToHost),
                      "Downloading payload");
        }
        writeHeader(spec_, words, file_.get());
        file_bytes_ = payload_start + std::size_t{words} * 4;
        timing.download_ms = elapsedMs(stage);
        timing.total_ms = elapsedMs(start);
        return timing;
    }

private:
    static constexpr bool kIsBands = std::is_same<Spec, BandSpec>::value;

    Spec spec_;
    int count_;
    std::uint32_t slot_words_;
    PinnedBuffer<Pixel> input_;
    PinnedBuffer<std::uint8_t> file_;
    PinnedBuffer<std::uint32_t> offsets_;
    DeviceBuffer<Pixel> device_pixels_;
    DeviceBuffer<std::uint32_t> device_slots_;
    DeviceBuffer<std::uint32_t> device_payload_;
    DeviceBuffer<TileEntry> device_entries_;
    DeviceBuffer<std::uint32_t> device_offsets_;
    DeviceBuffer<std::int64_t> device_sums_;
    std::size_t file_bytes_ = 0;
};

void readBytes(const std::string& path, void* destination, std::size_t bytes) {
    std::ifstream input(path, std::ios::binary);
    if (!input || std::filesystem::file_size(path) != bytes ||
        (bytes != 0 && !input.read(static_cast<char*>(destination),
                                   static_cast<std::streamsize>(bytes)))) {
        throw std::runtime_error("Could not read the expected " +
                                 std::to_string(bytes) + " bytes from " + path);
    }
}

void writeBytes(const std::string& path, const void* data, std::size_t bytes) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    output.write(static_cast<const char*>(data),
                 static_cast<std::streamsize>(bytes));
    output.close();
    if (!output) {
        throw std::runtime_error("Could not write " + path);
    }
}

int hostThreads() {
    return std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
}

// runs is 0 to only encode; otherwise the CPU encoder is timed and compared too.
template <typename Spec>
int runEncode(const Spec& spec, const std::string& input_path,
              const std::string& output_path, int runs) {
    validateSpec(spec);
    if (runs < 0 || runs > 1000) {
        throw std::runtime_error("Runs must be between 1 and 1000.");
    }

    GpuEncoder<Spec> encoder(spec);
    const std::size_t raw_bytes =
        spec.pixelCount() * sizeof(typename Spec::Pixel);
    readBytes(input_path, encoder.input(), raw_bytes);
    encoder.encode();  // Warm-up, so that reported timings are repeatable.
    const auto report = [&]() {
        const Timing t = encoder.encode();
        std::printf("gpu,%.4f,%.4f,%.4f,%.4f,%.4f\n", t.upload_ms, t.encode_ms,
                    t.pack_ms, t.download_ms, t.total_ms);
    };
    if (runs == 0) {
        report();
        writeBytes(output_path, encoder.file(), encoder.fileBytes());
        std::printf("Encoded %zu bytes to %zu\n", raw_bytes,
                    encoder.fileBytes());
        return 0;
    }

    cudaDeviceProp properties{};
    int device = 0;
    checkCuda(cudaGetDevice(&device), "Querying CUDA device");
    checkCuda(cudaGetDeviceProperties(&properties, device),
              "Reading CUDA device properties");
    std::printf("device,%s\n", properties.name);
    std::printf("cpu_threads,%d\n", hostThreads());
    for (int run = 0; run < runs; ++run) {
        report();
    }

    // The CPU encoder is both a baseline and an independent check of the GPU.
    std::vector<std::uint32_t> scratch;
    std::vector<std::uint8_t> cpu_file;
    encodeCpu(encoder.input(), spec, hostThreads(), scratch);
    for (int run = 0; run < runs; ++run) {
        const auto start = Clock::now();
        cpu_file = encodeCpu(encoder.input(), spec, hostThreads(), scratch);
        std::printf("cpu,%d,%.4f\n", hostThreads(), elapsedMs(start));
    }
    if (cpu_file.size() != encoder.fileBytes() ||
        std::memcmp(cpu_file.data(), encoder.file(), cpu_file.size()) != 0) {
        throw std::runtime_error("GPU and CPU encoders produced different files.");
    }
    writeBytes(output_path, encoder.file(), encoder.fileBytes());
    std::printf("bytes,%zu\n", encoder.fileBytes());
    return 0;
}

// Encodes the same bands repeatedly so that power draw can be measured.
int runSustained(const BandSpec& spec, const std::string& input_path,
                 bool use_gpu, double seconds) {
    validateSpec(spec);
    if (!(seconds > 0.0 && seconds <= 3600.0)) {
        throw std::runtime_error("Seconds must be between 0 and 3600.");
    }
    std::vector<std::uint16_t> pixels(spec.pixelCount());
    readBytes(input_path, pixels.data(), pixels.size() * sizeof(pixels[0]));
    const auto loop = [&](const auto& encode) {
        encode();  // Warm-up.
        std::printf("start\n");
        std::fflush(stdout);
        int count = 0;
        const auto start = Clock::now();
        do {
            encode();
            ++count;
        } while (elapsedMs(start) < seconds * 1000.0);
        const double total_ms = elapsedMs(start);
        std::printf("sustained,%s,%d,%.4f\n", use_gpu ? "gpu" : "cpu", count,
                    total_ms / count);
        std::fflush(stdout);
    };
    if (use_gpu) {
        GpuEncoder<BandSpec> encoder(spec);
        std::copy(pixels.begin(), pixels.end(), encoder.input());
        loop([&]() { encoder.encode(); });
    } else {
        std::vector<std::uint32_t> scratch;
        loop([&]() { encodeCpu(pixels.data(), spec, hostThreads(), scratch); });
    }
    return 0;
}

int runDecode(const std::string& input_path, const std::string& output_path) {
    std::vector<std::uint8_t> file(std::filesystem::file_size(input_path));
    readBytes(input_path, file.data(), file.size());
    std::uint32_t magic = 0;
    if (file.size() >= sizeof(magic)) {
        std::memcpy(&magic, file.data(), sizeof(magic));
    }
    const auto finish = [&](const auto& result, int damaged,
                            Clock::time_point start) {
        const double decode_ms = elapsedMs(start);
        writeBytes(output_path, result.pixels.data(),
                   result.pixels.size() * sizeof(result.pixels[0]));
        std::printf("decode,%d,%d,%d,%.4f\n", result.spec.width,
                    result.spec.height, damaged, decode_ms);
        if (damaged != 0) {
            std::fprintf(stderr, "Warning: %d damaged tiles were filled.\n",
                         damaged);
            return 3;
        }
        return 0;
    };
    const auto start = Clock::now();
    if (magic == kBandMagic) {
        const BandDecodeResult result = decodeBandsCpu(file, hostThreads());
        return finish(result, result.damaged_units, start);
    }
    const DecodeResult result = decodeCpu(file, hostThreads());
    return finish(result, result.damaged_tiles, start);
}

RasterSpec parseRasterSpec(int argc, char* argv[]) {
    RasterSpec spec{};
    spec.width = std::stoi(argv[4]);
    spec.height = std::stoi(argv[5]);
    spec.has_nodata = std::string(argv[6]) != "none";
    spec.nodata = spec.has_nodata ? std::stoi(argv[6]) : 0;
    spec.tile_size = argc > 7 ? std::stoi(argv[7]) : 64;
    return spec;
}

BandSpec parseBandSpec(char* argv[]) {
    return BandSpec{std::stoi(argv[4]), std::stoi(argv[5]), std::stoi(argv[6])};
}

}  // namespace

int main(int argc, char* argv[]) {
    const std::string command = argc > 1 ? argv[1] : "";
    try {
        if (command == "encode" && (argc == 7 || argc == 8)) {
            return runEncode(parseRasterSpec(argc, argv), argv[2], argv[3], 0);
        }
        if (command == "bench" && argc >= 7 && argc <= 9) {
            return runEncode(parseRasterSpec(argc, argv), argv[2], argv[3],
                             argc > 8 ? std::stoi(argv[8]) : 1);
        }
        if (command == "encode-bands" && argc == 7) {
            return runEncode(parseBandSpec(argv), argv[2], argv[3], 0);
        }
        if (command == "bench-bands" && (argc == 7 || argc == 8)) {
            return runEncode(parseBandSpec(argv), argv[2], argv[3],
                             argc > 7 ? std::stoi(argv[7]) : 1);
        }
        if (command == "sustain-bands" && argc == 8) {
            const std::string device = argv[2];
            if (device == "gpu" || device == "cpu") {
                const BandSpec spec{std::stoi(argv[4]), std::stoi(argv[5]),
                                    std::stoi(argv[6])};
                return runSustained(spec, argv[3], device == "gpu",
                                    std::stod(argv[7]));
            }
        }
        if (command == "decode" && argc == 4) {
            return runDecode(argv[2], argv[3]);
        }
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
    std::cerr
        << "Usage:\n"
           "  gpu_lossless_encode encode <in.raw> <out.tsc> <width> <height> "
           "<nodata|none> [tile]\n"
           "  gpu_lossless_encode bench  <in.raw> <out.tsc> <width> <height> "
           "<nodata|none> [tile] [runs]\n"
           "  gpu_lossless_encode encode-bands <in.raw> <out.tbc> <width> "
           "<height> <bands>\n"
           "  gpu_lossless_encode bench-bands  <in.raw> <out.tbc> <width> "
           "<height> <bands> [runs]\n"
           "  gpu_lossless_encode sustain-bands <gpu|cpu> <in.raw> <width> "
           "<height> <bands> <seconds>\n"
           "  gpu_lossless_encode decode <in.tsc|in.tbc> <out.raw>\n"
           "Single rasters are little-endian Int16; bands are band-sequential "
           "UInt16.\n"
           " Decode exits 3 if tiles were damaged.\n";
    return 1;
}
