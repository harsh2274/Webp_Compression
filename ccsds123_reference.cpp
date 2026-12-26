// Reports the lossless size CCSDS 123.0-B-1 would produce, as a reference.
//
// Written from the standard's equations: full prediction mode, neighbour-
// oriented local sums, default weights, and the sample-adaptive entropy coder.
// It counts bits rather than writing a file, and omits the 19-byte header.
//
// Checked against Emporda (https://github.com/gici-uab/emporda), the CCSDS 123
// implementation from Universitat Autonoma de Barcelona: with equal settings,
// sizes agree exactly apart from that header on crops of six Landsat scenes,
// using 3 and 6 previous bands.
//
// Given a tile size, it codes every tile (with all its bands) as an image of its
// own, so that tiles are independent. All-zero bands of a tile are then free and
// none costs more than its raw size, but no index or padding is counted.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using std::int64_t;
constexpr int kDepth = 16;
constexpr int kMaxPrevious = 6;
constexpr int kMaxTaps = 3 + kMaxPrevious;
constexpr int kUnaryLimit = 18;

int64_t clamp(int64_t value, int64_t low, int64_t high) {
    return std::max(low, std::min(high, value));
}

// Encoder options that the standard leaves open. The defaults suit whole scenes.
struct Settings {
    int previous_bands = 6;
    int counter_start = 1;    // Initial count exponent.
    int counter_limit = 6;    // Rescaling count exponent.
    int accumulator = 7;      // Initial accumulator constant.
    int shift_min = -1;       // Weight update exponents: small learns faster.
    int shift_max = 3;
    int shift_interval = 6;   // log2 of the samples between exponent steps.
    int omega = 14;           // Weight resolution.
    int full = 1;             // Use the three directional differences.
    int column = 0;           // Column-oriented instead of neighbour-oriented sums.
    int trained = 0;          // Start every tile from the scene's average state.
};

// Starting point of each band, and what a pass over the tiles learned about it.
struct BandState {
    int64_t weights[kMaxTaps] = {};
    int accumulator = 0;
    double weight_sum[kMaxTaps] = {};
    double symbol_sum = 0;
    int64_t tiles = 0;
    int64_t symbols = 0;
};

std::vector<BandState> defaultStates(const Settings& s, int bands) {
    std::vector<BandState> states(bands);
    for (int band = 0; band < bands; ++band) {
        int64_t* weights = states[band].weights;
        for (int i = 0; i < std::min(band, s.previous_bands); ++i) {
            weights[3 + i] =
                i == 0 ? (int64_t{7} << s.omega) / 8 : weights[2 + i] / 8;
        }
        states[band].accumulator = s.accumulator;
    }
    return states;
}

// The standard allows custom initial weights and accumulator constants per band.
std::vector<BandState> trainedStates(const std::vector<BandState>& learned) {
    std::vector<BandState> states(learned.size());
    for (std::size_t band = 0; band < learned.size(); ++band) {
        const BandState& from = learned[band];
        states[band] = from;
        if (from.tiles > 0) {
            for (int i = 0; i < kMaxTaps; ++i) {
                states[band].weights[i] = std::llround(from.weight_sum[i] / from.tiles);
            }
            const double mean = from.symbol_sum / from.symbols;
            int k = 0;
            while (k < kDepth - 2 && 1.5 * (1 << k) * 1.414 < mean) {
                ++k;
            }
            states[band].accumulator = k;
        }
        std::fill(states[band].weight_sum, states[band].weight_sum + kMaxTaps, 0.0);
        states[band].symbol_sum = 0;
        states[band].tiles = states[band].symbols = 0;
    }
    return states;
}

int64_t encodedBits(const std::vector<std::uint16_t>& image, int width, int height,
                    int bands, const Settings& s, bool is_tile,
                    std::vector<BandState>& states, std::vector<int>& central) {
    const std::size_t plane = static_cast<std::size_t>(width) * height;
    const int first_tap = s.full ? 0 : 3;
    central.resize(image.size());
    int64_t total_bits = 0;
    for (int band = 0; band < bands; ++band) {
        const std::uint16_t* samples = image.data() + plane * band;
        const int previous = std::min(band, s.previous_bands);
        const int taps = 3 + previous;
        BandState& state = states[band];
        int64_t weights[kMaxTaps];
        std::copy(state.weights, state.weights + kMaxTaps, weights);
        int64_t counter = int64_t{1} << s.counter_start;
        int64_t accumulator =
            ((int64_t{3} << (state.accumulator + 6)) - 49) * counter / 128;
        int64_t bits = 0;
        int64_t symbol_sum = 0;
        for (int y = 0; y < height; ++y) {
            const std::uint16_t* row = samples + static_cast<std::size_t>(y) * width;
            const std::uint16_t* above = row - width;
            for (int x = 0; x < width; ++x) {
                const std::size_t t = static_cast<std::size_t>(y) * width + x;
                const int sample = row[x];
                int64_t sum = 0;
                if (y == 0) {
                    sum = x > 0 ? 4 * row[x - 1] : 0;
                } else if (s.column) {
                    sum = 4 * above[x];
                } else if (x == 0) {
                    sum = 2 * (above[0] + above[width > 1 ? 1 : 0]);
                } else if (x == width - 1) {
                    sum = row[x - 1] + above[x - 1] + 2 * above[x];
                } else {
                    sum = row[x - 1] + above[x - 1] + above[x] + above[x + 1];
                }
                int64_t inputs[kMaxTaps] = {};
                if (y > 0) {
                    inputs[0] = 4 * above[x] - sum;
                    inputs[1] = x > 0 ? 4 * row[x - 1] - sum : inputs[0];
                    inputs[2] = x > 0 ? 4 * above[x - 1] - sum : inputs[0];
                }
                for (int i = 0; i < previous; ++i) {
                    inputs[3 + i] = central[plane * (band - 1 - i) + t];
                }

                int64_t scaled = 65536;
                if (t == 0) {
                    if (band > 0) {
                        scaled = 2 * image[plane * (band - 1)];
                    }
                } else {
                    int64_t dot = 0;
                    for (int i = first_tap; i < taps; ++i) {
                        dot += weights[i] * inputs[i];
                    }
                    scaled = clamp(((dot + (sum - 4 * 32768) * (1 << s.omega)) >>
                                    (s.omega + 1)) + 65537, 0, 131071);
                }
                const int predicted = static_cast<int>(scaled >> 1);
                const int residual = sample - predicted;
                const int limit = std::min(predicted, 65535 - predicted);
                const int size = std::abs(residual);
                const int directed = (scaled & 1) ? -residual : residual;
                const int symbol = size > limit ? size + limit
                                   : directed >= 0 ? 2 * size : 2 * size - 1;

                if (t == 0) {
                    bits += kDepth;
                } else {
                    int k = 0;
                    while (k < kDepth - 2 && (counter << (k + 1)) <=
                                                 accumulator + 49 * counter / 128) {
                        ++k;
                    }
                    const int quotient = symbol >> k;
                    bits += quotient < kUnaryLimit ? quotient + 1 + k
                                                   : kUnaryLimit + kDepth;
                    symbol_sum += symbol;
                    if (counter < (1 << s.counter_limit) - 1) {
                        accumulator += symbol;
                        ++counter;
                    } else {
                        accumulator = (accumulator + symbol + 1) >> 1;
                        counter = (counter + 1) >> 1;
                    }
                    const int64_t steps =
                        (static_cast<int64_t>(t) - width) >> s.shift_interval;
                    const int shift =
                        static_cast<int>(clamp(s.shift_min + steps, s.shift_min,
                                               s.shift_max)) + kDepth - s.omega;
                    const bool negative = 2 * int64_t{sample} < scaled;
                    for (int i = first_tap; i < taps; ++i) {
                        const int64_t step = negative ? -inputs[i] : inputs[i];
                        const int64_t scaled_step =
                            shift >= 0 ? step >> shift : step * (int64_t{1} << -shift);
                        weights[i] = clamp(weights[i] + ((scaled_step + 1) >> 1),
                                           -(int64_t{1} << (s.omega + 2)),
                                           (int64_t{1} << (s.omega + 2)) - 1);
                    }
                }
                central[plane * band + t] =
                    t > 0 ? static_cast<int>(4 * sample - sum) : 0;
            }
        }
        if (is_tile && std::all_of(samples, samples + plane,
                                   [](std::uint16_t v) { return v == 0; })) {
            continue;
        }
        total_bits += is_tile ? std::min(bits, static_cast<int64_t>(plane) * kDepth)
                              : bits;
        for (int i = 0; i < kMaxTaps; ++i) {
            state.weight_sum[i] += static_cast<double>(weights[i]);
        }
        state.symbol_sum += static_cast<double>(symbol_sum);
        state.symbols += static_cast<int64_t>(plane);
        ++state.tiles;
    }
    return total_bits;
}

// Codes every sample_step-th tile; also returns the number of samples coded.
int64_t tiledBits(const std::vector<std::uint16_t>& image, int width, int height,
                  int bands, const Settings& s, int tile, int sample_step,
                  std::vector<BandState>& states, int64_t& samples) {
    const std::size_t plane = static_cast<std::size_t>(width) * height;
    std::vector<std::uint16_t> cube;
    std::vector<int> central;
    int64_t bits = 0;
    int index = 0;
    samples = 0;
    for (int top = 0; top < height; top += tile) {
        for (int left = 0; left < width; left += tile, ++index) {
            if (index % sample_step != 0) {
                continue;
            }
            const int w = std::min(tile, width - left);
            const int h = std::min(tile, height - top);
            cube.resize(static_cast<std::size_t>(w) * h * bands);
            std::uint16_t* out = cube.data();
            for (int band = 0; band < bands; ++band) {
                for (int y = 0; y < h; ++y, out += w) {
                    std::memcpy(out, image.data() + plane * band +
                                         static_cast<std::size_t>(top + y) * width + left,
                                static_cast<std::size_t>(w) * 2);
                }
            }
            bits += encodedBits(cube, w, h, bands, s, true, states, central);
            samples += static_cast<int64_t>(cube.size());
        }
    }
    return bits;
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc < 6) {
        std::fprintf(stderr,
            "Usage: ccsds123_reference <in.raw> <width> <height> <bands> "
            "<previous bands 0-6>\n"
            "       ccsds123_reference <in.raw> <width> <height> <bands> <previous> "
            "<tile> <sample step> [settings ...]\n"
            "Settings: counter_start,counter_limit,accumulator,shift_min,shift_max,"
            "shift_interval,omega,full,column,trained\n");
        return 1;
    }
    const int width = std::atoi(argv[2]);
    const int height = std::atoi(argv[3]);
    const int bands = std::atoi(argv[4]);
    Settings defaults;
    defaults.previous_bands = std::atoi(argv[5]);
    const int tile = argc > 6 ? std::atoi(argv[6]) : 0;
    const int sample_step = argc > 7 ? std::atoi(argv[7]) : 1;
    if (width < 1 || height < 1 || bands < 1 || defaults.previous_bands < 0 ||
        defaults.previous_bands > kMaxPrevious || tile < 0 || sample_step < 1) {
        std::fprintf(stderr, "Invalid arguments.\n");
        return 1;
    }
    std::vector<std::uint16_t> image(static_cast<std::size_t>(width) * height * bands);
    std::FILE* file = std::fopen(argv[1], "rb");
    if (file == nullptr ||
        std::fread(image.data(), 2, image.size(), file) != image.size()) {
        std::fprintf(stderr, "Could not read %s\n", argv[1]);
        return 1;
    }
    std::fclose(file);
    if (tile == 0) {
        std::vector<BandState> states = defaultStates(defaults, bands);
        std::vector<int> central;
        std::printf("%lld\n", static_cast<long long>(
            (encodedBits(image, width, height, bands, defaults, false, states,
                         central) + 7) / 8));
        return 0;
    }
    // Prints one line per setting: bits, samples.
    for (int i = 8; i < std::max(argc, 9); ++i) {
        Settings s = defaults;
        if (i < argc &&
            std::sscanf(argv[i], "%d,%d,%d,%d,%d,%d,%d,%d,%d,%d", &s.counter_start,
                        &s.counter_limit, &s.accumulator, &s.shift_min, &s.shift_max,
                        &s.shift_interval, &s.omega, &s.full, &s.column,
                        &s.trained) != 10) {
            std::fprintf(stderr, "Invalid settings: %s\n", argv[i]);
            return 1;
        }
        std::vector<BandState> states = defaultStates(s, bands);
        int64_t samples = 0;
        int64_t bits = 0;
        for (int pass = 0; pass <= s.trained; ++pass) {
            if (pass > 0) {
                states = trainedStates(states);
            }
            bits = tiledBits(image, width, height, bands, s, tile, sample_step,
                             states, samples);
        }
        std::printf("%lld,%lld\n", static_cast<long long>(bits),
                    static_cast<long long>(samples));
        std::fflush(stdout);
    }
    return 0;
}
