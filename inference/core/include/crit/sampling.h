#pragma once
#include <cstdint>

// The draw of Core's sampling rules (core/src/sampling/README.md), header-only. Host and device annotation, so device kernels can reproduce draws bit for bit.
#ifndef CRIT_HOST_DEVICE
#if defined(__CUDACC__) || defined(__HIPCC__)
#define CRIT_HOST_DEVICE __host__ __device__
#else
#define CRIT_HOST_DEVICE
#endif
#endif

namespace crit::core {
// Every draw is a pure function of (seed, position, stream, purpose): rollback, stop/budget trimming,
// cancellation and speculative redo need no generator state. Position = committed outputs before the
// draw plus the verify column.
enum class DrawPurpose : std::uint32_t { sample = 0, draft = 1, accept = 2, residual = 3, block = 4, race = 5, user = 16 };
// The four 32-bit output words of one Philox4x32 block, in Random123 order (a plain array is device-safe).
struct PhiloxBlock { std::uint32_t word[4] = {}; };
// Philox4x32-10 with the Random123 constants. Key = {seed low, seed high};
// counter = {position low, position high, stream, purpose}.
CRIT_HOST_DEVICE constexpr PhiloxBlock philox4x32(std::uint64_t seed, std::uint64_t position, std::uint32_t stream,
                                                  std::uint32_t purpose) noexcept {
    std::uint32_t c0 = static_cast<std::uint32_t>(position), c1 = static_cast<std::uint32_t>(position >> 32);
    std::uint32_t c2 = stream, c3 = purpose;
    std::uint32_t k0 = static_cast<std::uint32_t>(seed), k1 = static_cast<std::uint32_t>(seed >> 32);
    for(int round = 0; round < 10; ++round) {
        if(round) { k0 += 0x9E3779B9u; k1 += 0xBB67AE85u; }
        const std::uint64_t p0 = std::uint64_t{0xD2511F53u} * c0, p1 = std::uint64_t{0xCD9E8D57u} * c2;
        const std::uint32_t hi0 = static_cast<std::uint32_t>(p0 >> 32), lo0 = static_cast<std::uint32_t>(p0);
        const std::uint32_t hi1 = static_cast<std::uint32_t>(p1 >> 32), lo1 = static_cast<std::uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0; c1 = lo1; c2 = hi0 ^ c3 ^ k1; c3 = lo0;
    }
    return {{c0, c1, c2, c3}};
}
// [0, 1) with 53 random bits: ((uint64(word[0]) << 32 | word[1]) >> 11) * 2^-53.
CRIT_HOST_DEVICE constexpr double uniform(std::uint64_t seed, std::uint64_t position, std::uint32_t stream = 0,
                                          DrawPurpose purpose = DrawPurpose::sample) noexcept {
    const PhiloxBlock block = philox4x32(seed, position, stream, static_cast<std::uint32_t>(purpose));
    const std::uint64_t bits = (std::uint64_t{block.word[0]} << 32 | block.word[1]) >> 11;
    return static_cast<double>(bits) * 0x1.0p-53;
}
// The exponential race's uniform of `token` at `position` (the race draw, core/src/sampling/README.md): Philox4x32-10
// with counter {position low, position high + token, stream, race}, 53 bits as uniform().
CRIT_HOST_DEVICE constexpr double race_uniform(std::uint64_t seed, std::uint64_t position, std::uint32_t stream,
                                               std::uint32_t token) noexcept {
    const std::uint64_t high = static_cast<std::uint32_t>((position >> 32) + token);
    return uniform(seed, (position & 0xffffffffull) | (high << 32), stream, DrawPurpose::race);
}
// DRY's penalty of a match `excess` tokens past the allowed length (core/src/sampling/README.md#dry): `multiplier`
// multiplied by `base` `excess` times, left to right in IEEE double, so the host and a device get the same bits.
// The product stays +inf once it overflows; base 1 leaves the multiplier.
CRIT_HOST_DEVICE constexpr double dry_penalty(double multiplier, double base, std::uint64_t excess) noexcept {
    double penalty = multiplier;
    if(base == 1.) return penalty;
    for(std::uint64_t i = 0; i < excess && penalty <= 1.7976931348623157e308; ++i) penalty *= base;
    return penalty;
}
// The shortest excess whose DRY penalty is +inf: a longer match changes nothing, so a matcher may stop there. Returns
// `limit` when none up to it is (base 1, a zero multiplier, or a product that stays finite).
CRIT_HOST_DEVICE constexpr std::uint64_t dry_saturation(double multiplier, double base, std::uint64_t limit) noexcept {
    double penalty = multiplier;
    if(base == 1. || !(penalty > 0.)) return limit;
    for(std::uint64_t i = 0; i < limit; ++i) {
        penalty *= base;
        if(!(penalty <= 1.7976931348623157e308)) return i + 1;
    }
    return limit;
}
}
