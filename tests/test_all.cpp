#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <unistd.h>

#include <gcrypt.h>

#include "../fast_25519.hpp"
#include "../gpg_helper.hpp"
#include "../pattern_compiler.hpp"
#include "../sha1_precomp.hpp"

namespace {

int g_pass = 0;

void check(bool cond, const std::string &msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        std::exit(1);
    }
    g_pass++;
}

std::vector<uint8_t> from_hex(const std::string &hex) {
    std::vector<uint8_t> out;
    out.reserve(hex.size() / 2);
    auto hv = [](char c) -> uint8_t {
        if (c >= '0' && c <= '9') return static_cast<uint8_t>(c - '0');
        if (c >= 'a' && c <= 'f') return static_cast<uint8_t>(c - 'a' + 10);
        if (c >= 'A' && c <= 'F') return static_cast<uint8_t>(c - 'A' + 10);
        std::exit(2);
    };
    for (size_t i = 0; i < hex.size(); i += 2)
        out.push_back(static_cast<uint8_t>((hv(hex[i]) << 4) | hv(hex[i + 1])));
    return out;
}

std::string to_hex(const uint8_t *p, size_t n) {
    static constexpr char H[] = "0123456789abcdef";
    std::string s;
    s.reserve(n * 2);
    for (size_t i = 0; i < n; i++) {
        s.push_back(H[p[i] >> 4]);
        s.push_back(H[p[i] & 0xF]);
    }
    return s;
}

std::array<uint32_t, 5> ref_sha1_words(const std::vector<uint8_t> &pkt, uint32_t ts) {
    std::vector<uint8_t> buf = pkt;
    buf[4] = static_cast<uint8_t>((ts >> 24) & 0xFF);
    buf[5] = static_cast<uint8_t>((ts >> 16) & 0xFF);
    buf[6] = static_cast<uint8_t>((ts >> 8) & 0xFF);
    buf[7] = static_cast<uint8_t>(ts & 0xFF);
    uint8_t d[20];
    gcry_md_hash_buffer(GCRY_MD_SHA1, d, buf.data(), buf.size());
    std::array<uint32_t, 5> h{};
    for (int i = 0; i < 5; i++) {
        h[i] = (static_cast<uint32_t>(d[i * 4 + 0]) << 24) |
               (static_cast<uint32_t>(d[i * 4 + 1]) << 16) |
               (static_cast<uint32_t>(d[i * 4 + 2]) << 8) |
               (static_cast<uint32_t>(d[i * 4 + 3]));
    }
    return h;
}

// 1. Official RFC 8032 §7.1 (Ed25519) & RFC 7748 §6.1 (X25519) test vectors
void test_rfc_25519_vectors() {
    std::cout << "[1/6] Testing RFC 8032 (Ed25519) & RFC 7748 (X25519) vectors...\n";

    // RFC 8032 §7.1 TEST 1
    {
        auto seed = from_hex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60");
        uint8_t pub[32];
        fast25519::ed25519_pubkey_from_seed(seed.data(), pub);
        check(to_hex(pub, 32) == "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
              "RFC 8032 TEST 1 pubkey");
    }
    // RFC 8032 §7.1 TEST 2
    {
        auto seed = from_hex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb");
        uint8_t pub[32];
        fast25519::ed25519_pubkey_from_seed(seed.data(), pub);
        check(to_hex(pub, 32) == "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
              "RFC 8032 TEST 2 pubkey");
    }
    // RFC 8032 §7.1 TEST 3
    {
        auto seed = from_hex("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7");
        uint8_t pub[32];
        fast25519::ed25519_pubkey_from_seed(seed.data(), pub);
        check(to_hex(pub, 32) == "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025",
              "RFC 8032 TEST 3 pubkey");
    }
    // RFC 7748 §6.1 Alice's private -> Alice's public
    {
        auto scalar = from_hex("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a");
        uint8_t pub[32];
        fast25519::x25519_pubkey_from_scalar_le(scalar.data(), pub);
        check(to_hex(pub, 32) == "8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a",
              "RFC 7748 §6.1 Alice pubkey");
    }
    // RFC 7748 §6.1 Bob's private -> Bob's public
    {
        auto scalar = from_hex("5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb");
        uint8_t pub[32];
        fast25519::x25519_pubkey_from_scalar_le(scalar.data(), pub);
        check(to_hex(pub, 32) == "de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc7e146f882b4f",
              "RFC 7748 §6.1 Bob pubkey");
    }

    // Verify Ed25519 leading-zero rejection & Cv25519 big-endian clamping across 2,000 generated keys
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 2000; i++) {
        uint8_t seed[32], pub[32];
        fast25519::generate_ed25519_keypair(seed, pub);
        check(seed[0] != 0, "ed25519 seed[0] must be non-zero");

        uint8_t d_be[32], cv_pub[32];
        fast25519::generate_cv25519_keypair(d_be, cv_pub);
        check((d_be[0] & 0xC0u) == 0x40u, "cv25519 d_be bit 255=0 and bit 254=1");
        check((d_be[31] & 0x07u) == 0x00u, "cv25519 d_be low 3 bits cleared");
    }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "      fast25519 1-thread throughput: ~" << static_cast<int>(4000.0 / dt)
              << " keys/sec (ed25519+cv25519)\n";
}

// 2. OpenPGP packet structure & Ed25519/Cv25519/NIST/Brainpool/ECDH GPGKey checks
void test_gpg_packets() {
    std::cout << "[2/6] Testing GPGKey packet serialization & lengths (all algorithms)...\n";
    // Verify case/separator-insensitive normalization & aliases
    check(GPGKey::normalize_algorithm("X25519") == "cv25519", "X25519 alias normalizes to cv25519");
    check(GPGKey::normalize_algorithm("Brainpool-P512") == "brainpoolp512r1", "Brainpool-P512 normalizes");
    check(GPGKey::normalize_algorithm("p512") == "brainpoolp512r1", "p512 alias normalizes");
    check(GPGKey::normalize_algorithm("p512-ecdh") == "brainpoolp512r1ecdh", "p512-ecdh alias normalizes");
    check(GPGKey::normalize_algorithm("NIST_P384_ECDH") == "nistp384ecdh", "NIST_P384_ECDH normalizes");
    check(!GPGKey::is_supported_algorithm("nonexistent_curve"), "invalid algo rejected");

    for (const char *algo_c : {
             "ed25519", "cv25519", "x25519",
             "nistp256", "nistp384", "nistp521",
             "nistp256ecdh", "nistp384ecdh", "nistp521ecdh",
             "brainpool256", "brainpool384", "brainpool512", "p512",
             "brainpool256ecdh", "brainpool384ecdh", "brainpool512ecdh", "p512ecdh",
             "SECP-256K1",
             "rsa2048"}) {
        std::string algo(algo_c);
        GPGKey k(algo);
        k.set_creation_time(1700000000u);
        auto fpr_pkt = k.load_fpr_hash_packet();
        auto sec_pkt = k.load_seckey_packet();
        check(fpr_pkt[0] == 0x99, algo + " fpr header 0x99");
        check(fpr_pkt[3] == 0x04, algo + " version 4");
        check(k.fingerprint_hex().size() == 40, algo + " 40-char fingerprint");
        check(sha1_padded_chunk_count(fpr_pkt.size()) == GPGKey::expected_sha1_chunks(algo),
              algo + " expected_sha1_chunks matches actual padded chunk count");
        if (algo == "ed25519") {
            check(fpr_pkt.size() == 54, "ed25519 fpr packet is 54 bytes (1 chunk)");
            check(sec_pkt.size() == 90, "ed25519 sec packet is 90 bytes (no stripped leading zero)");
        }
        if (algo == "cv25519" || algo == "x25519") {
            check(fpr_pkt.size() == 59, "cv25519 fpr packet is 59 bytes (2 chunks)");
            check(sec_pkt.size() == 95, "cv25519 sec packet is 95 bytes");
        }
        if (algo == "brainpool384ecdh") {
            // 122 bytes crosses the 120-byte SHA-1 padding boundary into 3 chunks!
            check(fpr_pkt.size() == 122, "brainpool384ecdh fpr packet is 122 bytes");
            check(sha1_padded_chunk_count(fpr_pkt.size()) == 3, "brainpool384ecdh chunk count == 3");
        }
        if (algo == "SECP-256K1") {
            check(fpr_pkt.size() == 82, algo + " 82-byte v4 fingerprint input");
            check(fpr_pkt[8] == 19, algo + " ECDSA packet algorithm");
            const auto oid = from_hex("052B8104000A");
            check(std::equal(oid.begin(), oid.end(), fpr_pkt.begin() + 9), algo + " curve OID");
        }
    }
}

// 3. SHA-1 padding boundary + GF(2) precomputation exactness across ALL chunk counts
void test_sha1_precomp_equivalence() {
    std::cout << "[3/6] Testing SHA-1 padding boundaries & GF(2) precomputation...\n";
    const std::vector<size_t> test_lens = {54, 55, 56, 57, 59, 63, 64, 65, 85, 114, 150, 272, 400, 528};
    uint32_t rng = 0x12345678u;
    auto next_u32 = [&]() {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        return rng;
    };

    for (size_t len : test_lens) {
        std::vector<uint8_t> pkt(len);
        for (size_t i = 0; i < len; i++) pkt[i] = static_cast<uint8_t>(next_u32() & 0xFFu);
        pkt[0] = 0x99;

        Sha1KeyPrecomp pre = build_sha1_precomp(pkt);
        check(pre.n_chunk == sha1_padded_chunk_count(len), "chunk count matches");

        for (int t_idx = 0; t_idx < 200; t_idx++) {
            uint32_t ts = (t_idx == 0) ? 0u : (t_idx == 1 ? 0xFFFFFFFFu : next_u32());
            auto got = sha1_eval_precomp_cpu(pre, ts);
            auto exp = ref_sha1_words(pkt, ts);
            check(got == exp, "SHA-1 precomp mismatch at len=" + std::to_string(len));
        }
    }
}

// 4. Pattern DSL parser, error handling, and reference matching
void test_pattern_dsl_and_errors() {
    std::cout << "[4/6] Testing Pattern DSL parsing, error checks, and probability estimation...\n";

    // Invalid patterns must throw cleanly (no UB, no empty NVRTC source)
    const std::vector<std::string> bad_patterns = {
        "", "|dead", "dead|", "{4}", "()", "((ab)", "ab)", "x{0}", "x{41}",
        "x{99999999999999999999999}", "[]", "[^0-9a-f]", "[z]", "[9-0]",
        "@asc(1)", "@asc(17)", "@asc(99999999999999999999999)", "@pal(1)",
        "@unknown(4)", "^dead$", "*", "**", "^*dead", "dead*$", "^*dead*$", "a*b*c", "dead!beef"
    };
    for (const auto &bp : bad_patterns) {
        bool threw = false;
        try {
            (void)compile_pattern_spec(bp);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        check(threw, "invalid pattern should throw: '" + bp + "'");
    }

    // Valid patterns & early-exit flag checks
    auto p_suffix = compile_pattern_spec("deadbeef");
    check(p_suffix.can_early_exit_r75, "suffix enables Round-75 early-exit");
    check(p_suffix.matches_cpu({0, 0, 0, 0, 0xDEADBEEFu}), "deadbeef matches");
    check(!p_suffix.matches_cpu({0, 0, 0, 0, 0xDEADBEEEu}), "deadbeef rejects");

    auto p_prefix = compile_pattern_spec("^deadbeef");
    check(!p_prefix.can_early_exit_r75, "prefix-only disables Round-75 early-exit");
    check(p_prefix.matches_cpu({0xDEADBEEFu, 0, 0, 0, 0}), "^deadbeef matches");
    check(!p_prefix.matches_cpu({0, 0, 0, 0, 0xDEADBEEFu}), "^deadbeef rejects suffix");

    auto p_both = compile_pattern_spec("^dead*beef$");
    check(p_both.can_early_exit_r75, "^dead*beef$ enables Round-75 early-exit");
    check(p_both.matches_cpu({0xDEAD0000u, 0, 0, 0, 0x0000BEEFu}), "^dead*beef$ matches");
    check(!p_both.matches_cpu({0xDEAD0000u, 0, 0, 0, 0x0000BEEEu}), "^dead*beef$ rejects");

    auto p_sub = compile_pattern_spec("*cafebabe*");
    check(!p_sub.can_early_exit_r75, "*cafebabe* disables Round-75 early-exit");
    check(p_sub.matches_cpu({0, 0x00CAFEBAu, 0xBE000000u, 0, 0}), "*cafebabe* matches across word boundary");

    auto p_distinct = compile_pattern_spec("xxxxyyyy", {true});
    check(p_distinct.matches_cpu({0, 0, 0, 0, 0x11112222u}), "--distinct-vars accepts 11112222");
    check(!p_distinct.matches_cpu({0, 0, 0, 0, 0xAAAAAAAAu}), "--distinct-vars rejects AAAAAAAA");

    auto p_asc = compile_pattern_spec("@asc(4)");
    check(p_asc.matches_cpu({0, 0, 0, 0, 0x00003456u}), "@asc(4) matches 3456");
    check(!p_asc.matches_cpu({0, 0, 0, 0, 0x00000DF0u}), "@asc(4) rejects carry-aliasing 0DF0");
    check(!p_asc.matches_cpu({0, 0, 0, 0, 0x0000EF01u}), "@asc(4) rejects wraparound EF01");

    auto p_desc = compile_pattern_spec("@desc(4)");
    check(p_desc.matches_cpu({0, 0, 0, 0, 0x0000FEDCu}), "@desc(4) matches FEDC");
    check(!p_desc.matches_cpu({0, 0, 0, 0, 0x0000210Fu}), "@desc(4) rejects wraparound 210F");

    auto p_pal = compile_pattern_spec("@pal(8)");
    check(p_pal.matches_cpu({0, 0, 0, 0, 0x12344321u}), "@pal(8) matches 12344321");
    check(!p_pal.matches_cpu({0, 0, 0, 0, 0x12344320u}), "@pal(8) rejects 12344320");

    auto p_cls = compile_pattern_spec("[0-9]{4}[a-f]{4}");
    check(p_cls.matches_cpu({0, 0, 0, 0, 0x0189ABEFu}), "[0-9]{4}[a-f]{4} matches");
    check(!p_cls.matches_cpu({0, 0, 0, 0, 0x018AABEFu}), "[0-9]{4}[a-f]{4} rejects A in digits");
    check(!p_cls.matches_cpu({0, 0, 0, 0, 0x01899BEFu}), "[0-9]{4}[a-f]{4} rejects 9 in letters");

    auto p_nested = compile_pattern_spec("((ab){2}c){2}");
    check(p_nested.matches_cpu({0, 0, 0, 0x000000ABu, 0xABCABABCu}), "nested ((ab){2}c){2} matches");

    // Verify exact batch_generate_keys.sh 12-pattern union compiles cleanly with Round-75 early-exit ON
    auto p_batch = compile_pattern_spec(
        "x{12}|xxxxxxxxy{8}|yyyyxxxxxxxxy{4}|yyyyyyyyxxxxy{4}|yyyyxxxxy{8}|wwwwxxxxy{8}|"
        "xxxxxxxxxxxxy{4}|xxxxyyyyxxxxyyyy|wwwwxxxxyyyyzzzz|(wxyz){4}|1145141919810|23{11}");
    check(p_batch.can_early_exit_r75, "batch 12-pattern union enables Round-75 early-exit");
    check(p_batch.estimated_difficulty_bits > 30.0 && p_batch.estimated_difficulty_bits < 55.0,
          "batch 12-pattern difficulty estimate reasonable");

    // Verify >= 53-bit patterns do NOT suffer IEEE-754 cancellation to 0.0 / 160.0 bits!
    auto p_64bit = compile_pattern_spec("0123456789abcdef");
    check(p_64bit.estimated_hit_probability > 0.0, "64-bit pattern prob > 0 (no underflow)");
    check(p_64bit.estimated_difficulty_bits > 63.9 && p_64bit.estimated_difficulty_bits < 64.1,
          "64-bit pattern difficulty == 64.0 bits");
    auto p_128bit = compile_pattern_spec("0123456789abcdef0123456789abcdef");
    check(p_128bit.estimated_difficulty_bits > 127.9 && p_128bit.estimated_difficulty_bits < 128.1,
          "128-bit pattern difficulty == 128.0 bits");
}

// 5. Compile & execute the EXACT generated CUDA fused kernel (with CPU shims) and verify
//    bit-for-bit equality against libgcrypt SHA-1 + reference CPU pattern matcher!
void test_generated_cuda_kernel_on_cpu() {
    std::cout << "[5/6] Compiling & executing exact generated fused CUDA kernels on CPU...\n";

    struct Case {
        std::string name;
        std::string algo;
        std::string pattern;
        bool distinct;
        uint32_t n_offsets;
    };
    const std::vector<Case> cases = {
        // Easy patterns (~1/16 to 1/256 hit rate) so 4,000 timestamps produce dozens of verified matches!
        {"ed25519_r75_swar", "ed25519", "x{3}|(xy){2}|[0-9]{3}|@asc(3)|@desc(3)|@pal(4)|a.b", false, 4099},
        {"ed25519_distinct", "ed25519", "xxyy|@pal(4)", true, 4097},
        {"ed25519_prefix",   "ed25519", "^[a-f]{3}|^00", false, 4095},
        {"cv25519_2chunk",   "cv25519", "x{3}|ab.|[a-f]{3}|@asc(3)", false, 4099},
        {"p512_3chunk",      "p512",    "x{3}|(xy){2}|[0-9]{3}", false, 4099},
        {"p512ecdh_3chunk",  "p512ecdh","x{3}|ab.|@pal(4)", false, 4099},
        {"bp384ecdh_3chunk", "brainpool-p384-ecdh", "x{3}|@asc(3)", false, 4099},
        {"rsa2048_5chunk",   "rsa2048", "x{3}|(xy){2}|^00*f$", false, 2051},
        {"substr_no_r75",    "ed25519", "*bee*", false, 4096},
    };

    for (size_t ci = 0; ci < cases.size(); ci++) {
        const auto &tc = cases[ci];
        GPGKey key(tc.algo);
        auto fpr_pkt = key.load_fpr_hash_packet();
        Sha1KeyPrecomp pre = build_sha1_precomp(fpr_pkt);
        CompiledPattern pat = compile_pattern_spec(tc.pattern, {tc.distinct});
        std::string ksrc = generate_fused_cuda_kernel(pre.n_chunk, pat);

        // Compute ground truth matches using libgcrypt SHA-1 + CompiledPattern::matches_cpu
        const uint32_t base_time = 1700000000u;
        std::vector<uint32_t> expected_offsets;
        for (uint32_t off = 0; off < tc.n_offsets; off++) {
            auto h = ref_sha1_words(fpr_pkt, base_time - off);
            if (pat.matches_cpu(h))
                expected_offsets.push_back(off);
        }
        check(!expected_offsets.empty(), tc.name + " should have >= 1 expected hit in test window");

        // Emit CPU harness wrapping the EXACT generated CUDA kernel source (PID-scoped paths)
        std::string tag = std::to_string(getpid()) + "_" + std::to_string(ci);
        std::string cpp_path = "/tmp/test_cuda_kernel_" + tag + ".cpp";
        std::string bin_path = "/tmp/test_cuda_kernel_" + tag + ".bin";
        std::string job_path = "/tmp/test_cuda_job_" + tag + ".bin";
        {
            std::ofstream fout(cpp_path);
            fout << R"CPP(
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#define CPU_SHIM_MODE
#define __device__
#define __global__
#define __forceinline__ inline

struct Dim3 { unsigned int x; };
static thread_local Dim3 blockIdx{0}, blockDim{1}, threadIdx{0}, gridDim{1};

inline unsigned int rotl32(unsigned int x, unsigned int n) { return (x << n) | (x >> (32u - n)); }
inline unsigned int lop3_ch(unsigned int b, unsigned int c, unsigned int d) { return d ^ (b & (c ^ d)); }
inline unsigned int lop3_xor3(unsigned int a, unsigned int b, unsigned int c) { return a ^ b ^ c; }
inline unsigned int lop3_maj(unsigned int b, unsigned int c, unsigned int d) { return (b & c) | (b & d) | (c & d); }
inline int __all_sync(unsigned int, int pred) { return pred != 0; }
inline unsigned int atomicAdd(unsigned int *p, unsigned int v) { unsigned int old = *p; *p += v; return old; }

)CPP";
            fout << ksrc << "\n";
            fout << R"CPP(
int main() {
    KernelJobArgs job{};
    std::FILE *fp = std::fopen(")CPP" << job_path << R"CPP(", "rb");
    if (!fp || std::fread(&job, sizeof(job), 1, fp) != 1) return 2;
    std::fclose(fp);

    MatchBuffer out{};
    // Simulate grid=4, block=32 (128 threads doing 2-way ILP grid-stride loop!)
    gridDim.x = 4;
    blockDim.x = 32;
    for (unsigned int bx = 0; bx < gridDim.x; bx++) {
        blockIdx.x = bx;
        for (unsigned int tx = 0; tx < blockDim.x; tx++) {
            threadIdx.x = tx;
            sha1_vanity_fused(job, )CPP" << base_time << "u, " << tc.n_offsets << R"CPP(u, &out);
        }
    }

    unsigned int n = out.count < MAX_MATCHES ? out.count : MAX_MATCHES;
    std::printf("%u", out.count);
    for (unsigned int i = 0; i < n; i++) std::printf(" %u", out.offsets[i]);
    std::printf("\n");
    return 0;
}
)CPP";
        }

        // Write precomp binary payload (&pre.c0, size = sizeof(c0) + (n_chunk-1)*sizeof(extra[0]))
        {
            std::ofstream jf(job_path, std::ios::binary);
            size_t payload_sz = sizeof(Sha1Chunk0Precomp) + (pre.n_chunk - 1) * sizeof(Sha1ExtraChunk);
            jf.write(reinterpret_cast<const char *>(&pre.c0), static_cast<std::streamsize>(payload_sz));
        }

        const char *cxx_env = std::getenv("CXX");
        std::string cxx = (cxx_env && *cxx_env) ? cxx_env : "c++";
        std::string cmd = cxx + " -std=c++17 -O2 -Wall -Wextra -Wno-unknown-pragmas -Werror " +
                          cpp_path + " -o " + bin_path;
        check(std::system(cmd.c_str()) == 0, "compile generated CUDA kernel on CPU: " + tc.name);

        FILE *pipe = popen(bin_path.c_str(), "r");
        check(pipe != nullptr, "run compiled kernel harness: " + tc.name);
        char line[4096] = {};
        check(std::fgets(line, sizeof(line), pipe) != nullptr, "read kernel output: " + tc.name);
        int rc = pclose(pipe);
        check(rc == 0, "kernel harness exit 0: " + tc.name);

        std::istringstream iss(line);
        uint32_t got_total_count = 0;
        iss >> got_total_count;
        std::vector<uint32_t> got_offsets;
        uint32_t v;
        while (iss >> v) got_offsets.push_back(v);
        std::sort(got_offsets.begin(), got_offsets.end());

        check(got_total_count == expected_offsets.size(),
              tc.name + " match count: got=" + std::to_string(got_total_count) +
                  " exp=" + std::to_string(expected_offsets.size()));
        if (expected_offsets.size() <= 64) {
            check(got_offsets == expected_offsets, tc.name + " exact offset list match");
        } else {
            // Every recorded offset must be in expected_offsets
            for (uint32_t off : got_offsets) {
                check(std::binary_search(expected_offsets.begin(), expected_offsets.end(), off),
                      tc.name + " recorded offset is valid");
            }
        }

        std::remove(cpp_path.c_str());
        std::remove(bin_path.c_str());
        std::remove(job_path.c_str());
        std::cout << "      [OK] " << tc.name << " (" << pre.n_chunk << " chunk"
                  << (pre.n_chunk > 1 ? "s" : "") << ", r75=" << (pat.can_early_exit_r75 ? "ON" : "OFF")
                  << ", verified " << got_total_count << " hits across " << tc.n_offsets << " offsets)\n";
    }
}

// 6. SafeStack & GPGWorker rapid start/full-queue/shutdown stress test (zero deadlock)
void test_worker_shutdown_stress() {
    std::cout << "[6/6] Stress-testing GPGWorker & SafeStack shutdown (zero deadlock)...\n";
    // n_thread == 0 must throw immediately instead of deadlocking
    bool threw = false;
    try {
        GPGWorker w0(0, "ed25519");
    } catch (const std::runtime_error &) {
        threw = true;
    }
    check(threw, "GPGWorker(0, ...) throws instead of deadlocking");

    for (int round = 0; round < 10; round++) {
        GPGWorker w(4, (round % 2 == 0) ? "ed25519" : "cv25519");
        auto k = w.recv_key();
        check(k.has_value(), "recv_key returned a key");
        // Let worker threads fill the bounded stack completely, then shut down abruptly
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        w.shutdown();
        // Idempotent second shutdown
        w.shutdown();
    }
}

} // namespace

int main() {
    gcry_check_version(GCRYPT_VERSION);
    gcry_control(GCRYCTL_DISABLE_SECMEM, 0);
    gcry_control(GCRYCTL_INITIALIZATION_FINISHED, 0);

    test_rfc_25519_vectors();
    test_gpg_packets();
    test_sha1_precomp_equivalence();
    test_pattern_dsl_and_errors();
    test_generated_cuda_kernel_on_cpu();
    test_worker_shutdown_stress();

    std::cout << "\nALL TESTS PASSED (" << g_pass << " assertions verified)!\n";
    return 0;
}
