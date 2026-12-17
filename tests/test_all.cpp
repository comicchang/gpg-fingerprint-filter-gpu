#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <gcrypt.h>

#include "fast_25519.hpp"
#include "gpg_helper.hpp"
#include "gpu_runner.hpp"
#include "pattern_compiler.hpp"
#include "platform_compat.hpp"
#include "sha1_precomp.hpp"
#include "ssh_vanity.hpp"

namespace {

int g_pass = 0;

void check(bool cond, const std::string &msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        std::exit(1);
    }
    g_pass++;
}

bool has_substr(const std::string &hay, const std::string &needle) {
    return hay.find(needle) != std::string::npos;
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
    std::cout << "[1/10] Testing RFC 8032 (Ed25519) & RFC 7748 (X25519) vectors...\n";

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
    std::cout << "[2/10] Testing GPGKey packet serialization & lengths (all algorithms)...\n";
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
        check(sha1_padded_chunk_count(fpr_pkt.size()) == GPGKey::expected_hash_chunks(algo),
              algo + " expected hash chunk count matches actual padded length");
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

    for (const char *algo : {"ed25519-v6", "x25519-v6"}) {
        GPGKey key(algo);
        key.set_creation_time(0x12345678u);
        const bool encrypt = std::string(algo) == "x25519-v6";
        auto prefix = from_hex(encrypt ? "9b0000002a06123456781900000020" :
                                         "9b0000002a06123456781b00000020");
        auto packet = key.load_fpr_hash_packet();
        check(packet.size() == 47 && std::equal(prefix.begin(), prefix.end(), packet.begin()),
              std::string(algo) + " RFC 9580 fingerprint packet");
        const auto secret = key.load_seckey_packet();
        check(secret.size() == 77 && secret[0] == (encrypt ? 0xc7 : 0xc5) && secret[1] == 75 &&
              std::equal(packet.begin() + 5, packet.end(), secret.begin() + 2) && secret[44] == 0,
              std::string(algo) + " native unencrypted secret key packet");
        uint8_t derived[32];
        if (encrypt)
            fast25519::x25519_pubkey_from_scalar_le(secret.data() + 45, derived);
        else
            fast25519::ed25519_pubkey_from_seed(secret.data() + 45, derived);
        check(std::equal(derived, derived + 32, packet.begin() + 15),
              std::string(algo) + " serialized secret derives printed public key");
        uint8_t digest[32];
        gcry_md_hash_buffer(GCRY_MD_SHA256, digest, packet.data(), packet.size());
        const auto actual = key.fingerprint_bytes();
        check(std::equal(actual.begin(), actual.end(), digest) && key.fingerprint_hex().size() == 64,
              std::string(algo) + " 256-bit fingerprint");
    }

    GPGKey primary("ed25519-v6");
    GPGKey subkey("x25519-v6");
    primary.set_creation_time(0x12345670u);
    subkey.set_creation_time(0x12345678u);
    const auto primary_blob = primary.export_secret_key();
    auto loaded_primary = GPGKey::load_v6_ed25519_primary(primary_blob);
    const auto primary_meta = GPGKey::read_v6_primary_metadata(primary_blob);
    check(primary_meta.valid && loaded_primary.fingerprint_hex() == primary.fingerprint_hex(),
          "v6 primary reload preserves fingerprint");
    check(subkey.set_primary_metadata(primary_meta), "v6 subkey accepts older primary metadata");
    const auto grafted = subkey.export_certificate_with_subkey(loaded_primary);
    check(grafted.size() > primary_blob.size() + subkey.load_seckey_packet().size(),
          "v6 graft contains primary, subkey, and binding signature");
    GPGKey newer("x25519-v6");
    newer.set_creation_time(0x12345670u - 1u);
    check(!newer.set_primary_metadata(primary_meta), "v6 subkey rejects newer primary ordering");

    // LibrePGP v5 (Ed448 primary + Cv448/X448 encryption subkey) packet & binding checks
    check(GPGKey::normalize_algorithm("X448") == "cv448", "X448 alias normalizes to cv448");
    check(GPGKey::is_v5_algorithm("ed448") && GPGKey::is_v5_algorithm("x448"), "v5 algorithm predicate");
    check(GPGKey::is_sha256_algorithm("ed448") && GPGKey::is_sha256_algorithm("cv448") &&
          GPGKey::is_sha256_algorithm("ed25519-v6") && !GPGKey::is_sha256_algorithm("ed25519"),
          "SHA-256 algorithm predicate");

    for (const char *algo : {"ed448", "cv448", "x448"}) {
        GPGKey k5(algo);
        k5.set_creation_time(0x65432100u);
        const bool is_sub = (std::string(algo) != "ed448");
        auto pkt5 = k5.load_fpr_hash_packet();
        check(pkt5[0] == 0x9A && pkt5[5] == 0x05, std::string(algo) + " LibrePGP v5 0x9A header");
        check(pkt5.size() == (is_sub ? 81u : 78u), std::string(algo) + " v5 preimage length");
        check(GPGKey::expected_hash_chunks(algo) == 2u, std::string(algo) + " expects 2 SHA-256 chunks");
        auto sec5 = k5.load_seckey_packet();
        check(sec5[0] == (is_sub ? 0xC7 : 0xC5), std::string(algo) + " v5 new-format secret key tag");
        uint8_t digest[32];
        gcry_md_hash_buffer(GCRY_MD_SHA256, digest, pkt5.data(), pkt5.size());
        const auto actual = k5.fingerprint_bytes();
        check(std::equal(actual.begin(), actual.end(), digest) && k5.fingerprint_hex().size() == 64,
              std::string(algo) + " 64-hex SHA-256 fingerprint");
    }

    GPGKey v5_pri("ed448");
    GPGKey v5_sub("cv448");
    v5_pri.set_creation_time(0x65432100u);
    v5_sub.set_creation_time(0x65432110u);
    const auto v5_pri_blob = v5_pri.export_secret_key();
    auto loaded_v5_pri = GPGKey::load_v5_ed448_primary(v5_pri_blob);
    check(loaded_v5_pri.fingerprint_hex() == v5_pri.fingerprint_hex() &&
          loaded_v5_pri.get_creation_time() == v5_pri.get_creation_time(),
          "v5 Ed448 primary reload preserves fingerprint and timestamp");
    const auto v5_bound = v5_sub.export_certificate_with_subkey(loaded_v5_pri);
    check(v5_bound.size() > v5_pri_blob.size() + v5_sub.load_seckey_packet().size(),
          "v5 bound certificate contains primary, subkey, and binding signature");

    // Reject subkey created earlier than primary
    GPGKey v5_sub_early("cv448");
    v5_sub_early.set_creation_time(0x65432100u - 1u);
    bool v5_order_threw = false;
    try {
        (void)v5_sub_early.export_certificate_with_subkey(loaded_v5_pri);
    } catch (const std::runtime_error &) {
        v5_order_threw = true;
    }
    check(v5_order_threw, "v5 subkey binding rejects creation time earlier than primary");

    // Reject corrupted v5 primary checksum
    auto bad_v5_blob = v5_pri_blob;
    bad_v5_blob[141] ^= 0xFF;
    bool v5_csum_threw = false;
    try {
        (void)GPGKey::load_v5_ed448_primary(bad_v5_blob);
    } catch (const std::runtime_error &) {
        v5_csum_threw = true;
    }
    check(v5_csum_threw, "load_v5_ed448_primary rejects corrupted secret key checksum");
}

// 3. SHA-1 padding boundary + GF(2) precomputation exactness across ALL chunk counts
void test_sha1_precomp_equivalence() {
    std::cout << "[3/10] Testing SHA-1 padding boundaries & GF(2) precomputation...\n";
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
    std::cout << "[4/10] Testing Pattern DSL parsing, error checks, and probability estimation...\n";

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

    // Verify compile-time CUDA codegen switches match active preprocessor configuration.
    {
        const std::string cuda_5chunk =
            generate_fused_kernel(GpuBackendKind::Cuda, 5, p_batch);
#if GPG_UNROLL_EXTRA_CHUNKS
        check(!has_substr(cuda_5chunk, "#pragma unroll 1"),
              "default GPG_UNROLL_EXTRA_CHUNKS=1 unrolls intermediate chunks");
#else
        check(has_substr(cuda_5chunk, "#pragma unroll 1"),
              "GPG_UNROLL_EXTRA_CHUNKS=0 emits #pragma unroll 1");
#endif
#if GPG_CUDA_USE_LOP3
        check(has_substr(cuda_5chunk, "lop3.b32"), "GPG_CUDA_USE_LOP3=1 emits inline LOP3 PTX");
#else
        check(!has_substr(cuda_5chunk, "lop3.b32"), "GPG_CUDA_USE_LOP3=0 omits LOP3 PTX");
#endif
#if GPG_CUDA_USE_FUNNEL
        check(has_substr(cuda_5chunk, "__funnelshift_l"), "GPG_CUDA_USE_FUNNEL=1 emits funnel shift");
#else
        check(!has_substr(cuda_5chunk, "__funnelshift_l"), "GPG_CUDA_USE_FUNNEL=0 omits funnel shift");
#endif
    }

    // Verify >= 53-bit patterns do NOT suffer IEEE-754 cancellation to 0.0 / 160.0 bits!
    auto p_64bit = compile_pattern_spec("0123456789abcdef");
    check(p_64bit.estimated_hit_probability > 0.0, "64-bit pattern prob > 0 (no underflow)");
    check(p_64bit.estimated_difficulty_bits > 63.9 && p_64bit.estimated_difficulty_bits < 64.1,
          "64-bit pattern difficulty == 64.0 bits");
    auto p_128bit = compile_pattern_spec("0123456789abcdef0123456789abcdef");
    check(p_128bit.estimated_difficulty_bits > 127.9 && p_128bit.estimated_difficulty_bits < 128.1,
          "128-bit pattern difficulty == 128.0 bits");

    const std::string full_v6 = "a" + std::string(62, '0') + "b";
    const auto v6_exact = compile_pattern_spec("^" + full_v6 + "$", {false, true});
    std::array<uint32_t, 8> h6 = {0xa0000000u, 0, 0, 0, 0, 0, 0, 0xbu};
    check(v6_exact.matches_cpu(h6.data()) && v6_exact.estimated_difficulty_bits == 256.0,
          "v6 exact pattern uses all 64 digits");
    h6[7] = 0;
    check(!v6_exact.matches_cpu(h6.data()), "v6 exact pattern rejects a different final word");

    // Verify check_h4 subsumption pruning collapses redundant multi-clause guards without losing accuracy.
    {
        auto count_returns_in_fn = [](const std::string &src, const std::string &fn_sig) -> int {
            size_t pos = src.find(fn_sig);
            if (pos == std::string::npos)
                return -1;
            size_t end = src.find("\n}\n", pos);
            if (end == std::string::npos)
                return -1;
            int cnt = 0;
            size_t cur = pos;
            while ((cur = src.find("return true;", cur)) != std::string::npos && cur < end) {
                cnt++;
                cur += 12;
            }
            return cnt;
        };

        const auto p_slide = compile_pattern_spec("x{14}|x{14}.|x{14}..");
        check(p_slide.can_early_exit_r75, "x{14}|x{14}.|x{14}.. enables Round-75 early exit");
        const std::string fns_slide = generate_match_functions(GpuBackendKind::Cuda, p_slide);
        check(count_returns_in_fn(fns_slide, "bool check_h4(u32 h4)") == 1,
              "x{14}|x{14}.|x{14}.. prunes subsumed guards to 1 check in check_h4");
        check(count_returns_in_fn(fns_slide, "bool check_full(") == 3,
              "x{14}|x{14}.|x{14}.. preserves all 3 clauses in check_full");
        // Verify all 3 windows match and a 13-run is rejected.
        const std::array<uint32_t, 5> w0 = {0, 0, 0, 0x12AAAAAAu, 0xAAAAAAAAu};
        const std::array<uint32_t, 5> w1 = {0, 0, 0, 0x1AAAAAAAu, 0xAAAAAAA2u};
        const std::array<uint32_t, 5> w2 = {0, 0, 0, 0xAAAAAAAAu, 0xAAAAAA12u};
        const std::array<uint32_t, 5> no = {0, 0, 0, 0x123AAAAAu, 0xAAAAAAAAu};
        check(p_slide.matches_cpu(w0.data()) && p_slide.matches_cpu(w1.data()) &&
                  p_slide.matches_cpu(w2.data()) && !p_slide.matches_cpu(no.data()),
              "x{14}|x{14}.|x{14}.. matches all 3 sliding windows and rejects 13-run");

        const auto p_lit_sub = compile_pattern_spec("deadbeef|....beef");
        const std::string fns_lit = generate_match_functions(GpuBackendKind::Cuda, p_lit_sub);
        check(count_returns_in_fn(fns_lit, "bool check_h4(u32 h4)") == 1,
              "deadbeef|....beef prunes stronger literal guard in check_h4");

        const auto p_disj = compile_pattern_spec("deadbeef|cafebabe");
        const std::string fns_disj = generate_match_functions(GpuBackendKind::Cuda, p_disj);
        check(count_returns_in_fn(fns_disj, "bool check_h4(u32 h4)") == 2,
              "deadbeef|cafebabe keeps both disjoint guards in check_h4");
    }
}

// Ground truth for a fused-kernel test window: fingerprints from libgcrypt (v4) or the
// OpenPGP v5/v6 fingerprint path, filtered through the shared CPU matcher.
std::vector<uint32_t> expected_offsets_for(GPGKey &key,
                                           const std::vector<uint8_t> &fpr_pkt,
                                           bool sha256, const CompiledPattern &pat,
                                           uint32_t base_time, uint32_t n_offsets) {
    std::vector<uint32_t> expected;
    for (uint32_t off = 0; off < n_offsets; off++) {
        const uint32_t ts = base_time - off;
        if (!sha256) {
            if (pat.matches_cpu(ref_sha1_words(fpr_pkt, ts)))
                expected.push_back(off);
        } else {
            key.set_creation_time(ts);
            const auto digest = key.fingerprint_bytes();
            std::array<uint32_t, 8> h{};
            for (size_t w = 0; w < h.size(); ++w) {
                for (size_t j = 0; j < 4; ++j)
                    h[w] = (h[w] << 8) | digest[w * 4 + j];
            }
            if (pat.matches_cpu(h.data()))
                expected.push_back(off);
        }
    }
    return expected;
}

#if !defined(_WIN32)
// The generated-kernel harnesses below compile each emitted dialect as C++ with the system C++
// compiler, run the resulting binary and read its stdout through popen(). They require a POSIX
// toolchain; the Windows CI job exercises the host, parser, OpenPGP packet and CpuDeviceRunner
// tests instead (they are pure C++ and need no external compiler at run time).

// Removes MSL [[...]] attributes so the kernel can be compiled as plain C++ in the CPU shim.
std::string strip_msl_attributes(const std::string &src) {
    std::string out;
    out.reserve(src.size());
    for (size_t i = 0; i < src.size();) {
        if (src.compare(i, 2, "[[") == 0) {
            const size_t end = src.find("]]", i + 2);
            if (end == std::string::npos) {
                out.append(src, i, std::string::npos);
                break;
            }
            i = end + 2;
            continue;
        }
        out.push_back(src[i++]);
    }
    return out;
}

// Drops the single `#include <metal_stdlib>` line (unavailable outside the Metal compiler).
std::string strip_metal_include(const std::string &src) {
    std::string out;
    out.reserve(src.size());
    size_t pos = 0;
    while (pos < src.size()) {
        size_t eol = src.find('\n', pos);
        const bool has_newline = eol != std::string::npos;
        if (!has_newline)
            eol = src.size();
        if (src.compare(pos, eol - pos, "#include <metal_stdlib>") != 0) {
            out.append(src, pos, eol - pos);
            if (has_newline)
                out.push_back('\n');
        }
        pos = eol + 1;
    }
    return out;
}

// 4b. SHA-256 search-job builder must support 1..48 blocks and reject the 49th.
void test_sha256_multiblock_builder() {
    std::cout << "[4b/10] Verifying SHA-256 1..48-block job construction...\n";
    const std::vector<size_t> sizes = {10, 47, 78, 119, 1216, 1984, 2624, 3063};
    for (size_t n : sizes) {
        std::vector<uint8_t> packet(n, 0x5Au);
        packet[0] = 0x9B; // v6-style tag; the builder is structure-agnostic below byte 6
        packet[5] = 0x06;
        const Sha256SearchJob job = build_sha256_search_block(packet);
        const uint32_t exp_blocks = static_cast<uint32_t>((n + 9 + 63) / 64);
        check(job.n_blocks == exp_blocks,
              "sha256_builder_" + std::to_string(n) + " blocks: got=" +
                  std::to_string(job.n_blocks) + " exp=" + std::to_string(exp_blocks));

        std::vector<uint8_t> expected(static_cast<size_t>(exp_blocks) * 64, 0);
        std::copy(packet.begin(), packet.end(), expected.begin());
        expected[6] = expected[7] = expected[8] = expected[9] = 0;
        expected[n] = 0x80;
        const uint64_t bits = static_cast<uint64_t>(n) * 8ull;
        for (size_t i = 0; i < 8; i++)
            expected[static_cast<size_t>(exp_blocks) * 64 - 8 + i] =
                static_cast<uint8_t>((bits >> (56 - 8 * i)) & 0xFFu);

        bool words_ok = true;
        for (uint32_t b = 0; b < exp_blocks; b++) {
            for (size_t i = 0; i < 16; i++) {
                const size_t o = static_cast<size_t>(b) * 64 + i * 4;
                const uint32_t word = (static_cast<uint32_t>(expected[o + 0]) << 24) |
                                      (static_cast<uint32_t>(expected[o + 1]) << 16) |
                                      (static_cast<uint32_t>(expected[o + 2]) << 8) |
                                      static_cast<uint32_t>(expected[o + 3]);
                if (job.w[b][i] != word) {
                    words_ok = false;
                    break;
                }
            }
            if (!words_ok)
                break;
        }
        check(words_ok, "sha256_builder_" + std::to_string(n) + " padded words match");

        // Verify precomputed Block 0 folding + Block 1 wk[64] match libgcrypt SHA-256 bit-for-bit.
        for (uint32_t ts : {0u, 1u, 0x6500FFFFu, 0x65010000u, 0xFFFFFFFFu}) {
            std::vector<uint8_t> msg = packet;
            msg[6] = static_cast<uint8_t>(ts >> 24);
            msg[7] = static_cast<uint8_t>(ts >> 16);
            msg[8] = static_cast<uint8_t>(ts >> 8);
            msg[9] = static_cast<uint8_t>(ts);
            std::array<uint8_t, 32> ref_digest{};
            gcry_md_hash_buffer(GCRY_MD_SHA256, ref_digest.data(), msg.data(), msg.size());
            uint32_t got_words[8] = {};
            sha256_eval_precomp_cpu(job, ts, got_words);
            bool eq = true;
            for (int w = 0; w < 8; w++) {
                const uint32_t exp_w = (static_cast<uint32_t>(ref_digest[w * 4 + 0]) << 24) |
                                       (static_cast<uint32_t>(ref_digest[w * 4 + 1]) << 16) |
                                       (static_cast<uint32_t>(ref_digest[w * 4 + 2]) << 8) |
                                       static_cast<uint32_t>(ref_digest[w * 4 + 3]);
                if (got_words[w] != exp_w)
                    eq = false;
            }
            check(eq, "sha256_eval_precomp_cpu matches libgcrypt for n=" + std::to_string(n));
        }
    }
    check(sizeof(Sha256SearchJob) < 4096u, "Sha256SearchJob stays under CUDA 4 KiB arg limit");

    bool threw = false;
    try {
        const std::vector<uint8_t> too_big(kMaxSha256Blocks * 64 - 8, 0x11);
        (void)build_sha256_search_block(too_big);
    } catch (const std::runtime_error &) {
        threw = true;
    }
    check(threw, "sha256_builder rejects a 49-block preimage");
}

// 5. Execute the generated CUDA kernels with CPU shims and compare their offsets
// with libgcrypt fingerprints and the CPU pattern matcher.
void test_generated_cuda_kernel_on_cpu() {
    std::cout << "[5/10] Compiling & executing exact generated fused CUDA kernels on CPU...\n";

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
        {"nistp384_2chunk_full4way", "nistp384", "x{4}", false, 65539},
        {"p512_3chunk",      "p512",    "x{3}|(xy){2}|[0-9]{3}", false, 4099},
        {"p512ecdh_3chunk",  "p512ecdh","x{3}|ab.|@pal(4)", false, 4099},
        {"bp384ecdh_3chunk", "brainpool-p384-ecdh", "x{3}|@asc(3)", false, 4099},
        {"rsa2048_5chunk",   "rsa2048", "x{3}|(xy){2}|^00*f$", false, 2051},
        {"substr_no_r75",    "ed25519", "*bee*", false, 4096},
        {"ed25519_v6", "ed25519-v6", "^0*0$|[0-9]{4}|@asc(3)", false, 4099},
        {"x25519_v6", "x25519-v6", "^g1*g$|*bed*|@pal(4)", true, 4097},
        {"ed448_v5", "ed448", "^0*0$", false, 4099},
        {"cv448_v5", "cv448", "^a*f$", false, 4097},
    };

    for (size_t ci = 0; ci < cases.size(); ci++) {
        const auto &tc = cases[ci];
        GPGKey key(tc.algo);
        auto fpr_pkt = key.load_fpr_hash_packet();
        const bool sha256 = fpr_pkt[0] == 0x9A || fpr_pkt[0] == 0x9B;
        const uint32_t chunks = sha256 ? GPGKey::expected_hash_chunks(tc.algo)
                                       : sha1_padded_chunk_count(fpr_pkt.size());
        CompiledPattern pat = compile_pattern_spec(tc.pattern, {tc.distinct, sha256});
        // Wrapper must stay byte-identical to the dialect-parameterized generator.
        std::string ksrc = generate_fused_cuda_kernel(chunks, pat);
        check(ksrc == generate_fused_kernel(GpuBackendKind::Cuda, chunks, pat),
              tc.name + " generate_fused_cuda_kernel wrapper == generate_fused_kernel(Cuda)");
        if (tc.name == "nistp384_2chunk_full4way") {
            check(has_substr(ksrc, "const u32 h4A = eA, h4B = eB, h4C = eC, h4D = eD;"),
                  "selective 2-chunk pattern activates full 4-way Chunk 1 cold-recompute path");
            const CompiledPattern weak_h4 = compile_pattern_spec("^deadbeef*0", {false, false});
            const std::string weak_src = generate_fused_cuda_kernel(2, weak_h4);
            check(!has_substr(weak_src, "const u32 h4A = eA, h4B = eB, h4C = eC, h4D = eD;"),
                  "weak h4 guard falls back to split 2x2 Chunk 1 instead of cold recompute");
            const std::string pre_volta_src = generate_fused_cuda_kernel(2, pat, /*prefer_2way_ilp=*/true);
            check(has_substr(pre_volta_src, "const u32 base_odd   = base_time | 1u;") &&
                      has_substr(pre_volta_src, "RND0_2(wk, wk);") &&
                      !has_substr(pre_volta_src, "base_aligned"),
                  "pre-Volta prefer_2way_ilp=true emits 2-way ILP CUDA kernel");
        }

        // Alternate even and odd base_time so both align_skip=1 and align_skip=0 paths in the
        // tB = tA ^ 1u GF(2) differential schedule (plus low-half timestamp rollover) are verified.
        const uint32_t base_time = 0x65010008u + static_cast<uint32_t>(ci & 3u);
        const std::vector<uint32_t> expected_offsets =
            expected_offsets_for(key, fpr_pkt, sha256, pat, base_time, tc.n_offsets);
        check(!expected_offsets.empty(), tc.name + " should have >= 1 expected hit in test window");

        // Emit CPU harness wrapping the EXACT generated CUDA kernel source (PID-scoped paths)
        std::string tag = std::to_string(platform_compat::process_id()) + "_" + std::to_string(ci);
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
            )CPP" << (sha256 ? "sha256_vanity_fused" : "sha1_vanity_fused") << "(job, "
                  << base_time << "u, " << tc.n_offsets << R"CPP(u, &out);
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

        // Pass the same by-value job bytes as the CUDA driver receives.
        {
            std::ofstream jf(job_path, std::ios::binary);
            if (sha256) {
                const auto job = build_sha256_search_block(fpr_pkt);
                jf.write(reinterpret_cast<const char *>(&job), sizeof(job));
            } else {
                const auto pre = build_sha1_precomp(fpr_pkt);
                size_t payload_sz = sizeof(pre.c0) + (chunks - 1) * sizeof(pre.extra[0]);
                jf.write(reinterpret_cast<const char *>(&pre.c0), static_cast<std::streamsize>(payload_sz));
            }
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
        std::cout << "      [OK] " << tc.name << " (" << chunks << " chunk"
                  << (chunks > 1 ? "s" : "") << ", r75=" << (pat.can_early_exit_r75 ? "ON" : "OFF")
                  << ", verified " << got_total_count << " hits across " << tc.n_offsets << " offsets)\n";
    }
}

// 6. Metal MSL codegen: structural checks plus execution of the EXACT generated MSL kernel
// through a CPU dialect shim, compared against libgcrypt/OpenPGP ground truth.
void test_generated_metal_kernel_on_cpu() {
    std::cout << "[6/10] Verifying & executing generated Metal MSL kernels on CPU...\n";

    struct Case {
        std::string name;
        std::string algo;
        std::string pattern;
        bool distinct;
        uint32_t n_offsets;
    };
    const std::vector<Case> cases = {
        {"ed25519_1chunk_r75",  "ed25519",    "x{3}|@asc(3)|@pal(4)",         false, 4099},
        {"ed25519_1chunk_no_r75", "ed25519",  "^[a-f]{3}|^00",                false, 4095},
        {"cv25519_2chunk_r75",  "cv25519",    "x{3}|(xy){2}|@asc(3)",         false, 4099},
        {"rsa2048_5chunk_r75",  "rsa2048",    "x{3}|(xy){2}|^00*f$",          false, 2051},
        {"ed448_v5_2block",     "ed448",      "^0*0$|@pal(4)",                false, 4099},
        {"ed25519_v6_1block",   "ed25519-v6", "^0*0$|[0-9]{4}",               false, 4099},
    };

    for (size_t ci = 0; ci < cases.size(); ci++) {
        const auto &tc = cases[ci];
        GPGKey key(tc.algo);
        const auto fpr_pkt = key.load_fpr_hash_packet();
        const bool sha256 = fpr_pkt[0] == 0x9A || fpr_pkt[0] == 0x9B;
        const uint32_t chunks = sha256 ? GPGKey::expected_hash_chunks(tc.algo)
                                       : sha1_padded_chunk_count(fpr_pkt.size());
        const CompiledPattern pat = compile_pattern_spec(tc.pattern, {tc.distinct, sha256});
        const std::string msl = generate_fused_kernel(GpuBackendKind::Metal, chunks, pat);

        // ---- Dialect structure ----
        check(has_substr(msl, "#include <metal_stdlib>"), tc.name + " includes metal_stdlib");
        check(has_substr(msl, "using namespace metal;"), tc.name + " uses the metal namespace");
        check(has_substr(msl, "typedef ulong u64;"), tc.name + " uses MSL 64-bit ulong");
        check(has_substr(msl, "[[buffer(0)]]") && has_substr(msl, "[[buffer(1)]]") &&
                  has_substr(msl, "[[buffer(2)]]"),
              tc.name + " binds job/dispatch/match buffers 0..2");
        check(has_substr(msl, "constant const KernelJobArgs &job [[buffer(0)]]"),
              tc.name + " passes the job in the constant address space");
        check(has_substr(msl, "constant const DispatchParams &params [[buffer(1)]]"),
              tc.name + " packs base_time/total_offsets into DispatchParams");
        check(has_substr(msl, "device MatchBuffer *out [[buffer(2)]]"),
              tc.name + " writes matches through a device buffer");
        check(has_substr(msl, "thread_position_in_grid") &&
                  has_substr(msl, "threads_per_grid"),
              tc.name + " uses Metal thread grid builtins");
        check(has_substr(msl, "atomic_fetch_add_explicit(&out->count, 1u, memory_order_relaxed)"),
              tc.name + " uses MSL relaxed atomic_fetch_add_explicit");
        check(has_substr(msl, "static inline bool check_full("),
              tc.name + " emits static inline SWAR predicates");
        check(has_substr(msl, std::string("kernel void ") +
                                  (sha256 ? "sha256_vanity_fused" : "sha1_vanity_fused")),
              tc.name + " emits the Metal kernel entry point");
        check(!has_substr(msl, "__device__") && !has_substr(msl, "__global__") &&
                  !has_substr(msl, "__forceinline__"),
              tc.name + " contains no CUDA qualifiers");
        check(!has_substr(msl, "atomicAdd(") && !has_substr(msl, "blockIdx") &&
                  !has_substr(msl, "threadIdx") && !has_substr(msl, "__funnelshift_l") &&
                  !has_substr(msl, "lop3.b32") && !has_substr(msl, "__all_sync("),
              tc.name + " contains no CUDA-only primitives");
        if (!sha256) {
            check(has_substr(msl, "#pragma clang loop unroll(full)"),
                  tc.name + " uses Metal's full-unroll pragma for the schedule");
            check(!has_substr(msl, "#pragma unroll\n"),
                  tc.name + " does not leave the CUDA unroll pragma in MSL");
            check(has_substr(msl, "const u64 loop_end = (total64 + 63UL) & ~63UL;"),
                  tc.name + " rounds loop_end to 64 (2-way ILP x 32 SIMD lanes)");
            check(has_substr(msl, "for (u32 _it = 0u, pairA = tid * 2u; _it < n_iters;"),
                  tc.name + " uses overflow-safe 32-bit loop counter on Metal");
            check(has_substr(msl, "static inline u32 rotl32(u32 x, u32 n) {\n    return rotate(x, n);"),
                  tc.name + " maps rotl32 to MSL rotate()");
            if (pat.can_early_exit_r75) {
                check(has_substr(msl, "static inline bool warp_all(bool cond) {\n    return simd_all(cond);"),
                      tc.name + " maps warp_all to simd_all");
#if GPG_EARLY_EXIT_MODE == 3
                check(has_substr(msl, "if (!(passA || passB)) continue;"),
                      tc.name + " emits the Round-75 per-thread early exit");
#else
                check(has_substr(msl, "warp_all(!(passA || passB))"),
                      tc.name + " emits the Round-75 simd_all early exit");
#endif
            } else {
                check(!has_substr(msl, "warp_all(!(passA || passB))"),
                      tc.name + " omits the Round-75 early exit when impossible");
            }
        } else {
            check(has_substr(msl, "static inline u32 rotr32(u32 x, u32 n) {\n    return rotate(x, 32u - n);"),
                  tc.name + " maps rotr32 to MSL rotate()");
            check(has_substr(msl, "static inline bool check_h7(u32 h7)"),
                  tc.name + " emits check_h7 guard for SHA-256");
            check(has_substr(msl, "const u32 _maj = (b) ^ (_ab & _bc);"),
                  tc.name + " emits Carry-Forward Maj on Metal SHA-256");
            check(has_substr(msl, "for (u32 _it = 0u, off = gid; _it < n_iters;"),
                  tc.name + " uses overflow-safe 32-bit loop counter on Metal SHA-256");
            if (chunks <= 2) {
                check(has_substr(msl, "rotl_mul(x, m30)") && has_substr(msl, "shr_mul(x, m29)"),
                      tc.name + " emits Apple GPU dual-pipe mul64+extr SHA-256 for n_chunk <= 2");
            } else {
                check(!has_substr(msl, "rotl_mul("),
                      tc.name + " keeps compact rotr32 SHA-256 for multi-block Metal kernels");
            }
            if (pat.can_early_exit_r60) {
#if GPG_EARLY_EXIT_MODE == 3
                check(has_substr(msl, "if (!pass_r60) continue;"),
                      tc.name + " emits the Round-60 per-thread early exit");
#else
                check(has_substr(msl, "warp_all(!pass_r60)"),
                      tc.name + " emits the Round-60 simd_all early exit");
#endif
            }
        }

        // ---- Execution through a CPU dialect shim ----
        const uint32_t base_time = 0x65010008u;
        const std::vector<uint32_t> expected_offsets =
            expected_offsets_for(key, fpr_pkt, sha256, pat, base_time, tc.n_offsets);
        check(!expected_offsets.empty(), tc.name + " should have >= 1 expected hit in test window");

        const std::string tag = std::to_string(platform_compat::process_id()) + "_" + std::to_string(ci);
        const std::string cpp_path = "/tmp/test_metal_kernel_" + tag + ".cpp";
        const std::string bin_path = "/tmp/test_metal_kernel_" + tag + ".bin";
        const std::string job_path = "/tmp/test_metal_job_" + tag + ".bin";
        {
            std::ofstream fout(cpp_path);
            fout << R"CPP(
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

typedef unsigned int u32;
typedef unsigned int uint;
typedef unsigned int atomic_uint;
#define ulong unsigned long long
namespace metal {}
using namespace metal;
#define kernel
#define constant
#define device
#define memory_order_relaxed 0

inline u32 rotate(u32 x, u32 n) { n &= 31u; return n == 0u ? x : ((x << n) | (x >> (32u - n))); }
inline bool simd_all(bool cond) { return cond; }
inline unsigned int atomicAdd(unsigned int *p, unsigned int v) { unsigned int old = *p; *p += v; return old; }
#define atomic_fetch_add_explicit(p, v, order) atomicAdd((p), (v))

)CPP";
            fout << strip_msl_attributes(strip_metal_include(msl)) << "\n";
            fout << R"CPP(
int main() {
    KernelJobArgs job{};
    std::FILE *fp = std::fopen(")CPP" << job_path << R"CPP(", "rb");
    if (!fp || std::fread(&job, sizeof(job), 1, fp) != 1) return 2;
    std::fclose(fp);

    MatchBuffer out{};
    const DispatchParams params{)CPP"
                 << base_time << R"CPP(u, )CPP" << tc.n_offsets
                 << R"CPP(u, (1u << 30), (1u << 26), (1u << 29)};
    // Simulate dispatchThreadgroups(4) x threadsPerThreadgroup(32) = 128 threads, stride 128.
    for (unsigned int tid = 0; tid < 128u; tid++) {
        )CPP" << (sha256 ? "sha256_vanity_fused" : "sha1_vanity_fused") << R"CPP((job, params, &out, tid, 128u);
    }

    unsigned int n = out.count < MAX_MATCHES ? out.count : MAX_MATCHES;
    std::printf("%u", out.count);
    for (unsigned int i = 0; i < n; i++) std::printf(" %u", out.offsets[i]);
    std::printf("\n");
    return 0;
}
)CPP";
        }

        {
            std::ofstream jf(job_path, std::ios::binary);
            if (sha256) {
                const auto job = build_sha256_search_block(fpr_pkt);
                jf.write(reinterpret_cast<const char *>(&job), sizeof(job));
            } else {
                const auto pre = build_sha1_precomp(fpr_pkt);
                const size_t payload_sz = sizeof(pre.c0) + (chunks - 1) * sizeof(pre.extra[0]);
                jf.write(reinterpret_cast<const char *>(&pre.c0),
                         static_cast<std::streamsize>(payload_sz));
            }
        }

        const char *cxx_env = std::getenv("CXX");
        std::string cxx = (cxx_env && *cxx_env) ? cxx_env : "c++";
        std::string cmd = cxx + " -std=c++17 -O2 -Wall -Wextra -Wno-unknown-pragmas "
                                "-Wno-unused-function -Werror " +
                          cpp_path + " -o " + bin_path;
        check(std::system(cmd.c_str()) == 0, "compile generated Metal MSL kernel on CPU: " + tc.name);

        FILE *pipe = popen(bin_path.c_str(), "r");
        check(pipe != nullptr, "run compiled MSL harness: " + tc.name);
        char line[4096] = {};
        check(std::fgets(line, sizeof(line), pipe) != nullptr, "read MSL kernel output: " + tc.name);
        check(pclose(pipe) == 0, "MSL kernel harness exit 0: " + tc.name);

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
            for (uint32_t off : got_offsets)
                check(std::binary_search(expected_offsets.begin(), expected_offsets.end(), off),
                      tc.name + " recorded offset is valid");
        }

        std::remove(cpp_path.c_str());
        std::remove(bin_path.c_str());
        std::remove(job_path.c_str());
        std::cout << "      [OK] " << tc.name << " (" << chunks << " chunk"
                  << (chunks > 1 ? "s" : "") << ", " << (sha256 ? "sha256" : "sha1")
                  << ", r75=" << (pat.can_early_exit_r75 ? "ON" : "OFF") << ", verified "
                  << got_total_count << " hits across " << tc.n_offsets << " offsets)\n";
    }
}

#endif // !_WIN32

// 7. Runtime backend registry + CpuDeviceRunner end-to-end (dual-slot async pipeline).
void test_cpu_device_runner() {
    std::cout << "[7/10] Testing the backend registry & CpuDeviceRunner...\n";

    // The test binary compiles only the CPU backend as a built-in, but GPU plugin modules may be
    // discoverable next to the executable or via GPG_FILTER_BACKEND_DIR (source-tree builds), so
    // only the CPU contract and the fallback rule are asserted here.
    const std::vector<std::string> backends = available_gpu_backends();
    check(std::find(backends.begin(), backends.end(), "cpu") != backends.end(),
          "cpu backend is registered");
    check(resolve_gpu_backend("cpu") == "cpu", "explicit cpu resolves");
    const std::string auto_backend = resolve_gpu_backend("auto");
    check(std::find(backends.begin(), backends.end(), auto_backend) != backends.end(),
          "'auto' resolves to a registered backend");
    if (backends.size() == 1u)
        check(auto_backend == "cpu", "auto resolves to cpu when no plugins are present");
    check(resolve_gpu_backend("") == auto_backend, "empty request resolves like auto");
    for (const char *gpu : {"metal", "cuda"}) {
        if (std::find(backends.begin(), backends.end(), gpu) != backends.end())
            continue; // compiled in: resolving depends on this machine, covered by e2e runs
        bool threw = false;
        try {
            (void)resolve_gpu_backend(gpu);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        check(threw, std::string("uncompiled backend '") + gpu + "' is rejected");
        threw = false;
        try {
            (void)list_gpu_devices(gpu);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        check(threw, std::string("list_gpu_devices('") + gpu + "') is rejected");
    }

    const std::vector<GpuDeviceInfo> cpu_devs = list_cpu_devices();
    check(cpu_devs.size() == 1u && cpu_devs[0].backend == "cpu" && !cpu_devs[0].is_gpu &&
              cpu_devs[0].ordinal == 0 && !cpu_devs[0].detail.empty(),
          "list_cpu_devices() exposes exactly one virtual host device");
    check(list_gpu_devices("cpu").size() == 1u, "list_gpu_devices(cpu)");
    check(list_gpu_devices("all").size() >= cpu_devs.size(),
          "list_gpu_devices(all) includes the cpu device");

    {
        // Constructor validation is shared with the GPU backends' contract.
        const CompiledPattern pat = compile_pattern_spec("deadbeef");
        bool threw = false;
        try {
            (void)create_gpu_runner("cpu", 1, 1000, 4, pat);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        check(threw, "cpu ordinal 1 is rejected (single host device)");
        threw = false;
        try {
            (void)create_gpu_runner("cpu", 0, 0, 4, pat);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        check(threw, "cpu runner rejects time_offset 0");
    }

    struct Case {
        std::string name;
        std::string algo;
        std::string pattern;
        bool distinct;
        uint32_t window;
        uint32_t threads;
    };
    const std::vector<Case> cases = {
        {"cpu_ed25519_r75", "ed25519", "x{3}|@asc(3)|@pal(4)", false, 4099, 8},
        {"cpu_cv25519_2chunk", "cv25519", "x{3}|(xy){2}|ab.", false, 2051, 4},
        {"cpu_ed25519_v6", "ed25519-v6", "^0*0$|[0-9]{4}", false, 4099, 3},
        {"cpu_ed448_v5_2block", "ed448", "^0*0$|@pal(4)", false, 4099, 1},
    };

    for (const auto &tc : cases) {
        GPGKey key(tc.algo);
        const auto fpr_pkt = key.load_fpr_hash_packet();
        const bool sha256 = fpr_pkt[0] == 0x9A || fpr_pkt[0] == 0x9B;
        const uint32_t chunks = sha256 ? GPGKey::expected_hash_chunks(tc.algo)
                                       : sha1_padded_chunk_count(fpr_pkt.size());
        const CompiledPattern pat = compile_pattern_spec(tc.pattern, {tc.distinct, sha256});
        const uint32_t base_time = 0x65010008u;
        const std::vector<uint32_t> expected_offsets =
            expected_offsets_for(key, fpr_pkt, sha256, pat, base_time, tc.window);
        check(!expected_offsets.empty(), tc.name + " should have >= 1 expected hit");
        const std::string fpr_hex = key.fingerprint_hex();

        auto runner = create_gpu_runner("cpu", 0, tc.window, tc.threads, pat);
        check(runner->device_info().backend == "cpu" && !runner->device_info().is_gpu,
              tc.name + " reports the cpu device");
        check(!runner->slot_busy(0) && !runner->collect_slot(0).has_value(),
              tc.name + " idle slot 0 collects nothing");
        runner->ensure_kernel_compiled(chunks);
        runner->submit_async(0, std::move(key), base_time);
        check(runner->slot_busy(0), tc.name + " slot 0 is busy after submit");
        std::optional<GpuDeviceRunner::CollectedBatch> batch = runner->collect_slot(0);
        check(batch.has_value(), tc.name + " slot 0 collected");
        check(!runner->slot_busy(0), tc.name + " slot 0 idle after collect");
        check(batch->tested_count == tc.window, tc.name + " tested_count == window");
        check(batch->key.fingerprint_hex() == fpr_hex, tc.name + " batch keeps the submitted key");
        check(!batch->key.load_fpr_hash_packet().empty(), tc.name + " batch key still serializes");

        std::vector<uint32_t> expected_ts;
        expected_ts.reserve(expected_offsets.size());
        for (uint32_t off : expected_offsets)
            expected_ts.push_back(base_time - off);
        std::sort(expected_ts.begin(), expected_ts.end(), std::greater<uint32_t>());
        expected_ts.erase(std::unique(expected_ts.begin(), expected_ts.end()), expected_ts.end());
        check(batch->matched_timestamps == expected_ts,
              tc.name + " matched timestamps exactly (got " +
                  std::to_string(batch->matched_timestamps.size()) + ", exp " +
                  std::to_string(expected_ts.size()) + ")");
        std::cout << "      [OK] " << tc.name << " (" << chunks << " chunk"
                  << (chunks > 1 ? "s" : "") << ", " << (sha256 ? "sha256" : "sha1")
                  << ", " << tc.threads << " worker"
                  << (tc.threads > 1 ? "s" : "") << ", verified "
                  << batch->matched_timestamps.size() << " hits across " << tc.window
                  << " offsets)\n";
    }

    // Dual-slot: both submissions are in flight before either is collected.
    {
        const CompiledPattern pat = compile_pattern_spec("x{2}");
        const uint32_t base_time = 0x65010008u;
        const uint32_t window = 2048u;
        auto runner = create_gpu_runner("cpu", 0, window, 6, pat);
        runner->ensure_kernel_compiled(1);

        GPGKey k0("ed25519");
        GPGKey k1("ed25519");
        const auto p0 = k0.load_fpr_hash_packet();
        const auto p1 = k1.load_fpr_hash_packet();
        const auto exp0 = expected_offsets_for(k0, p0, false, pat, base_time, window);
        const auto exp1 = expected_offsets_for(k1, p1, false, pat, base_time, window);
        check(!exp0.empty() && !exp1.empty(), "dual-slot cases have expected hits");

        if constexpr (GpuDeviceRunner::NUM_SLOTS >= 2) {
            runner->submit_async(0, std::move(k0), base_time);
            runner->submit_async(1, std::move(k1), base_time);
            check(runner->slot_busy(0) && runner->slot_busy(1), "both cpu slots busy");
            auto b0 = runner->collect_slot(0);
            auto b1 = runner->collect_slot(1);
            check(b0.has_value() && b1.has_value(), "both dual-slot batches collected");
            check(b0->tested_count == window && b1->tested_count == window,
                  "dual-slot tested_count == window");

            auto to_ts = [&](const std::vector<uint32_t> &offsets) {
                std::vector<uint32_t> ts;
                for (uint32_t off : offsets)
                    ts.push_back(base_time - off);
                std::sort(ts.begin(), ts.end(), std::greater<uint32_t>());
                return ts;
            };
            check(b0->matched_timestamps == to_ts(exp0) && b1->matched_timestamps == to_ts(exp1),
                  "dual-slot results are independent and exact");
            std::cout << "      [OK] cpu_dual_slot (2 keys in flight, " << exp0.size() << " + "
                      << exp1.size() << " hits verified)\n";
        } else {
            auto to_ts = [&](const std::vector<uint32_t> &offsets) {
                std::vector<uint32_t> ts;
                for (uint32_t off : offsets)
                    ts.push_back(base_time - off);
                std::sort(ts.begin(), ts.end(), std::greater<uint32_t>());
                return ts;
            };
            runner->submit_async(0, std::move(k0), base_time);
            check(runner->slot_busy(0), "single cpu slot busy on first batch");
            auto b0 = runner->collect_slot(0);
            runner->submit_async(0, std::move(k1), base_time);
            auto b1 = runner->collect_slot(0);
            check(b0.has_value() && b1.has_value(), "sequential slot-0 batches collected");
            check(b0->matched_timestamps == to_ts(exp0) && b1->matched_timestamps == to_ts(exp1),
                  "single-slot reuse results are independent and exact");
            std::cout << "      [OK] cpu_single_slot_reuse (" << exp0.size() << " + "
                      << exp1.size() << " hits verified)\n";
        }
    }
}

// 8. SafeStack & GPGWorker rapid start/full-queue/shutdown stress test (zero deadlock)
void test_worker_shutdown_stress() {
    std::cout << "[8/10] Stress-testing GPGWorker & SafeStack shutdown (zero deadlock)...\n";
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

#if !defined(_WIN32)
// ---- GLSL 4.50 -> C++ shim (Vulkan kernel execution on the host) ---------------------------
std::string strip_version_line(const std::string &src) {
    std::string out;
    out.reserve(src.size());
    size_t pos = 0;
    while (pos < src.size()) {
        size_t eol = src.find('\n', pos);
        const bool has_newline = eol != std::string::npos;
        if (!has_newline)
            eol = src.size();
        if (src.compare(pos, eol - pos, "#version 450") != 0) {
            out.append(src, pos, eol - pos);
            if (has_newline)
                out.push_back('\n');
        }
        pos = eol + 1;
    }
    return out;
}

// Drops `layout(...)` qualifier groups (Vulkan-only syntax with no C++ equivalent).
std::string strip_glsl_layouts(const std::string &src) {
    std::string out;
    out.reserve(src.size());
    for (size_t i = 0; i < src.size();) {
        if (src.compare(i, 6, "layout") == 0 && i + 6 < src.size() && src[i + 6] == '(') {
            int depth = 0;
            size_t j = i + 6;
            for (; j < src.size(); j++) {
                if (src[j] == '(') depth++;
                else if (src[j] == ')' && --depth == 0) { j++; break; }
            }
            i = j;
            continue;
        }
        out.push_back(src[i++]);
    }
    return out;
}

// Converts GLSL array constructors (`u32[8](a, b, ...)`) into C++ brace initializers.
std::string glsl_array_ctors_to_braces(const std::string &src) {
    std::string out;
    out.reserve(src.size());
    for (size_t i = 0; i < src.size();) {
        if (src.compare(i, 3, "u32") == 0 && i + 3 < src.size() && src[i + 3] == '[') {
            const size_t close = src.find(']', i + 3);
            if (close != std::string::npos && close + 1 < src.size() && src[close + 1] == '(') {
                int depth = 1;
                size_t k = close + 2;
                for (; k < src.size() && depth > 0; k++) {
                    if (src[k] == '(') depth++;
                    else if (src[k] == ')') depth--;
                }
                if (depth == 0) {
                    out += "{ " + src.substr(close + 2, k - close - 3) + " }";
                    i = k;
                    continue;
                }
            }
        }
        out.push_back(src[i++]);
    }
    return out;
}

std::string replace_all(std::string src, const std::string &from, const std::string &to) {
    for (size_t pos = 0; (pos = src.find(from, pos)) != std::string::npos; pos += to.size())
        src.replace(pos, from.size(), to);
    return src;
}

// Mechanical GLSL -> C++ conversion for the execution shim: strip #version/layout qualifiers,
// give the SSBOs names C++ understands, and rename the entry point so the harness keeps main().
std::string glsl_to_cpp_shim(const std::string &src) {
    std::string out = strip_version_line(src);
    out = strip_glsl_layouts(out);
    out = replace_all(out, "readonly buffer JobBuffer { KernelJobArgs job; };", "KernelJobArgs job;");
    out = replace_all(out, "buffer MatchBufferBlock {", "struct MatchBufferBlock {");
    out = replace_all(out, "uniform PushConstants {", "struct PushConstants {");
    out = replace_all(out, "void main()", "void kernel_main()");
    out = glsl_array_ctors_to_braces(out);
    return out;
}

bool tool_available(const char *name) {
    const std::string cmd = std::string("command -v ") + name + " >/dev/null 2>&1";
    return std::system(cmd.c_str()) == 0;
}

// Returns true when a Function/Private array is indexed by a non-constant value. The unrolled
// SHA-1/SHA-256 round schedules must keep every state/schedule access constant-indexed; the
// SHA-256 block-copy loop is the one intentional dynamic access and is allowed by variable name.
bool has_dynamic_function_access(const std::string &spv_path,
                                 const std::string &allowed_var) {
    const std::string asm_path = spv_path + ".asm";
    const std::string cmd = "spirv-dis " + spv_path + " -o " + asm_path + " >/dev/null 2>&1";
    if (std::system(cmd.c_str()) != 0) {
        std::remove(asm_path.c_str());
        return true;
    }
    std::ifstream in(asm_path);
    std::string line;
    bool bad = false;
    while (std::getline(in, line)) {
        if (line.find("OpAccessChain %_ptr_Function") == std::string::npos)
            continue;
        if (line.find("%int_") != std::string::npos ||
            line.find("%uint_") != std::string::npos)
            continue;
        if (!allowed_var.empty() && line.find(allowed_var) != std::string::npos)
            continue;
        bad = true;
        break;
    }
    std::remove(asm_path.c_str());
    return bad;
}

#if !defined(_WIN32)
// 9b. Synthetic 20/32/42-block SHA-256 preimages (the PQC shape) through the exact Vulkan
// kernel and CPU shim. This exercises the 2..n_blocks loop, not just the v5/v6 1/2-block path.
void test_sha256_multiblock_vulkan_kernel_on_cpu() {
    std::cout << "[9b/10] Executing synthetic 20/32/42-block SHA-256 Vulkan kernels...\n";
    const uint32_t base_time = 0x65010008u;
    const uint32_t n_offsets = 4096;
    const CompiledPattern pat = compile_pattern_spec("[0-9]{10}", {false, true});

    for (size_t n : {1216u, 1984u, 2624u}) {
        std::vector<uint8_t> packet(n, 0x5Au);
        packet[0] = 0x9B;
        packet[5] = 0x06;
        const Sha256SearchJob job = build_sha256_search_block(packet);
        const uint32_t exp_blocks = static_cast<uint32_t>((n + 9 + 63) / 64);
        check(job.n_blocks == exp_blocks,
              "sha256_multiblock_" + std::to_string(n) + " blocks=" +
                  std::to_string(job.n_blocks));

        std::vector<uint32_t> expected;
        for (uint32_t off = 0; off < n_offsets; off++) {
            const uint32_t ts = base_time - off;
            std::vector<uint8_t> msg = packet;
            msg[6] = static_cast<uint8_t>(ts >> 24);
            msg[7] = static_cast<uint8_t>(ts >> 16);
            msg[8] = static_cast<uint8_t>(ts >> 8);
            msg[9] = static_cast<uint8_t>(ts);
            std::array<uint8_t, 32> digest{};
            gcry_md_hash_buffer(GCRY_MD_SHA256, digest.data(), msg.data(), msg.size());
            std::array<uint32_t, 8> h{};
            for (size_t w = 0; w < h.size(); w++) {
                for (size_t j = 0; j < 4; j++)
                    h[w] = (h[w] << 8) | digest[w * 4 + j];
            }
            if (pat.matches_cpu(h.data()))
                expected.push_back(off);
        }
        check(!expected.empty(), "sha256_multiblock_" + std::to_string(n) +
                                    " has >=1 expected hit");

        const std::string vk =
            generate_fused_kernel(GpuBackendKind::Vulkan, job.n_blocks, pat);
        check(has_substr(vk, "u32 w[768];") &&
                  has_substr(vk, "for (u32 b = 2u; b + 1u < job.n_blocks; ++b)"),
              "sha256_multiblock_" + std::to_string(n) + " emits the multi-block loop");

        const std::string tag = std::to_string(platform_compat::process_id()) + "_mb" +
                                std::to_string(n);
        const std::string cpp_path = "/tmp/test_vk_mb_" + tag + ".cpp";
        const std::string bin_path = "/tmp/test_vk_mb_" + tag + ".bin";
        const std::string job_path = "/tmp/test_vk_mb_" + tag + ".bin.job";
        {
            std::ofstream fout(cpp_path);
            fout << R"CPP(
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
typedef unsigned int uint;
#define inout
#define in
inline uint atomicAdd(uint &p, uint v) { uint old = p; p += v; return old; }
struct GlVec3 { uint x, y, z; };
static GlVec3 gl_GlobalInvocationID{0, 0, 0};
static GlVec3 gl_WorkGroupSize{1, 1, 1};
static GlVec3 gl_NumWorkGroups{1, 1, 1};
)CPP";
            fout << glsl_to_cpp_shim(vk) << "\n";
            fout << R"CPP(
int main() {
    std::FILE *fp = std::fopen(")CPP" << job_path << R"CPP(", "rb");
    if (!fp || std::fread(&job, sizeof(job), 1, fp) != 1) return 2;
    std::fclose(fp);
    params.base_time = )CPP" << base_time << R"CPP(u;
    params.total_offsets = )CPP" << n_offsets << R"CPP(u;
    std::memset(&out_buf, 0, sizeof(out_buf));
    gl_WorkGroupSize.x = 32u;
    gl_NumWorkGroups.x = 4u;
    for (uint tid = 0; tid < 128u; tid++) {
        gl_GlobalInvocationID.x = tid;
        kernel_main();
    }
    unsigned int n = out_buf.count < MAX_MATCHES ? out_buf.count : MAX_MATCHES;
    std::printf("%u", out_buf.count);
    for (unsigned int i = 0; i < n; i++) std::printf(" %u", out_buf.offsets[i]);
    std::printf("\n");
    return 0;
}
)CPP";
        }
        {
            std::ofstream jf(job_path, std::ios::binary);
            jf.write(reinterpret_cast<const char *>(&job), sizeof(job));
        }

        const char *cxx_env = std::getenv("CXX");
        std::string cxx = (cxx_env && *cxx_env) ? cxx_env : "c++";
        const std::string cmd = cxx + " -std=c++17 -O2 -Wall -Wextra -Wno-unknown-pragmas "
                                       "-Wno-unused-function -Wno-unused-parameter -Werror " +
                                cpp_path + " -o " + bin_path;
        check(std::system(cmd.c_str()) == 0,
              "compile synthetic multi-block Vulkan kernel: " + std::to_string(n));

        FILE *pipe = popen(bin_path.c_str(), "r");
        check(pipe != nullptr, "run synthetic multi-block Vulkan harness");
        char line[4096] = {};
        check(std::fgets(line, sizeof(line), pipe) != nullptr,
              "read synthetic multi-block output");
        check(pclose(pipe) == 0, "synthetic multi-block harness exit 0");

        std::istringstream iss(line);
        uint32_t got_total = 0;
        iss >> got_total;
        std::vector<uint32_t> got;
        uint32_t v;
        while (iss >> v) got.push_back(v);
        std::sort(got.begin(), got.end());
        check(got_total == expected.size(),
              "synthetic multi-block match count: got=" + std::to_string(got_total) +
                  " exp=" + std::to_string(expected.size()));
        if (got != expected) {
            std::cout << "      [debug] n=" << n << " got:";
            for (uint32_t x : got) std::cout << " " << x;
            std::cout << " expected:";
            for (uint32_t x : expected) std::cout << " " << x;
            std::cout << "\n";
        }
        check(got == expected, "synthetic multi-block exact offsets match");

        std::remove(cpp_path.c_str());
        std::remove(bin_path.c_str());
        std::remove(job_path.c_str());
        std::cout << "      [OK] sha256_multiblock_" << n << " (" << job.n_blocks
                  << " blocks, " << got_total << " hits)\n";
    }
}
#endif

// 9. Vulkan GLSL 4.50 dialect: structural checks, optional glslangValidator SPIR-V compilation,
// and execution of the EXACT generated shader through the CPU shim against libgcrypt truth.
void test_generated_vulkan_kernel_on_cpu() {
    std::cout << "[9/10] Verifying & executing generated Vulkan GLSL 4.50 kernels...\n";

    // Backend naming: "vulkan" plus the "vk" short alias.
    check(std::string(gpu_backend_name(GpuBackendKind::Vulkan)) == "vulkan",
          "gpu_backend_name(Vulkan) == vulkan");
    check(gpu_backend_from_name("vulkan") == GpuBackendKind::Vulkan, "vulkan backend name resolves");
    check(gpu_backend_from_name("vk") == GpuBackendKind::Vulkan, "vk alias resolves to vulkan");
    check(gpu_backend_from_name("VK") == GpuBackendKind::Vulkan, "backend aliases are case-insensitive");

    const bool have_glslang = tool_available("glslangValidator");
    const bool have_spirv_dis = tool_available("spirv-dis");
    const char *require_tools_env = std::getenv("GPG_REQUIRE_SHADER_TOOLS");
    const bool require_tools = require_tools_env != nullptr && std::string(require_tools_env) != "0";
    if (!have_glslang) {
        if (require_tools) {
            check(false, "glslangValidator is required by GPG_REQUIRE_SHADER_TOOLS");
        }
        std::cout << "      [skip] glslangValidator not on PATH: SPIR-V compilation check skipped\n";
    }
    if (!have_spirv_dis) {
        if (require_tools) {
            check(false, "spirv-dis is required by GPG_REQUIRE_SHADER_TOOLS");
        }
        std::cout << "      [skip] spirv-dis not on PATH: dynamic-index check skipped\n";
    }

    struct Case {
        std::string name;
        std::string algo;
        std::string pattern;
        bool distinct;
        uint32_t n_offsets;
    };
    const std::vector<Case> cases = {
        {"vk_ed25519_1chunk", "ed25519", "x{3}|@asc(3)|@pal(4)", false, 4099},
        {"vk_cv25519_2chunk", "cv25519", "x{3}|(xy){2}|ab.", false, 4099},
        {"vk_rsa2048_5chunk", "rsa2048", "x{3}|(xy){2}|^00*f$", false, 2051},
        {"vk_ed25519_no_r75", "ed25519", "*bee*", false, 4096},
        {"vk_ed25519_v6_1block", "ed25519-v6", "^0*0$|[0-9]{4}", false, 4099},
        {"vk_ed448_v5_2block", "ed448", "^0*0$|@pal(4)", false, 4099},
    };

    for (size_t ci = 0; ci < cases.size(); ci++) {
        const auto &tc = cases[ci];
        GPGKey key(tc.algo);
        const auto fpr_pkt = key.load_fpr_hash_packet();
        const bool sha256 = fpr_pkt[0] == 0x9A || fpr_pkt[0] == 0x9B;
        const uint32_t chunks = sha256 ? GPGKey::expected_hash_chunks(tc.algo)
                                       : sha1_padded_chunk_count(fpr_pkt.size());
        const CompiledPattern pat = compile_pattern_spec(tc.pattern, {tc.distinct, sha256});
        const std::string vk = generate_fused_kernel(GpuBackendKind::Vulkan, chunks, pat);

        // ---- Dialect structure ----
        check(has_substr(vk, "#version 450"), tc.name + " declares GLSL 4.50");
        check(has_substr(vk, "layout(local_size_x_id = 0) in;"),
              tc.name + " uses a local_size_x specialization constant");
        check(has_substr(vk, "layout(push_constant) uniform PushConstants {"),
              tc.name + " passes base_time/window through push constants");
        check(has_substr(vk, "void main()") && has_substr(vk, "gl_GlobalInvocationID.x") &&
                  has_substr(vk, "gl_WorkGroupSize.x * gl_NumWorkGroups.x"),
              tc.name + " uses the Vulkan compute built-ins");
        check(has_substr(vk, "atomicAdd(out_buf.count, 1u)"),
              tc.name + " uses the std430 SSBO atomicAdd");
        check(has_substr(vk, "layout(set = 0, binding = 1) buffer MatchBufferBlock {"),
              tc.name + " binds the match ring buffer as a storage buffer");
        // Zero GLSL extension dependency: no int64 extension/type, no #extension directive, no
        // CUDA/MSL constructs, and no post-hoc string rewrite artefacts.
        check(!has_substr(vk, "#extension") &&
                  !has_substr(vk, "GL_EXT_shader_explicit_arithmetic_types") &&
                  !has_substr(vk, "int64_t") && !has_substr(vk, "typedef ulong"),
              tc.name + " needs no GLSL extension (pure 32-bit)");
        check(!has_substr(vk, "u64 ") && !has_substr(vk, "(u64)"),
              tc.name + " uses no 64-bit integer arithmetic");
        check(!has_substr(vk, "__device__") && !has_substr(vk, "__kernel") &&
                  !has_substr(vk, "blockIdx") && !has_substr(vk, "job->") &&
                  !has_substr(vk, "metal_stdlib") && !has_substr(vk, "(void)"),
              tc.name + " contains no foreign-dialect primitives");
        check(!has_substr(vk, "static inline") && has_substr(vk, "bool check_full("),
              tc.name + " emits plain GLSL predicate functions");
        // No Round-75 early exit: GLSL pruning would need a subgroup-ballot extension.
        check(!has_substr(vk, "warp_all") && !has_substr(vk, "passA"),
              tc.name + " omits the Round-75 early exit");

        if (!sha256) {
            check(has_substr(vk, "while(false)") && !has_substr(vk, "while(0)"),
                  tc.name + " uses a boolean do-while tail (GLSL has no int condition)");
            check(has_substr(vk, "const u32 SHA1_K0 = 0x5A827999u"), tc.name + " defines SHA-1 constants");
            check(has_substr(vk, "u32 rotl32(u32 x, u32 n) {"), tc.name + " emits the GLSL rotl32");
            check(has_substr(vk, "RND0_2(") && has_substr(vk, "RND1_2(") &&
                      !has_substr(vk, "u32 wA[16], wB[16];"),
                  tc.name + " keeps 2-way ILP lanes without rolling window");
            check(has_substr(vk, "if (pairA > 0xFFFFFFFFu - step) break;"),
                  tc.name + " guards the 32-bit grid-stride increment against wraparound");
            if (chunks > 1) {
                check(has_substr(vk, "ExtraChunkArgs extra[" + std::to_string(chunks - 1) + "];"),
                      tc.name + " declares the extra chunks inline in the std430 block");
                const std::string last_extra = std::to_string(chunks - 2);
                check(has_substr(vk, "job.extra[" + last_extra + "].wk[0]") &&
                          has_substr(vk, "job.extra[" + last_extra + "].wk[79]"),
                      tc.name + " reads the final chunk with constant unrolled indices");
                check(!has_substr(vk, "EXPAND_W(wA, i)") &&
                          !has_substr(vk, "wA[i]") && !has_substr(vk, "wB[i]") &&
                          !has_substr(vk, "for (int i = 0; i < 80; i++)"),
                      tc.name + " emits constant-index SHA-1 schedule rounds");
                if (chunks > 2)
                    check(has_substr(vk, "job.extra[ch].wk[0]") &&
                              has_substr(vk, "job.extra[ch].wk[79]"),
                          tc.name + " walks the intermediate chunks with constant indices");
            }
        } else {
            check(has_substr(vk, "const u32 SHA256_IV0 = 0x6A09E667u"),
                  tc.name + " defines SHA-256 constants");
            check(has_substr(vk, "u32 w[768];") && has_substr(vk, "u32 b1_wk[64];"),
                  tc.name + " declares precomputed b1_wk[64] and flattened w[768]");
            check(has_substr(vk, "job.b0_r1_t1_base") && has_substr(vk, "job.b0_w_base_16_30"),
                  tc.name + " uses constant-folded Block 0 fields");
            if (chunks == 2) {
                check(has_substr(vk, "job.b1_wk[0]") && has_substr(vk, "job.b1_wk[60]"),
                      tc.name + " compresses Block 1 from precomputed b1_wk[0..63]");
            }
            if (chunks > 2) {
                check(has_substr(vk, "for (u32 b = 2u; b + 1u < job.n_blocks; ++b)") &&
                          has_substr(vk, "u32[8](SHA256_IV0") && has_substr(vk, "inout u32 st[8]"),
                      tc.name + " loops over intermediate blocks with GLSL array ctors");
            }
            check(has_substr(vk, "const u32 SHA256_K[64] = u32[64]("),
                  tc.name + " initializes K[] as a GLSL const array");
            check(!has_substr(vk, "for (int i = 0; i < 64; i++)") &&
                      !has_substr(vk, "for (int t = 0; t < 64; t++)") &&
                      !has_substr(vk, "SHA256_K[t]"),
                  tc.name + " emits constant-index SHA-256 schedule rounds");
        }

        // ---- glslangValidator: compile the EXACT shader to SPIR-V ----
        if (have_glslang) {
            const std::string tag = std::to_string(platform_compat::process_id()) + "_" + std::to_string(ci);
            const std::string src_path = "/tmp/test_vk_" + tag + ".comp";
            const std::string spv_path = "/tmp/test_vk_" + tag + ".spv";
            {
                std::ofstream fout(src_path);
                fout << vk;
            }
            const std::string cmd = "glslangValidator -V --target-env vulkan1.1 -S comp " + src_path +
                                    " -o " + spv_path + " >/dev/null 2>&1";
            check(std::system(cmd.c_str()) == 0, tc.name + " compiles to SPIR-V with glslangValidator");
            std::ifstream spv(spv_path, std::ios::binary);
            uint32_t magic = 0;
            spv.read(reinterpret_cast<char *>(&magic), sizeof(magic));
            check(spv.good() && magic == 0x07230203u, tc.name + " produced a SPIR-V module");
            if (have_spirv_dis) {
                // Unrolled constant indices leave ZERO dynamic Function-array accesses in SPIR-V
                // across both SHA-1 and SHA-256.
                check(!has_dynamic_function_access(spv_path, ""),
                      tc.name + " has no dynamic function-array indexing in the unrolled rounds");
            }
            std::remove(src_path.c_str());
            std::remove(spv_path.c_str());
        }

        // ---- Execution through the GLSL -> C++ shim ----
        const uint32_t base_time = 0x65010008u;
        const std::vector<uint32_t> expected_offsets =
            expected_offsets_for(key, fpr_pkt, sha256, pat, base_time, tc.n_offsets);
        check(!expected_offsets.empty(), tc.name + " should have >= 1 expected hit in test window");

        const std::string tag = std::to_string(platform_compat::process_id()) + "_" + std::to_string(ci);
        const std::string cpp_path = "/tmp/test_vk_kernel_" + tag + ".cpp";
        const std::string bin_path = "/tmp/test_vk_kernel_" + tag + ".bin";
        const std::string job_path = "/tmp/test_vk_job_" + tag + ".bin";
        {
            std::ofstream fout(cpp_path);
            fout << R"CPP(
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

// Vulkan/GLSL built-ins emulated for the CPU shim.
typedef unsigned int uint;
#define inout
#define in
inline uint atomicAdd(uint &p, uint v) { uint old = p; p += v; return old; }
struct GlVec3 { uint x, y, z; };
static GlVec3 gl_GlobalInvocationID{0, 0, 0};
static GlVec3 gl_WorkGroupSize{1, 1, 1};
static GlVec3 gl_NumWorkGroups{1, 1, 1};

)CPP";
            fout << glsl_to_cpp_shim(vk) << "\n";
            fout << R"CPP(
int main() {
    std::FILE *fp = std::fopen(")CPP" << job_path << R"CPP(", "rb");
    if (!fp || std::fread(&job, sizeof(job), 1, fp) != 1) return 2;
    std::fclose(fp);

    // Push constants are normally written with vkCmdPushConstants().
    params.base_time = )CPP" << base_time << R"CPP(u;
    params.total_offsets = )CPP" << tc.n_offsets << R"CPP(u;

    std::memset(&out_buf, 0, sizeof(out_buf));
    // Simulate dispatch(4 groups) x local_size_x(32) = 128 work-items, matching the stride.
    gl_WorkGroupSize.x = 32u;
    gl_NumWorkGroups.x = 4u;
    for (uint tid = 0; tid < 128u; tid++) {
        gl_GlobalInvocationID.x = tid;
        kernel_main();
    }

    unsigned int n = out_buf.count < MAX_MATCHES ? out_buf.count : MAX_MATCHES;
    std::printf("%u", out_buf.count);
    for (unsigned int i = 0; i < n; i++) std::printf(" %u", out_buf.offsets[i]);
    std::printf("\n");
    return 0;
}
)CPP";
        }

        {
            std::ofstream jf(job_path, std::ios::binary);
            const PreparedSearchJob job = prepare_search_job(key, pat, base_time, tc.n_offsets);
            jf.write(reinterpret_cast<const char *>(job.payload()),
                     static_cast<std::streamsize>(job.payload_bytes()));
        }

        const char *cxx_env = std::getenv("CXX");
        std::string cxx = (cxx_env && *cxx_env) ? cxx_env : "c++";
        std::string cmd = cxx + " -std=c++17 -O2 -Wall -Wextra -Wno-unknown-pragmas "
                                "-Wno-unused-function -Wno-unused-parameter -Werror " +
                          cpp_path + " -o " + bin_path;
        check(std::system(cmd.c_str()) == 0, "compile generated Vulkan kernel on CPU: " + tc.name);

        FILE *pipe = popen(bin_path.c_str(), "r");
        check(pipe != nullptr, "run compiled Vulkan harness: " + tc.name);
        char line[4096] = {};
        check(std::fgets(line, sizeof(line), pipe) != nullptr, "read Vulkan kernel output: " + tc.name);
        check(pclose(pipe) == 0, "Vulkan kernel harness exit 0: " + tc.name);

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
            for (uint32_t off : got_offsets)
                check(std::binary_search(expected_offsets.begin(), expected_offsets.end(), off),
                      tc.name + " recorded offset is valid");
        }

        std::remove(cpp_path.c_str());
        std::remove(bin_path.c_str());
        std::remove(job_path.c_str());
        std::cout << "      [OK] " << tc.name << " (" << chunks << " chunk"
                  << (chunks > 1 ? "s" : "") << ", " << (sha256 ? "sha256" : "sha1")
                  << ", glslang=" << (have_glslang ? "SPIR-V OK" : "skipped") << ", verified "
                  << got_total_count << " hits across " << tc.n_offsets << " offsets)\n";
    }

    // ---- Opt-in Vulkan subgroup ballot (Round-75 early exit) ----
#if GPG_EARLY_EXIT_MODE == 0
    {
        const std::string sub_name = "vk_ed25519_subgroup_r75";
        GPGKey key("ed25519");
        const auto fpr_pkt = key.load_fpr_hash_packet();
        const bool sha256 = fpr_pkt[0] == 0x9A || fpr_pkt[0] == 0x9B;
        const uint32_t chunks = sha256 ? GPGKey::expected_hash_chunks("ed25519")
                                       : sha1_padded_chunk_count(fpr_pkt.size());
        const CompiledPattern pat = compile_pattern_spec("@pal(4)", {false, sha256});
        check(pat.can_early_exit_r75, sub_name + " pattern is Round-75 eligible");
        const std::string vk = generate_fused_kernel(GpuBackendKind::Vulkan, chunks, pat, true);

        check(has_substr(vk, "#extension GL_KHR_shader_subgroup_vote : require"),
              sub_name + " requires GL_KHR_shader_subgroup_vote");
        check(has_substr(vk, "subgroupAll"), sub_name + " uses subgroupAll");
        check(has_substr(vk, "warp_all(!(passA || passB))"),
              sub_name + " gates the early-exit with warp_all");
        check(has_substr(vk, "loop_end"), sub_name + " emits the 64-aligned loop_end");
        check(has_substr(vk, "hasA = (pairA >= align_skip) && (pairA < pair_total)"),
              sub_name + " masks head/tail lanes through hasA");

        // ---- glslangValidator: the subgroup variant must still be valid Vulkan SPIR-V ----
        if (have_glslang) {
            const std::string tag = std::to_string(platform_compat::process_id()) + "_sub";
            const std::string src_path = "/tmp/test_vk_" + tag + ".comp";
            const std::string spv_path = "/tmp/test_vk_" + tag + ".spv";
            {
                std::ofstream fout(src_path);
                fout << vk;
            }
            const std::string cmd = "glslangValidator -V --target-env vulkan1.1 -S comp " +
                                    src_path + " -o " + spv_path + " >/dev/null 2>&1";
            check(std::system(cmd.c_str()) == 0,
                  sub_name + " compiles to SPIR-V with glslangValidator");
            std::ifstream spv(spv_path, std::ios::binary);
            uint32_t magic = 0;
            spv.read(reinterpret_cast<char *>(&magic), sizeof(magic));
            check(spv.good() && magic == 0x07230203u, sub_name + " produced a SPIR-V module");
            std::remove(src_path.c_str());
            std::remove(spv_path.c_str());
        }

        // ---- Execution through the GLSL -> C++ shim ----
        // subgroupAll is modelled as a one-lane subgroup (subgroupAll(c) == c): a subgroup of one
        // is trivially converged, and the skip is only taken when the lane's own candidates fail,
        // so this exercises the early-exit path without changing match semantics.
        const uint32_t base_time = 0x65010008u;
        const uint32_t n_offsets = 4099;
        const std::vector<uint32_t> expected_offsets =
            expected_offsets_for(key, fpr_pkt, sha256, pat, base_time, n_offsets);
        check(!expected_offsets.empty(), sub_name + " should have >= 1 expected hit in test window");

        const std::string tag = std::to_string(platform_compat::process_id()) + "_sub";
        const std::string cpp_path = "/tmp/test_vk_kernel_" + tag + ".cpp";
        const std::string bin_path = "/tmp/test_vk_kernel_" + tag + ".bin";
        const std::string job_path = "/tmp/test_vk_job_" + tag + ".bin";
        std::string shim_src = vk;
        shim_src = replace_all(shim_src, "#extension GL_KHR_shader_subgroup_vote : require\n", "");
        {
            std::ofstream fout(cpp_path);
            fout << R"CPP(
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

// Vulkan/GLSL built-ins emulated for the CPU shim.
typedef unsigned int uint;
#define inout
#define in
inline uint atomicAdd(uint &p, uint v) { uint old = p; p += v; return old; }
// One-lane subgroup model: convergent by construction.
inline bool subgroupAll(bool cond) { return cond; }
struct GlVec3 { uint x, y, z; };
static GlVec3 gl_GlobalInvocationID{0, 0, 0};
static GlVec3 gl_WorkGroupSize{1, 1, 1};
static GlVec3 gl_NumWorkGroups{1, 1, 1};

)CPP";
            fout << glsl_to_cpp_shim(shim_src) << "\n";
            fout << R"CPP(
int main() {
    std::FILE *fp = std::fopen(")CPP" << job_path << R"CPP(", "rb");
    if (!fp || std::fread(&job, sizeof(job), 1, fp) != 1) return 2;
    std::fclose(fp);

    params.base_time = )CPP" << base_time << R"CPP(u;
    params.total_offsets = )CPP" << n_offsets << R"CPP(u;

    std::memset(&out_buf, 0, sizeof(out_buf));
    gl_WorkGroupSize.x = 32u;
    gl_NumWorkGroups.x = 4u;
    for (uint tid = 0; tid < 128u; tid++) {
        gl_GlobalInvocationID.x = tid;
        kernel_main();
    }

    unsigned int n = out_buf.count < MAX_MATCHES ? out_buf.count : MAX_MATCHES;
    std::printf("%u", out_buf.count);
    for (unsigned int i = 0; i < n; i++) std::printf(" %u", out_buf.offsets[i]);
    std::printf("\n");
    return 0;
}
)CPP";
        }

        {
            std::ofstream jf(job_path, std::ios::binary);
            const PreparedSearchJob job = prepare_search_job(key, pat, base_time, n_offsets);
            jf.write(reinterpret_cast<const char *>(job.payload()),
                     static_cast<std::streamsize>(job.payload_bytes()));
        }

        const char *cxx_env = std::getenv("CXX");
        std::string cxx = (cxx_env && *cxx_env) ? cxx_env : "c++";
        std::string cmd = cxx + " -std=c++17 -O2 -Wall -Wextra -Wno-unknown-pragmas "
                                "-Wno-unused-function -Wno-unused-parameter -Werror " +
                          cpp_path + " -o " + bin_path;
        check(std::system(cmd.c_str()) == 0, "compile subgroup Vulkan kernel on CPU: " + sub_name);

        FILE *pipe = popen(bin_path.c_str(), "r");
        check(pipe != nullptr, "run compiled subgroup Vulkan harness: " + sub_name);
        char line[4096] = {};
        check(std::fgets(line, sizeof(line), pipe) != nullptr,
              "read subgroup Vulkan kernel output: " + sub_name);
        check(pclose(pipe) == 0, "subgroup Vulkan kernel harness exit 0: " + sub_name);

        std::istringstream iss(line);
        uint32_t got_total_count = 0;
        iss >> got_total_count;
        std::vector<uint32_t> got_offsets;
        uint32_t v;
        while (iss >> v) got_offsets.push_back(v);
        std::sort(got_offsets.begin(), got_offsets.end());
        check(got_total_count == expected_offsets.size(),
              sub_name + " match count: got=" + std::to_string(got_total_count) +
                  " exp=" + std::to_string(expected_offsets.size()));
        check(got_offsets == expected_offsets, sub_name + " exact offset list match");

        std::remove(cpp_path.c_str());
        std::remove(bin_path.c_str());
        std::remove(job_path.c_str());

        // ---- Negative: an ineligible pattern never takes the early exit ----
        // The flag still selects the subgroup dialect, so the `#extension` and the unused
        // `warp_all` helper are emitted; what must disappear is the ballot-guarded skip itself.
        const CompiledPattern pat_neg = compile_pattern_spec("*bee*", {false, sha256});
        check(!pat_neg.can_early_exit_r75, sub_name + " *bee* is not Round-75 eligible");
        const std::string vk_neg = generate_fused_kernel(GpuBackendKind::Vulkan, chunks, pat_neg, true);
        check(!has_substr(vk_neg, "warp_all(!(passA || passB))") && !has_substr(vk_neg, "passA"),
              sub_name + " ineligible pattern emits no subgroup early-exit call");
        std::cout << "      [OK] " << sub_name << " (" << chunks << " chunk"
                  << (chunks > 1 ? "s" : "") << ", subgroupAll, verified " << got_total_count
                  << " hits across " << n_offsets << " offsets)\n";

        // Verify SHA-256 Round-60 subgroupAll early exit compiles to valid SPIR-V as well.
        const CompiledPattern pat_v6 = compile_pattern_spec("^0*0$|[0-9]{4}", {false, true});
        check(pat_v6.can_early_exit_r60, "SHA-256 suffix pattern enables Round-60 early-exit");
        const CompiledPattern pat_v6_neg = compile_pattern_spec("*bed*", {false, true});
        check(!pat_v6_neg.can_early_exit_r60, "SHA-256 *bed* disables Round-60 early-exit");
        for (uint32_t b_cnt : {1u, 2u}) {
            const std::string vk_r60 =
                generate_fused_kernel(GpuBackendKind::Vulkan, b_cnt, pat_v6, true);
            check(has_substr(vk_r60, "#extension GL_KHR_shader_subgroup_vote : require") &&
                      has_substr(vk_r60, "warp_all(!pass_r60)"),
                  "SHA-256 Vulkan subgroup emits Round-60 warp_all gate");
            if (have_glslang) {
                const std::string spv_tag = std::to_string(platform_compat::process_id()) +
                                            "_sub256_" + std::to_string(b_cnt);
                const std::string src_p = "/tmp/test_vk_" + spv_tag + ".comp";
                const std::string spv_p = "/tmp/test_vk_" + spv_tag + ".spv";
                {
                    std::ofstream fout(src_p);
                    fout << vk_r60;
                }
                const std::string spv_cmd = "glslangValidator -V --target-env vulkan1.1 -S comp " +
                                            src_p + " -o " + spv_p + " >/dev/null 2>&1";
                check(std::system(spv_cmd.c_str()) == 0,
                      "SHA-256 Vulkan subgroup compiles to SPIR-V (blocks=" +
                          std::to_string(b_cnt) + ")");
                if (have_spirv_dis)
                    check(!has_dynamic_function_access(spv_p, ""),
                          "SHA-256 Vulkan subgroup has zero dynamic function-array indexing");
                std::remove(src_p.c_str());
                std::remove(spv_p.c_str());
            }
        }
    }
#else
    std::cout << "      [skip] Vulkan subgroup early-exit check requires GPG_EARLY_EXIT_MODE=0\n";
#endif
}

// 10. dlopen plugin hot-loading: a throwaway module is built, discovered via
// GPG_FILTER_BACKEND_DIR, registered/inspected/instantiated, then a stale-ABI module must be
// rejected with a diagnostic while the built-in cpu fallback keeps working.
void test_backend_plugin_hotload() {
    std::cout << "[10/10] Testing dlopen backend plugin hot-loading...\n";

    // Repository root for -I: __FILE__ is either absolute (CMake) or relative to the project root.
    const std::string file = __FILE__;
    std::string root = ".";
    {
        const size_t slash = file.find_last_of('/');
        if (slash != std::string::npos) {
            const std::string dir = file.substr(0, slash);
            const size_t slash2 = dir.find_last_of('/');
            root = (slash2 == std::string::npos) ? "." : dir.substr(0, slash2);
        }
    }

    // libgcrypt headers are needed by gpu_runner.hpp -> gpg_helper.hpp; reuse the build's flags.
    std::string gcrypt_cflags;
    if (FILE *pc = popen("pkg-config --cflags libgcrypt 2>/dev/null || libgcrypt-config --cflags "
                         "2>/dev/null",
                         "r")) {
        char buf[1024] = {};
        if (std::fgets(buf, sizeof(buf), pc))
            gcrypt_cflags = buf;
        pclose(pc);
        while (!gcrypt_cflags.empty() &&
               (gcrypt_cflags.back() == '\n' || gcrypt_cflags.back() == '\r'))
            gcrypt_cflags.pop_back();
    }

    const std::string dir = "/tmp/gpg_plugin_test_" + std::to_string(platform_compat::process_id());
    const int setup_rc =
        std::system(("rm -rf '" + dir + "' && mkdir -p '" + dir + "'").c_str());
    check(setup_rc == 0, "plugin test directory setup succeeds");
    const std::string ext =
#if defined(__APPLE__)
        ".dylib";
#else
        ".so";
#endif

    const auto write_plugin = [&](const char *file_name, const char *plugin_name,
                                  const char *abi_version) {
        const std::string path = dir + "/" + file_name;
        std::ofstream fout(path);
        fout << R"CPP(
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "gpu_runner.hpp"

namespace {

class FakeRunner final : public GpuDeviceRunner {
public:
    explicit FakeRunner(GpuDeviceInfo info) : info_(std::move(info)) {}
    const GpuDeviceInfo &device_info() const override { return info_; }
    void ensure_kernel_compiled(u32) override {}
    void submit_async(int slot, GPGKey &&, u32) override { busy_[slot] = true; }
    std::optional<CollectedBatch> collect_slot(int slot) override {
        busy_[slot] = false;
        return std::nullopt;
    }
    void submit_async_job(int slot, const PreparedSearchJob &) override { busy_[slot] = true; }
    std::optional<CollectedJobBatch> collect_job_slot(int slot) override {
        busy_[slot] = false;
        return std::nullopt;
    }
    bool slot_busy(int slot) const override { return busy_[slot]; }

private:
    GpuDeviceInfo info_;
    bool busy_[NUM_SLOTS] = {};
};

std::vector<GpuDeviceInfo> fake_list() {
    GpuDeviceInfo info;
    info.ordinal = 0;
    info.backend = ")CPP" << plugin_name << R"CPP(";
    info.name = "Fake plugin device";
    info.detail = "dlopen test backend";
    info.is_gpu = false;
    return {info};
}

std::unique_ptr<GpuDeviceRunner> fake_create(int, u32, u32, const CompiledPattern &) {
    return std::make_unique<FakeRunner>(fake_list().front());
}

} // namespace

extern "C" const GpuBackendPluginV1 *gpg_filter_backend_v1() {
    static const GpuBackendPluginV1 plugin{)CPP" << abi_version << R"CPP(u, ")CPP"
             << plugin_name << R"CPP(", &fake_list, &fake_create};
    return &plugin;
}
)CPP";
        return path;
    };

    // A working module named libgpg_backend_fake.<ext>.
    const std::string fake_src = write_plugin(("plugin_fake.cpp"), "fake",
                                              std::to_string(GPG_FILTER_PLUGIN_ABI_VERSION).c_str());
    // A module with a future ABI version: must be rejected, not crash.
    const std::string stale_src = write_plugin("plugin_stale.cpp", "stale", "999");

    const char *cxx_env = std::getenv("CXX");
    const std::string cxx = (cxx_env && *cxx_env) ? cxx_env : "c++";
    const auto build_plugin = [&](const std::string &src, const std::string &out) {
        const std::string cmd = cxx + " -std=c++17 -O1 -shared -fPIC -DGPG_PIPELINE_SLOTS=" +
                                std::to_string(GPG_PIPELINE_SLOTS) + " " + gcrypt_cflags + " -I'" +
                                root + "/src/core' -I'" + root + "/src/backends' '" + src +
                                "' -o '" + out + "'";
        return std::system(cmd.c_str()) == 0;
    };
    check(build_plugin(fake_src, dir + "/libgpg_backend_fake" + ext),
          "built the fake hot-load plugin module");
    check(build_plugin(stale_src, dir + "/libgpg_backend_stale" + ext),
          "built the stale-ABI plugin module");

    const std::vector<std::string> baseline = available_gpu_backends();

    setenv("GPG_FILTER_BACKEND_DIR", dir.c_str(), 1);
    reload_gpu_backends();

    const std::vector<std::string> names = available_gpu_backends();
    check(std::find(names.begin(), names.end(), "fake") != names.end(),
          "GPG_FILTER_BACKEND_DIR plugin is hot-loaded");
    check(std::find(names.begin(), names.end(), "stale") == names.end(),
          "stale-ABI plugin is rejected");
    check(std::find(names.begin(), names.end(), "cpu") != names.end(),
          "built-in cpu fallback stays registered");
    check(std::find(names.begin(), names.end(), "cpu") < std::find(names.begin(), names.end(), "fake"),
          "built-in cpu is probed before unknown plugins");

    const std::vector<std::string> diags = backend_load_diagnostics();
    bool stale_reported = false;
    for (const auto &diag : diags)
        if (diag.find("stale ABI version 999") != std::string::npos)
            stale_reported = true;
    check(stale_reported, "stale-ABI rejection is reported in backend_load_diagnostics()");

    const std::vector<GpuDeviceInfo> fake_devs = list_gpu_devices("fake");
    check(fake_devs.size() == 1u && fake_devs[0].backend == "fake",
          "list_gpu_devices(fake) returns the plugin device");

    {
        const CompiledPattern pat = compile_pattern_spec("deadbeef");
        auto runner = create_gpu_runner("fake", 0, 1024, 32, pat);
        check(runner->device_info().backend == "fake", "plugin runner reports its backend");
        runner->ensure_kernel_compiled(1);
        GPGKey key("ed25519");
        runner->submit_async(0, std::move(key), 0x65000000u);
        check(runner->slot_busy(0), "plugin runner slot is busy after submit");
        check(!runner->collect_slot(0).has_value(), "plugin runner collects an empty batch");
        check(!runner->slot_busy(0), "plugin runner slot is idle after collect");
    }

    // Removing the plugin directory must restore the pre-test registry (cpu-only in a clean tree,
    // or cpu plus whatever modules sit next to the test binary).
    unsetenv("GPG_FILTER_BACKEND_DIR");
    reload_gpu_backends();
    const std::vector<std::string> after = available_gpu_backends();
    check(after == baseline, "unsetting GPG_FILTER_BACKEND_DIR restores the previous registry");
    check(std::find(after.begin(), after.end(), "fake") == after.end(),
          "the fake plugin is gone after the reload");

    const int cleanup_rc = std::system(("rm -rf '" + dir + "'").c_str());
    check(cleanup_rc == 0, "plugin test directory cleanup succeeds");
}
#endif // !_WIN32

// 11. SSH Base64 SWAR compiler, unified Slang/CUDA/Metal/Vulkan `sha256_vanity_fused`,
// `submit_async_job` multi-GPU runner API, NIST ECDSA (256/384/521), RSA, Ed25519 & OpenSSH certs.
void test_ssh_vanity_and_certificates() {
    std::cout << "[11/11] Testing SSH Base64 SWAR, Slang/GPU runners, ECDSA/RSA/Ed25519 & OpenSSH certs...\n";
    using namespace ssh_vanity;

    // 11a. Parity matrix algorithm normalization
    for (const char *a : {"ssh-ed25519", "ssh-nistp256", "ecdsa-sha2-nistp256",
                          "ssh-nistp384", "ssh-nistp521", "ssh-rsa", "ssh-rsa2048",
                          "rsa-sha2-256", "rsa-sha2-512", "ssh-rsa3072", "ssh-rsa4096",
                          "ssh-cert", "ssh-rsa-cert", "ssh-nistp256-cert",
                          "ssh-nistp384-cert", "ssh-nistp521-cert"}) {
        check(is_ssh_algorithm(a), std::string("is_ssh_algorithm accepts ") + a);
    }
    check(normalize_ssh_algorithm("ecdsa-sha2-nistp256") == "ssh-nistp256",
          "ecdsa-sha2-nistp256 normalizes to ssh-nistp256");
    check(normalize_ssh_algorithm("rsa-sha2-512") == "ssh-rsa2048",
          "rsa-sha2-512 normalizes to ssh-rsa2048");

    // 11b. 6-bit Base64 SWAR difficulty & 43rd-char 4-bit boundary validation
    const auto p_pre = compile_ssh_pattern_spec("SHA256:^Cafe");
    check(!p_pre.can_early_exit_r60, "SSH prefix ^Cafe disables Round-60 early-exit");
    check(p_pre.estimated_difficulty_bits > 23.99 && p_pre.estimated_difficulty_bits < 24.01,
          "SSH ^Cafe difficulty is 24.00 bits");

    const auto p_suf = compile_ssh_pattern_spec("CafeA$");
    check(p_suf.can_early_exit_r60, "SSH suffix CafeA$ enables Round-60 early-exit");
    check(p_suf.estimated_difficulty_bits > 27.99 && p_suf.estimated_difficulty_bits < 28.01,
          "SSH CafeA$ difficulty is 28.00 bits (4x6 + 4 bits)");

    bool bad_tail_threw = false;
    try {
        (void)compile_ssh_pattern_spec("Cafe$"); // 'e' = index 30 (30 & 3 != 0) is unreachable at pos 42
    } catch (const std::runtime_error &) {
        bad_tail_threw = true;
    }
    check(bad_tail_threw, "SSH suffix Cafe$ rejects unreachable 43rd Base64 character 'e'");

    // Equivalence between `matches_cpu(h)`, `matches_last_word_cpu(h[7])`, and `matches_base64()`
    const auto p_mix = compile_ssh_pattern_spec("^[A-Z0-9]{2}|*+/A*|[a-z]{2}8$", false, true);
    for (uint32_t i = 0; i < 1000u; ++i) {
        uint8_t msg[16] = {};
        msg[0] = static_cast<uint8_t>(i & 0xFFu);
        msg[1] = static_cast<uint8_t>((i >> 8) & 0xFFu);
        msg[2] = 0xA5u;
        uint8_t dig[32];
        gcry_md_hash_buffer(GCRY_MD_SHA256, dig, msg, sizeof(msg));
        uint32_t h[8];
        for (int w = 0; w < 8; ++w) {
            h[w] = (static_cast<uint32_t>(dig[w * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(dig[w * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(dig[w * 4 + 2]) << 8) |
                   static_cast<uint32_t>(dig[w * 4 + 3]);
        }
        const std::string b64 = sha256_base64_unpadded(msg, sizeof(msg));
        const bool m_swar = p_mix.matches_cpu(h);
        const bool m_str = p_mix.matches_base64(b64);
        check(m_swar == m_str, "SSH SWAR matches_cpu == matches_base64 across random digests");
        if (m_swar && p_mix.can_early_exit_r60)
            check(p_mix.matches_last_word_cpu(h[7]), "SSH matches_last_word_cpu is necessary");
    }

    // 11c. Verify `build_sha256_search_block(..., true)` & `sha256_eval_precomp_cpu(..., true)`
    // across RSA-2048 (5 blocks), RSA-3072 (7 blocks), and RSA-4096 (9 blocks)
    for (const auto &rsa_spec : std::vector<std::pair<size_t, uint32_t>>{{256u, 5u}, {384u, 7u}, {512u, 9u}}) {
        std::vector<uint8_t> fake_n(rsa_spec.first, 0xABu);
        fake_n[0] |= 0x80u;
        fake_n.back() |= 0x01u;
        const uint32_t e_base = 0x7FFFFFFFu;
        const auto base_blob = build_ssh_rsa_pub_blob(e_base, fake_n);
        const Sha256SearchJob rjob = build_sha256_search_block(base_blob, /*ssh_rsa_mode=*/true);
        check(rjob.n_blocks == rsa_spec.second,
              "ssh-rsa" + std::to_string(rsa_spec.first * 8) + " uses " +
                  std::to_string(rsa_spec.second) + " SHA-256 blocks");
        for (uint32_t off : {0u, 1u, 17u, 1024u, 65535u}) {
            const uint32_t e_val = e_base - 2u * off;
            const auto blob = build_ssh_rsa_pub_blob(e_val, fake_n);
            uint8_t ref[32];
            gcry_md_hash_buffer(GCRY_MD_SHA256, ref, blob.data(), blob.size());
            uint32_t got[8];
            sha256_eval_precomp_cpu(rjob, e_val, got, /*ssh_rsa_mode=*/true);
            bool ok = true;
            for (int w = 0; w < 8; ++w) {
                const uint32_t ew = (static_cast<uint32_t>(ref[w * 4 + 0]) << 24) |
                                    (static_cast<uint32_t>(ref[w * 4 + 1]) << 16) |
                                    (static_cast<uint32_t>(ref[w * 4 + 2]) << 8) |
                                    static_cast<uint32_t>(ref[w * 4 + 3]);
                if (got[w] != ew)
                    ok = false;
            }
            check(ok, "sha256_eval_precomp_cpu(ssh_rsa_mode=true) matches libgcrypt SHA-256");
        }
    }

    // 11d. Slang codegen checks (OpenPGP + ssh-rsa Base64) & graceful slangc fallback
    {
        const CompiledPattern pat_pgp = compile_pattern_spec("deadbeef");
        const std::string slang_sha1 = generate_fused_kernel(GpuBackendKind::Slang, 1u, pat_pgp);
        check(has_substr(slang_sha1, "[shader(\"compute\")]") &&
                  has_substr(slang_sha1, "WaveActiveAllTrue") &&
                  !has_substr(slang_sha1, "sha1_vanity_fused") &&
                  has_substr(slang_sha1, "SV_DispatchThreadID"),
              "Slang SHA-1 kernel emits compute entry point & WaveActiveAllTrue");

        PatternCompileOptions rsa_opts;
        rsa_opts.base64 = true;
        rsa_opts.sha256 = true;
        rsa_opts.ssh_rsa_mode = true;
        const CompiledPattern pat_rsa = compile_pattern_spec("[A-Z]A$", rsa_opts);
        const std::string slang_rsa = generate_fused_kernel(GpuBackendKind::Slang, 5u, pat_rsa);
        check(has_substr(slang_rsa, "[shader(\"compute\")]") &&
                  has_substr(slang_rsa, "base_time - 2u * off") &&
                  has_substr(slang_rsa, "WaveActiveAllTrue"),
              "Slang SHA-256 ssh-rsa kernel emits odd-exponent stepping");

        if (!tool_available("slangc")) {
            std::string log;
            check(compile_slang_to_spirv(slang_rsa, log).empty() && !log.empty(),
                  "compile_slang_to_spirv returns empty + diagnostic when slangc is absent");
            check(compile_slang_to_ptx(slang_rsa, 86, log).empty() && !log.empty(),
                  "compile_slang_to_ptx returns empty + diagnostic when slangc is absent");
        }
    }

#if !defined(_WIN32)
    // 11e. Compile unified `sha256_vanity_fused` (ssh_rsa_mode=true) Vulkan GLSL 4.50 to SPIR-V
    // (subgroup OFF and ON) and execute CUDA dialect on CPU shim against `sha256_eval_precomp_cpu`.
    {
        std::vector<uint8_t> fake_n(256, 0xABu);
        fake_n[0] |= 0x80u;
        fake_n[255] |= 0x01u;
        const uint32_t e_base = 0x7FFFFFFFu;
        const Sha256SearchJob rjob =
            build_sha256_search_block(build_ssh_rsa_pub_blob(e_base, fake_n), true);

        PatternCompileOptions rsa_opts;
        rsa_opts.base64 = true;
        rsa_opts.sha256 = true;
        rsa_opts.ssh_rsa_mode = true;
        const CompiledPattern pat_r60 = compile_pattern_spec("[A-Z]A$", rsa_opts);
        check(pat_r60.can_early_exit_r60 && pat_r60.ssh_rsa_mode,
              "[A-Z]A$ enables Round-60 early-exit in ssh_rsa_mode");

        const bool have_glslang = tool_available("glslangValidator");
        const bool have_spirv_dis = tool_available("spirv-dis");
        for (bool sub : {false, true}) {
            const std::string vk_src =
                generate_fused_kernel(GpuBackendKind::Vulkan, 5u, pat_r60, sub);
            check(has_substr(vk_src, "base_time - 2u * off"),
                  "Vulkan sha256_vanity_fused emits ssh_rsa_mode exponent stepping");
            if (have_glslang) {
                const std::string tag =
                    std::to_string(platform_compat::process_id()) + (sub ? "_ssh_sub" : "_ssh");
                const std::string sp = "/tmp/test_vk_" + tag + ".comp";
                const std::string out_spv = "/tmp/test_vk_" + tag + ".spv";
                {
                    std::ofstream f(sp);
                    f << vk_src;
                }
                const std::string cmd =
                    "glslangValidator -V --target-env vulkan1.1 -S comp " + sp + " -o " +
                    out_spv + " >/dev/null 2>&1";
                check(std::system(cmd.c_str()) == 0,
                      std::string("unified sha256_vanity_fused (ssh_rsa) compiles to SPIR-V (subgroup=") +
                          (sub ? "ON)" : "OFF)"));
                if (have_spirv_dis)
                    check(!has_dynamic_function_access(out_spv, ""),
                          "sha256_vanity_fused (ssh_rsa) SPIR-V has zero dynamic function-array indexing");
                std::remove(sp.c_str());
                std::remove(out_spv.c_str());
            }
        }

        // Execute unified CUDA dialect `sha256_vanity_fused` on CPU shim over 1,024 offsets
        const std::string cuda_src =
            generate_fused_kernel(GpuBackendKind::Cuda, 5u, pat_r60, false);
        std::vector<uint32_t> exp_offs;
        for (uint32_t off = 0; off < 1024u; ++off) {
            uint32_t h[8];
            sha256_eval_precomp_cpu(rjob, e_base - 2u * off, h, true);
            if (pat_r60.matches_cpu(h))
                exp_offs.push_back(off);
        }
        check(!exp_offs.empty(), "sha256_vanity_fused (ssh_rsa) test window has >= 1 expected hit");

        const std::string tag = std::to_string(platform_compat::process_id()) + "_ssh_cuda";
        const std::string cpp_p = "/tmp/test_" + tag + ".cpp";
        const std::string bin_p = "/tmp/test_" + tag + ".bin";
        const std::string job_p = "/tmp/test_" + tag + ".job";
        {
            std::ofstream jf(job_p, std::ios::binary);
            jf.write(reinterpret_cast<const char *>(&rjob), sizeof(rjob));
        }
        {
            std::ofstream f(cpp_p);
            f << R"CPP(
#include <algorithm>
#include <cstdint>
#include <cstdio>
#define CPU_SHIM_MODE
#define __device__
#define __global__
#define __forceinline__ inline
struct Dim3 { unsigned int x; };
static thread_local Dim3 blockIdx{0}, blockDim{1}, threadIdx{0}, gridDim{1};
inline unsigned int lop3_ch(unsigned int b, unsigned int c, unsigned int d) { return d ^ (b & (c ^ d)); }
inline unsigned int lop3_xor3(unsigned int a, unsigned int b, unsigned int c) { return a ^ b ^ c; }
inline unsigned int lop3_maj(unsigned int b, unsigned int c, unsigned int d) { return (b & c) | (b & d) | (c & d); }
inline int __all_sync(unsigned int, int pred) { return pred != 0; }
inline unsigned int atomicAdd(unsigned int *p, unsigned int v) { unsigned int old = *p; *p += v; return old; }
)CPP" << cuda_src << R"CPP(
int main() {
    KernelJobArgs job{};
    std::FILE *fp = std::fopen(")CPP" << job_p << R"CPP(", "rb");
    if (!fp || std::fread(&job, sizeof(job), 1, fp) != 1) return 2;
    std::fclose(fp);
    MatchBuffer out{};
    gridDim.x = 2; blockDim.x = 32;
    for (unsigned int bx = 0; bx < gridDim.x; ++bx) {
        blockIdx.x = bx;
        for (unsigned int tx = 0; tx < blockDim.x; ++tx) {
            threadIdx.x = tx;
            sha256_vanity_fused(job, )CPP" << e_base << R"CPP(u, 1024u, &out);
        }
    }
    std::printf("%u", out.count);
    for (unsigned int i = 0; i < out.count && i < MAX_MATCHES; ++i) std::printf(" %u", out.offsets[i]);
    std::printf("\n");
    return 0;
}
)CPP";
        }
        const char *cxx_env = std::getenv("CXX");
        const std::string cxx = (cxx_env && *cxx_env) ? cxx_env : "c++";
        check(std::system((cxx + " -std=c++17 -O2 -Wall -Wextra -Wno-unknown-pragmas -Werror " +
                           cpp_p + " -o " + bin_p).c_str()) == 0,
              "compile CUDA sha256_vanity_fused (ssh_rsa) on CPU shim");
        FILE *pipe = popen(bin_p.c_str(), "r");
        check(pipe != nullptr, "run CUDA sha256_vanity_fused (ssh_rsa) harness");
        char line[4096] = {};
        check(std::fgets(line, sizeof(line), pipe) != nullptr, "read sha256_vanity_fused output");
        check(pclose(pipe) == 0, "sha256_vanity_fused harness exit 0");
        std::istringstream iss(line);
        uint32_t cnt = 0;
        iss >> cnt;
        std::vector<uint32_t> got;
        uint32_t v = 0;
        while (iss >> v)
            got.push_back(v);
        std::sort(got.begin(), got.end());
        check(cnt == exp_offs.size() && got == exp_offs,
              "CUDA sha256_vanity_fused (ssh_rsa) matches exact CPU reference offsets");
        std::remove(cpp_p.c_str());
        std::remove(bin_p.c_str());
        std::remove(job_p.c_str());
    }
#endif

    // 11f. Test `GpuDeviceRunner::submit_async_job` + `collect_job_slot` with `prepare_raw_sha256_job`
    {
        std::vector<uint8_t> fake_n(256, 0xCDu);
        fake_n[0] |= 0x80u;
        fake_n[255] |= 0x01u;
        const uint32_t e_base = 0x7FFFFFFFu;
        const auto blob = build_ssh_rsa_pub_blob(e_base, fake_n);

        PatternCompileOptions rsa_opts;
        rsa_opts.base64 = true;
        rsa_opts.sha256 = true;
        rsa_opts.ssh_rsa_mode = true;
        const CompiledPattern pat_rsa = compile_pattern_spec("[A-Z]A$", rsa_opts);

        std::vector<uint32_t> exp_offs;
        const Sha256SearchJob rjob = build_sha256_search_block(blob, true);
        for (uint32_t off = 0; off < 1024u; ++off) {
            uint32_t h[8];
            sha256_eval_precomp_cpu(rjob, e_base - 2u * off, h, true);
            if (pat_rsa.matches_cpu(h))
                exp_offs.push_back(off);
        }
        check(!exp_offs.empty(), "submit_async_job test window has >= 1 hit");

        for (const auto &bname : available_gpu_backends()) {
            if (list_gpu_devices(bname).empty())
                continue;
            auto runner = create_gpu_runner(bname, 0, 1024u, 64u, pat_rsa);
            runner->ensure_kernel_compiled(5u);
            auto job = prepare_raw_sha256_job(blob, pat_rsa, e_base, 1024u);
            runner->submit_async_job(0, std::move(job));
            auto res = runner->collect_job_slot(0);
            check(res.has_value() && res->tested_count == 1024u,
                  bname + " submit_async_job tested_count == 1024");
            auto got_offs = res->matched_offsets;
            std::sort(got_offs.begin(), got_offs.end());
            check(got_offs == exp_offs,
                  bname + " submit_async_job matched offsets equal CPU reference");
            std::cout << "      [OK] submit_async_job verified on backend '" << bname
                      << "' (" << got_offs.size() << " hits)\n";
        }
    }

    // 11g. End-to-end key & OpenSSH certificate generation + native `ssh-keygen` verification
    const auto easy_ed = compile_ssh_pattern_spec("^AB");      // 12 bits (~4096 keys)
    const auto easy_rsa = compile_ssh_pattern_spec("^CD");     // 12 bits (~4096 exponents)
    const auto easy_cert = compile_ssh_pattern_spec("^EF");    // 12 bits (~4096 candidates)
    const auto easy_ec = compile_ssh_pattern_spec("^A");       // 6 bits (~64 points, fast Montgomery test)

    const auto ed_mat = search_ssh_ed25519_vanity(easy_ed, 4, "test-ed");
    check(ed_mat.fingerprint.rfind("SHA256:AB", 0) == 0, "ssh-ed25519 matches ^AB");

    const auto p256_mat = search_ssh_ecdsa_vanity(easy_ec, 256, 2, "test-p256");
    check(p256_mat.fingerprint.rfind("SHA256:A", 0) == 0, "ssh-nistp256 matches ^A");

    const auto p384_mat = search_ssh_ecdsa_vanity(easy_ec, 384, 2, "test-p384");
    check(p384_mat.fingerprint.rfind("SHA256:A", 0) == 0, "ssh-nistp384 matches ^A");

    const auto p521_mat = search_ssh_ecdsa_vanity(easy_ec, 521, 2, "test-p521");
    check(p521_mat.fingerprint.rfind("SHA256:A", 0) == 0, "ssh-nistp521 matches ^A");

    const auto rsa_mat = search_ssh_rsa_vanity(easy_rsa, 2048, 4, "test-rsa", nullptr, "auto", "0", 256u);
    check(rsa_mat.fingerprint.rfind("SHA256:CD", 0) == 0, "ssh-rsa2048 matches ^CD (auto backend)");

    // Mode 1: Fresh user key + OpenSSH certificate (`ssh-keygen -lf` displays `SHA256:EF...`)
    const auto cert_mat = search_ssh_cert_vanity(easy_cert, 4, "alice,ops", "test-cert", false);
    check(cert_mat.fingerprint.rfind("SHA256:EF", 0) == 0 &&
              cert_mat.openssh_key_fpr == cert_mat.fingerprint,
          "ssh-cert fresh-key mode matches ^EF on OpenSSH key fingerprint");

    // Mode 2: Fixed existing user `.pub` key -> precomputed-nonce Montgomery ECDSA P-256 search
    const auto fixed_cert_mat = search_ssh_cert_vanity(
        easy_cert, 4, "bob", "fixed-cert", false, ed_mat.public_key_line, cert_mat.ca_private_key_pem);
    check(fixed_cert_mat.cert_blob_fpr.rfind("SHA256:EF", 0) == 0 &&
              fixed_cert_mat.openssh_key_fpr == ed_mat.fingerprint,
          "ssh-cert fixed-pubkey mode matches ^EF on raw cert blob while preserving user key");

    // Mode 3: Fixed existing user `.pub` key + Ed25519 CA (`--ssh-ca` Ed25519)
    const auto ed_ca_cert_mat = search_ssh_cert_vanity(
        easy_ec, 2, "carol", "ed-ca-cert", false, ed_mat.public_key_line, ed_mat.private_key_pem);
    check(ed_ca_cert_mat.cert_blob_fpr.rfind("SHA256:A", 0) == 0 &&
              ed_ca_cert_mat.openssh_key_fpr == ed_mat.fingerprint,
          "ssh-cert Ed25519 CA mode matches ^A on raw cert blob");

#if !defined(_WIN32)
    if (tool_available("ssh-keygen")) {
        const std::string dir =
            "/tmp/test_ssh_e2e_" + std::to_string(platform_compat::process_id());
        check(std::system(("mkdir -p '" + dir + "' && chmod 700 '" + dir + "'").c_str()) == 0,
              "create temp ssh-keygen verification dir");
        auto write_f = [&](const std::string &p, const std::string &s) {
            std::ofstream f(p, std::ios::binary);
            f << s;
            f.close();
            check(std::system(("chmod 600 '" + p + "'").c_str()) == 0,
                  "chmod 600 temp ssh test file");
        };
        write_f(dir + "/id_ed", ed_mat.private_key_pem);
        write_f(dir + "/id_ed.pub", ed_mat.public_key_line);
        write_f(dir + "/id_p256", p256_mat.private_key_pem);
        write_f(dir + "/id_p256.pub", p256_mat.public_key_line);
        write_f(dir + "/id_p384", p384_mat.private_key_pem);
        write_f(dir + "/id_p384.pub", p384_mat.public_key_line);
        write_f(dir + "/id_p521", p521_mat.private_key_pem);
        write_f(dir + "/id_p521.pub", p521_mat.public_key_line);
        write_f(dir + "/id_rsa", rsa_mat.private_key_pem);
        write_f(dir + "/id_rsa.pub", rsa_mat.public_key_line);
        write_f(dir + "/id_cert.pub", cert_mat.cert_line);
        write_f(dir + "/id_fixed_cert.pub", fixed_cert_mat.cert_line);
        write_f(dir + "/id_ed_ca_cert.pub", ed_ca_cert_mat.cert_line);

        auto run_capture = [](const std::string &cmd) {
            std::string out;
            FILE *p = popen(cmd.c_str(), "r");
            if (!p)
                return out;
            char buf[512];
            while (std::fgets(buf, sizeof(buf), p))
                out += buf;
            pclose(p);
            return out;
        };

        check(has_substr(run_capture("ssh-keygen -lf '" + dir + "/id_ed.pub'"), ed_mat.fingerprint),
              "ssh-keygen -lf agrees with ssh-ed25519 vanity fingerprint");
        check(has_substr(run_capture("ssh-keygen -lf '" + dir + "/id_p256.pub'"), p256_mat.fingerprint),
              "ssh-keygen -lf agrees with ssh-nistp256 vanity fingerprint");
        check(has_substr(run_capture("ssh-keygen -lf '" + dir + "/id_p384.pub'"), p384_mat.fingerprint),
              "ssh-keygen -lf agrees with ssh-nistp384 vanity fingerprint");
        check(has_substr(run_capture("ssh-keygen -lf '" + dir + "/id_p521.pub'"), p521_mat.fingerprint),
              "ssh-keygen -lf agrees with ssh-nistp521 vanity fingerprint");
        check(has_substr(run_capture("ssh-keygen -lf '" + dir + "/id_rsa.pub'"), rsa_mat.fingerprint),
              "ssh-keygen -lf agrees with ssh-rsa2048 vanity fingerprint");
        check(has_substr(run_capture("ssh-keygen -lf '" + dir + "/id_cert.pub'"), cert_mat.fingerprint),
              "ssh-keygen -lf agrees with ssh-cert vanity fingerprint");
        const std::string cert_inspect = run_capture("ssh-keygen -Lf '" + dir + "/id_cert.pub'");
        check(has_substr(cert_inspect, cert_mat.fingerprint) &&
                  has_substr(cert_inspect, "alice") && has_substr(cert_inspect, "ops"),
              "ssh-keygen -Lf validates ssh-ed25519-cert-v01@openssh.com structure & principals");
        const std::string fixed_inspect =
            run_capture("ssh-keygen -Lf '" + dir + "/id_fixed_cert.pub'");
        check(has_substr(fixed_inspect, ed_mat.fingerprint) && has_substr(fixed_inspect, "bob"),
              "ssh-keygen -Lf validates fixed-pubkey Montgomery-signed OpenSSH certificate");
        const std::string ed_ca_inspect =
            run_capture("ssh-keygen -Lf '" + dir + "/id_ed_ca_cert.pub'");
        check(has_substr(ed_ca_inspect, ed_mat.fingerprint) &&
                  has_substr(ed_ca_inspect, "carol") &&
                  has_substr(ed_ca_inspect, "ED25519"),
              "ssh-keygen -Lf validates Ed25519-CA-signed OpenSSH certificate");
        for (const char *stem : {"id_ed", "id_p256", "id_p384", "id_p521", "id_rsa"}) {
            check(std::system((std::string("ssh-keygen -y -f '") + dir + "/" + stem +
                               "' | diff -q - '" + dir + "/" + stem + ".pub' >/dev/null").c_str()) == 0,
                  std::string("ssh-keygen -y derives identical .pub for ") + stem);
        }

        const int rm_rc = std::system(("rm -rf '" + dir + "'").c_str());
        (void)rm_rc;
        std::cout << "      [OK] ssh-keygen -lf / -Lf / -y verified Ed25519, NIST P-256/384/521, RSA & OpenSSH certs\n";
    }
#endif
}

} // namespace

int main() {
    gcry_check_version(GCRYPT_VERSION);
    gcry_control(GCRYCTL_DISABLE_SECMEM, 0);
    gcry_control(GCRYCTL_INITIALIZATION_FINISHED, 0);

    test_rfc_25519_vectors();
    test_gpg_packets();
    test_sha1_precomp_equivalence();
    test_sha256_multiblock_builder();
    test_pattern_dsl_and_errors();
#if !defined(_WIN32)
    test_generated_cuda_kernel_on_cpu();
    test_generated_metal_kernel_on_cpu();
#endif
    test_cpu_device_runner();
    test_worker_shutdown_stress();
#if !defined(_WIN32)
    test_generated_vulkan_kernel_on_cpu();
    test_sha256_multiblock_vulkan_kernel_on_cpu();
    test_backend_plugin_hotload();
#else
    std::cout << "[5-6,9-10/11] Skipped generated-kernel and plugin hot-load harnesses: "
                 "they require a POSIX C++ toolchain.\n";
#endif
    test_ssh_vanity_and_certificates();

    std::cout << "\nALL TESTS PASSED (" << g_pass << " assertions verified)!\n";
    return 0;
}
