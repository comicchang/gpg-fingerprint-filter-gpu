#include "pattern_compiler.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>

#include "platform_compat.hpp"

const char *gpu_backend_name(GpuBackendKind backend) {
    switch (backend) {
    case GpuBackendKind::Metal:
        return "metal";
    case GpuBackendKind::Vulkan:
        return "vulkan";
    case GpuBackendKind::Slang:
        return "slang";
    case GpuBackendKind::Cuda:
        break;
    }
    return "cuda";
}

GpuBackendKind gpu_backend_from_name(const std::string &name) {
    std::string lo;
    lo.reserve(name.size());
    for (char c : name)
        lo.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    if (lo == "cuda")
        return GpuBackendKind::Cuda;
    if (lo == "metal")
        return GpuBackendKind::Metal;
    if (lo == "vulkan" || lo == "vk")
        return GpuBackendKind::Vulkan;
    if (lo == "slang")
        return GpuBackendKind::Slang;
    throw std::runtime_error("unknown GPU backend '" + name +
                             "' (expected cuda, metal, vulkan/vk, or slang)");
}

namespace {

struct Atom {
    uint16_t allowed = 0xFFFF; // bitmask for 0..15
    int var_id = -1;           // >= 0 for backreference variable, -1 for anonymous/literal
    int step_delta = 0;        // +1 / -1 if constrained relative to previous atom (for @asc/@desc)
};

// Recursively parses a sequence of tokens until `end_char` ('\0' or ')').
class SeqParser {
public:
    SeqParser(const std::string &s, std::map<char, int> &var_map, int &next_var, int max_nibbles)
        : s_(s), max_nibbles_(max_nibbles), var_map_(var_map), next_var_(next_var) {}

    std::vector<Atom> parse_all() {
        auto atoms = parse_until('\0');
        if (pos_ != s_.size())
            throw std::runtime_error("unexpected trailing character in pattern: " + s_);
        return atoms;
    }

private:
    const std::string &s_;
    size_t pos_ = 0;
    const int max_nibbles_;
    std::map<char, int> &var_map_;
    int &next_var_;

    static int hex_val(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    }

    uint16_t parse_char_class() {
        // current char is '['
        pos_++;
        bool negate = false;
        if (pos_ < s_.size() && s_[pos_] == '^') {
            negate = true;
            pos_++;
        }
        uint16_t mask = 0;
        bool any = false;
        while (pos_ < s_.size() && s_[pos_] != ']') {
            int v1 = hex_val(s_[pos_]);
            if (v1 < 0)
                throw std::runtime_error(std::string("invalid hex char in [...] class: ") + s_[pos_]);
            pos_++;
            any = true;
            if (pos_ + 1 < s_.size() && s_[pos_] == '-' && s_[pos_ + 1] != ']') {
                pos_++;
                int v2 = hex_val(s_[pos_]);
                if (v2 < 0 || v2 < v1)
                    throw std::runtime_error("invalid range in [...] class");
                pos_++;
                for (int d = v1; d <= v2; d++)
                    mask |= static_cast<uint16_t>(1u << d);
            } else {
                mask |= static_cast<uint16_t>(1u << v1);
            }
        }
        if (pos_ >= s_.size() || s_[pos_] != ']' || !any)
            throw std::runtime_error("unterminated or empty [...] character class");
        pos_++;
        if (negate)
            mask = static_cast<uint16_t>((~mask) & 0xFFFFu);
        if (mask == 0)
            throw std::runtime_error("empty character class matches nothing");
        return mask;
    }

    std::vector<Atom> parse_macro() {
        // current char is '@'
        pos_++;
        size_t name_start = pos_;
        while (pos_ < s_.size() && std::isalpha(static_cast<unsigned char>(s_[pos_])))
            pos_++;
        std::string name = s_.substr(name_start, pos_ - name_start);
        for (char &c : name) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

        if (pos_ >= s_.size() || s_[pos_] != '(')
            throw std::runtime_error("expected '(' after @" + name);
        pos_++;
        size_t num_start = pos_;
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_])))
            pos_++;
        if (num_start == pos_ || pos_ >= s_.size() || s_[pos_] != ')')
            throw std::runtime_error("expected positive integer in @" + name + "(N)");
        unsigned long n = 0;
        try {
            n = std::stoul(s_.substr(num_start, pos_ - num_start));
        } catch (const std::out_of_range &) {
            throw std::runtime_error("number out of range in @" + name + "(N)");
        }
        pos_++;

        std::vector<Atom> out;
        if (name == "asc" || name == "desc") {
            if (n < 2 || n > 16)
                throw std::runtime_error("@" + name + "(N) requires 2 <= N <= 16");
            int delta = (name == "asc") ? +1 : -1;
            for (unsigned long i = 0; i < n; i++) {
                Atom a;
                a.allowed = 0xFFFFu;
                a.var_id = -1;
                a.step_delta = (i == 0) ? 0 : delta;
                out.push_back(a);
            }
        } else if (name == "pal") {
            if (n < 2 || n > static_cast<unsigned long>(max_nibbles_))
                throw std::runtime_error("@pal(N) requires 2 <= N <= " + std::to_string(max_nibbles_));
            size_t half = n / 2;
            std::vector<int> ids(half);
            for (size_t i = 0; i < half; i++)
                ids[i] = next_var_++;
            out.resize(n);
            for (size_t i = 0; i < half; i++) {
                out[i].var_id = ids[i];
                out[n - 1 - i].var_id = ids[i];
            }
            if (n % 2 == 1) {
                out[half].var_id = -1; // middle nibble is free wildcard
            }
        } else {
            throw std::runtime_error("unknown pattern macro: @" + name);
        }
        return out;
    }

    unsigned long parse_repeat() {
        // current char is '{'
        pos_++;
        size_t num_start = pos_;
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_])))
            pos_++;
        if (num_start == pos_ || pos_ >= s_.size() || s_[pos_] != '}')
            throw std::runtime_error("invalid {N} repetition syntax");
        unsigned long n = 0;
        try {
            n = std::stoul(s_.substr(num_start, pos_ - num_start));
        } catch (const std::out_of_range &) {
            throw std::runtime_error("repetition count {N} out of range");
        }
        pos_++;
        if (n == 0 || n > static_cast<unsigned long>(max_nibbles_))
            throw std::runtime_error("repetition count {N} must be in 1.." + std::to_string(max_nibbles_));
        return n;
    }

    std::vector<Atom> parse_until(char end_char) {
        std::vector<Atom> out;
        while (pos_ < s_.size() && s_[pos_] != end_char) {
            std::vector<Atom> chunk;
            char c = s_[pos_];
            if (c == '(') {
                pos_++;
                chunk = parse_until(')');
                if (pos_ >= s_.size() || s_[pos_] != ')')
                    throw std::runtime_error("unmatched '(' in pattern");
                pos_++;
                if (chunk.empty())
                    throw std::runtime_error("empty group '()' in pattern");
            } else if (c == ')') {
                throw std::runtime_error("unmatched ')' in pattern");
            } else if (c == '{') {
                throw std::runtime_error("unexpected '{' without preceding atom or group");
            } else if (c == '[') {
                Atom a;
                a.allowed = parse_char_class();
                chunk.push_back(a);
            } else if (c == '@') {
                chunk = parse_macro();
            } else if (c == '.' || c == '?') {
                pos_++;
                chunk.push_back(Atom{0xFFFFu, -1, 0});
            } else {
                int hv = hex_val(c);
                if (hv >= 0) {
                    pos_++;
                    chunk.push_back(Atom{static_cast<uint16_t>(1u << hv), -1, 0});
                } else if (std::isalpha(static_cast<unsigned char>(c))) {
                    char sym = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
                    pos_++;
                    auto it = var_map_.find(sym);
                    int vid;
                    if (it == var_map_.end()) {
                        vid = next_var_++;
                        var_map_[sym] = vid;
                    } else {
                        vid = it->second;
                    }
                    chunk.push_back(Atom{0xFFFFu, vid, 0});
                } else {
                    throw std::runtime_error(std::string("invalid character in pattern: '") + c + "'");
                }
            }

            unsigned long rep = 1;
            if (pos_ < s_.size() && s_[pos_] == '{')
                rep = parse_repeat();

            if (out.size() + chunk.size() * rep > static_cast<size_t>(max_nibbles_))
                throw std::runtime_error("pattern expands beyond " + std::to_string(max_nibbles_) +
                                         " hex digits");

            for (unsigned long r = 0; r < rep; r++) {
                for (const auto &a : chunk)
                    out.push_back(a);
            }
        }
        return out;
    }
};

// Places atoms onto a PatternClause covering the active fingerprint width (40 or 64 nibbles).
static PatternClause build_clause_from_placements(
        const std::vector<std::pair<int, Atom>> &placements,
        bool distinct_vars,
        const std::set<int> &user_var_ids,
        int n_nibbles) {
    PatternClause cl;
    cl.allowed.fill(0xFFFFu);
    cl.var_id.fill(-1);

    for (const auto &kv : placements) {
        int pos = kv.first;
        const Atom &a = kv.second;
        if (pos < 0 || pos >= n_nibbles)
            throw std::runtime_error("pattern position out of 0.." + std::to_string(n_nibbles - 1) +
                                     " range");
        cl.allowed[pos] &= a.allowed;
        if (cl.allowed[pos] == 0)
            throw std::runtime_error("contradictory constraints in pattern");
        if (a.var_id >= 0) {
            if (cl.var_id[pos] >= 0 && cl.var_id[pos] != a.var_id)
                throw std::runtime_error("conflicting variables at same position");
            cl.var_id[pos] = a.var_id;
        }
        if (a.step_delta != 0) {
            cl.steps.push_back({pos - 1, a.step_delta});
        }
    }

    // Tighten allowed masks for step runs (asc/desc) and propagate across same var_id
    std::map<int, std::vector<int>> var_positions;
    for (int i = 0; i < n_nibbles; i++) {
        if (cl.var_id[i] >= 0)
            var_positions[cl.var_id[i]].push_back(i);
    }
    for (auto &kv : var_positions) {
        uint16_t common = 0xFFFFu;
        for (int p : kv.second) common &= cl.allowed[p];
        if (common == 0)
            throw std::runtime_error("contradictory variable constraints in pattern");
        for (int p : kv.second) cl.allowed[p] = common;
    }

    if (distinct_vars) {
        // Only apply distinct-vars among user-named variables (g..z), not internal @pal variables
        std::vector<int> reps;
        for (const auto &kv : var_positions) {
            if (user_var_ids.count(kv.first))
                reps.push_back(kv.second.back()); // prefer highest position (closest to h4)
        }
        for (size_t i = 0; i < reps.size(); i++) {
            for (size_t j = i + 1; j < reps.size(); j++)
                cl.neq_pairs.emplace_back(reps[i], reps[j]);
        }
    }

    // Compute touched_words bitmask
    uint8_t tw = 0;
    for (int i = 0; i < n_nibbles; i++) {
        if (cl.allowed[i] != 0xFFFFu)
            tw |= static_cast<uint8_t>(1u << (i / 8));
    }
    for (const auto &kv : var_positions) {
        if (kv.second.size() > 1) {
            for (int p : kv.second)
                tw |= static_cast<uint8_t>(1u << (p / 8));
        }
    }
    for (const auto &st : cl.steps) {
        tw |= static_cast<uint8_t>(1u << (st.pos / 8));
        tw |= static_cast<uint8_t>(1u << ((st.pos + 1) / 8));
    }
    for (const auto &nq : cl.neq_pairs) {
        tw |= static_cast<uint8_t>(1u << (nq.first / 8));
        tw |= static_cast<uint8_t>(1u << (nq.second / 8));
    }
    cl.touched_words = tw;

    return cl;
}

static std::string hex32(uint32_t v) {
    std::ostringstream oss;
    oss << "0x" << std::uppercase << std::hex << std::setw(8) << std::setfill('0') << v << "u";
    return oss.str();
}

static std::string nibble_expr(int pos) {
    int w = pos / 8;
    int shift = (7 - (pos % 8)) * 4;
    std::ostringstream oss;
    if (shift == 0)
        oss << "(h" << w << " & 0xFu)";
    else
        oss << "((h" << w << " >> " << shift << ") & 0xFu)";
    return oss.str();
}

struct GuardSummary {
    uint32_t lit_mask = 0;
    uint32_t lit_val = 0;
    uint32_t swar_09_m8 = 0;
    uint32_t swar_af_m8 = 0;
    std::array<uint32_t, 8> same_eq{}; // index d in 1..7 -> mask for ((h ^ (h >> 4*d)) & mask) == 0
    std::set<std::string> extra_terms; // custom classes, steps, neq_pairs, b64 class checks
};

// Returns true iff every 32-bit guard word satisfying `a` is mathematically guaranteed to satisfy `b`.
static bool guard_implies(const GuardSummary &a, const GuardSummary &b) {
    if ((a.lit_mask & b.lit_mask) != b.lit_mask)
        return false;
    if ((a.lit_val & b.lit_mask) != b.lit_val)
        return false;
    if ((a.swar_09_m8 & b.swar_09_m8) != b.swar_09_m8)
        return false;
    if ((a.swar_af_m8 & b.swar_af_m8) != b.swar_af_m8)
        return false;
    for (int d = 1; d < 8; d++) {
        if ((a.same_eq[d] & b.same_eq[d]) != b.same_eq[d])
            return false;
    }
    for (const auto &t : b.extra_terms) {
        if (a.extra_terms.find(t) == a.extra_terms.end())
            return false;
    }
    return true;
}

struct ClauseCode {
    std::string h4_pred;   // Necessary condition using ONLY the last word ("true" if unconstrained)
    std::string rest_pred; // Remaining conditions (may use all words; "true" if h4_pred is complete)
    GuardSummary guard;    // Structured guard terms used for exact subsumption pruning in check_h4/h7
};

// Compiles a single PatternClause into optimal SWAR 32-bit bitwise C/CUDA predicates,
// split into a last-word-only fast guard (h4 for SHA-1 Round 75 early-exit) and remaining checks.
static ClauseCode emit_clause_swar(const PatternClause &cl, int n_words) {
    const int guard_w = n_words - 1;
    std::vector<std::string> h4_terms;
    std::vector<std::string> rest_terms;
    GuardSummary guard;

    auto add_term = [&](bool only_guard, const std::string &expr) {
        if (only_guard)
            h4_terms.push_back(expr);
        else
            rest_terms.push_back(expr);
    };

    // 1. Per-word literals + [0-9] + [a-f] SWAR + arbitrary character classes
    for (int w = 0; w < n_words; w++) {
        uint32_t lit_mask = 0, lit_val = 0;
        uint32_t swar_09_m8 = 0, swar_af_m8 = 0;
        std::vector<std::pair<int, uint16_t>> custom_classes;

        for (int j = 0; j < 8; j++) {
            int pos = w * 8 + j;
            uint16_t m = cl.allowed[pos];
            if (m == 0xFFFFu) continue;
            int shift = (7 - j) * 4;
            if ((m & (m - 1)) == 0) {
                // Single literal hex digit
                unsigned int digit = 0;
                while (((m >> digit) & 1u) == 0) digit++;
                lit_mask |= (0xFu << shift);
                lit_val |= (digit << shift);
            } else if (m == 0x03FFu) {
                // [0-9]
                swar_09_m8 |= (0x8u << shift);
            } else if (m == 0xFC00u) {
                // [a-f]
                swar_af_m8 |= (0x8u << shift);
            } else {
                custom_classes.emplace_back(pos, m);
            }
        }

        const bool is_guard = (w == guard_w);
        const std::string hw = "h" + std::to_string(w);
        if (lit_mask != 0) {
            if (lit_mask == 0xFFFFFFFFu)
                add_term(is_guard, "(" + hw + " == " + hex32(lit_val) + ")");
            else
                add_term(is_guard, "((" + hw + " & " + hex32(lit_mask) + ") == " + hex32(lit_val) + ")");
            if (is_guard) {
                guard.lit_mask = lit_mask;
                guard.lit_val = lit_val & lit_mask;
            }
        }
        if (swar_09_m8 != 0) {
            add_term(is_guard, "((" + hw + " & ((" + hw + " << 1) | (" + hw + " << 2)) & " +
                                hex32(swar_09_m8) + ") == 0u)");
            if (is_guard)
                guard.swar_09_m8 = swar_09_m8;
        }
        if (swar_af_m8 != 0) {
            add_term(is_guard, "((" + hw + " & ((" + hw + " << 1) | (" + hw + " << 2)) & " +
                                hex32(swar_af_m8) + ") == " + hex32(swar_af_m8) + ")");
            if (is_guard)
                guard.swar_af_m8 = swar_af_m8;
        }
        for (const auto &cc : custom_classes) {
            std::ostringstream oss;
            oss << "((" << hex32(cc.second) << " >> " << nibble_expr(cc.first) << ") & 1u)";
            add_term(is_guard, oss.str());
            if (is_guard)
                guard.extra_terms.insert(oss.str());
        }
    }

    // 2. Backreference variable equalities:
    //    Partition occurrences by word first so all guard-word-internal equalities stay in h4_terms!
    //    Merge all same-word edges with the same nibble shift delta `d` into a single SWAR mask!
    std::map<int, std::vector<int>> var_pos;
    for (int i = 0; i < n_words * 8; i++) {
        if (cl.var_id[i] >= 0)
            var_pos[cl.var_id[i]].push_back(i);
    }

    // same_word_masks[w][delta] -> bitmask at lower-significance nibble p2 (where p1 = p2 - delta)
    std::map<std::pair<int, int>, uint32_t> same_word_masks;
    // cross_word_masks[{w1, w2, shift_nibbles}] -> bitmask in w2 where nib(w2, j2) == nib(w1, j2 - shift)
    struct CrossKey {
        int w1, w2, shift;
        bool operator<(const CrossKey &o) const {
            if (w1 != o.w1) return w1 < o.w1;
            if (w2 != o.w2) return w2 < o.w2;
            return shift < o.shift;
        }
    };
    std::map<CrossKey, uint32_t> cross_word_masks;

    for (const auto &kv : var_pos) {
        const auto &ps = kv.second;
        if (ps.size() < 2) continue;

        // Bucket positions by word
        std::array<std::vector<int>, 8> by_word;
        for (int p : ps) by_word[p / 8].push_back(p);

        // Within each word, chain consecutive occurrences (automatically captures runs & periods!)
        std::vector<int> word_reps;
        for (int w = 0; w < n_words; w++) {
            auto &wp = by_word[w];
            if (wp.empty()) continue;
            for (size_t k = 1; k < wp.size(); k++) {
                int p1 = wp[k - 1];
                int p2 = wp[k];
                int d = p2 - p1; // 1..7
                // p1 is higher nibble in word w, p2 is lower nibble: (h >> 4*d) aligns p1 onto p2!
                int shift_bits = (7 - (p2 % 8)) * 4;
                same_word_masks[{w, d}] |= (0xFu << shift_bits);
            }
            // Pick one representative per word (prefer matching nibble offset with another word if possible)
            word_reps.push_back(wp.front());
        }

        // Connect across distinct words: try to align representatives with equal nibble-in-word offset
        // so patterns like (wxyz){4} or xxxxyyyyxxxxyyyy collapse to `h3 == h4`!
        int anchor_word = -1;
        for (int w = guard_w; w >= 0; w--) {
            if (!by_word[w].empty()) { anchor_word = w; break; }
        }
        for (int w = 0; w < n_words; w++) {
            if (w == anchor_word || by_word[w].empty()) continue;
            int best_p1 = by_word[w].front();
            int best_p2 = by_word[anchor_word].front();
            int best_abs = 99;
            for (int a : by_word[w]) {
                for (int b : by_word[anchor_word]) {
                    int diff = std::abs((b % 8) - (a % 8));
                    if (diff < best_abs) {
                        best_abs = diff;
                        best_p1 = a;
                        best_p2 = b;
                    }
                }
            }
            int j1 = best_p1 % 8;
            int j2 = best_p2 % 8;
            int shift = j2 - j1; // positive => shift h[w] right by 4*shift to align onto j2 in anchor_word
            int mask_shift = (7 - j2) * 4;
            cross_word_masks[{w, anchor_word, shift}] |= (0xFu << mask_shift);
        }
    }

    for (const auto &kv : same_word_masks) {
        int w = kv.first.first;
        int d = kv.first.second;
        uint32_t mask = kv.second;
        std::string hw = "h" + std::to_string(w);
        std::ostringstream oss;
        oss << "(((" << hw << " ^ (" << hw << " >> " << (d * 4) << ")) & " << hex32(mask) << ") == 0u)";
        add_term(w == guard_w, oss.str());
        if (w == guard_w && d >= 1 && d < 8)
            guard.same_eq[d] |= mask;
    }

    for (const auto &kv : cross_word_masks) {
        int w1 = kv.first.w1;
        int w2 = kv.first.w2;
        int sh = kv.first.shift;
        uint32_t mask = kv.second;
        std::string hw1 = "h" + std::to_string(w1);
        std::string hw2 = "h" + std::to_string(w2);
        std::string aligned1 = hw1;
        if (sh > 0)
            aligned1 = "(" + hw1 + " >> " + std::to_string(sh * 4) + ")";
        else if (sh < 0)
            aligned1 = "(" + hw1 + " << " + std::to_string((-sh) * 4) + ")";

        std::ostringstream oss;
        if (mask == 0xFFFFFFFFu && sh == 0)
            oss << "(" << hw1 << " == " << hw2 << ")";
        else
            oss << "(((" << aligned1 << " ^ " << hw2 << ") & " << hex32(mask) << ") == 0u)";
        add_term(false, oss.str());
    }

    // 3. Step constraints (@asc / @desc):
    //    Group contiguous runs inside a single word into 3-instruction SWAR checks!
    std::vector<bool> step_used(cl.steps.size(), false);
    for (size_t i = 0; i < cl.steps.size(); i++) {
        if (step_used[i]) continue;
        // Extend contiguous same-word same-delta run
        int delta = cl.steps[i].delta;
        int start = cl.steps[i].pos;
        int end = start + 1;
        step_used[i] = true;
        int w = start / 8;

        if ((end / 8) == w) {
            while (true) {
                bool extended = false;
                for (size_t j = 0; j < cl.steps.size(); j++) {
                    if (!step_used[j] && cl.steps[j].delta == delta &&
                        cl.steps[j].pos == end && ((end + 1) / 8) == w) {
                        step_used[j] = true;
                        end++;
                        extended = true;
                        break;
                    }
                }
                if (!extended) break;
            }
            int run_len = end - start + 1; // nibbles start..end in word w
            // Build mask covering nibbles start+1 .. end (each checked against previous nibble)
            uint32_t step_mask = 0;
            uint32_t ones_mask = 0;
            for (int p = start + 1; p <= end; p++) {
                int sh = (7 - (p % 8)) * 4;
                step_mask |= (0xFu << sh);
                ones_mask |= (0x1u << sh);
            }
            std::string hw = "h" + std::to_string(w);
            std::ostringstream oss;
            if (delta == +1) {
                // Each nibble p in start..end-1 must satisfy nib(p) + 1 == nib(p + 1) with
                // nib(start) <= 16 - run_len. A single packed addition across adjacent nibbles
                // would allow carry aliasing (e.g. (0xD, 0xF, 0x0): (0xD, 0xF) + (0x1, 0x1) =
                // (0xF, 0x0) via carry from 0xF + 1). Splitting active nibbles into even/odd
                // masks (0x0F0F0F0F and 0xF0F0F0F0) leaves a 4-bit zero guard above every active
                // lane so carries never cross into another active nibble.
                uint32_t m_even = step_mask & 0x0F0F0F0Fu;
                uint32_t m_odd  = step_mask & 0xF0F0F0F0u;
                uint32_t o_even = ones_mask & 0x0F0F0F0Fu;
                uint32_t o_odd  = ones_mask & 0xF0F0F0F0u;
                oss << "(" << nibble_expr(start) << " <= " << (16 - run_len) << "u";
                if (m_even)
                    oss << " && ((((" << hw << " >> 4) & " << hex32(m_even) << ") + " << hex32(o_even)
                        << ") == (" << hw << " & " << hex32(m_even) << "))";
                if (m_odd)
                    oss << " && ((((" << hw << " >> 4) & " << hex32(m_odd) << ") + " << hex32(o_odd)
                        << ") == (" << hw << " & " << hex32(m_odd) << "))";
                oss << ")";
            } else {
                // Descending: nib(p+1) + 1 == nib(p), split into even/odd zero-gap masks (100% carry-free!)
                uint32_t m_even = step_mask & 0x0F0F0F0Fu;
                uint32_t m_odd  = step_mask & 0xF0F0F0F0u;
                uint32_t o_even = ones_mask & 0x0F0F0F0Fu;
                uint32_t o_odd  = ones_mask & 0xF0F0F0F0u;
                oss << "(" << nibble_expr(start) << " >= " << (run_len - 1) << "u";
                if (m_even)
                    oss << " && (((" << hw << " & " << hex32(m_even) << ") + " << hex32(o_even)
                        << ") == ((" << hw << " >> 4) & " << hex32(m_even) << "))";
                if (m_odd)
                    oss << " && (((" << hw << " & " << hex32(m_odd) << ") + " << hex32(o_odd)
                        << ") == ((" << hw << " >> 4) & " << hex32(m_odd) << "))";
                oss << ")";
            }
            add_term(w == guard_w, oss.str());
            if (w == guard_w)
                guard.extra_terms.insert(oss.str());
        } else {
            // Cross-word boundary step (pos = 7,15,23,31 -> pos+1 = 8,16,24,32)
            std::ostringstream oss;
            if (delta == +1)
                oss << "(" << nibble_expr(start) << " + 1u == " << nibble_expr(end) << ")";
            else
                oss << "(" << nibble_expr(end) << " + 1u == " << nibble_expr(start) << ")";
            add_term(false, oss.str());
        }
    }

    // 4. Distinct-variable inequalities
    for (const auto &nq : cl.neq_pairs) {
        bool both_guard = (nq.first / 8 == guard_w) && (nq.second / 8 == guard_w);
        std::ostringstream oss;
        oss << "(" << nibble_expr(nq.first) << " != " << nibble_expr(nq.second) << ")";
        add_term(both_guard, oss.str());
        if (both_guard)
            guard.extra_terms.insert(oss.str());
    }

    auto join_and = [](const std::vector<std::string> &v) -> std::string {
        if (v.empty()) return "true";
        std::ostringstream oss;
        for (size_t i = 0; i < v.size(); i++) {
            if (i > 0) oss << " && ";
            oss << v[i];
        }
        return oss.str();
    };

    return {join_and(h4_terms), join_and(rest_terms), std::move(guard)};
}

// Fast SplitMix64 PRNG for deterministic Monte Carlo probability estimation.
struct SplitMix64 {
    uint64_t s = 0x9E3779B97F4A7C15ULL;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
};

// Exact single-clause probability calculation (handles literals, classes, backrefs, asc/desc, and distinct_vars).
static double exact_clause_prob(const PatternClause &cl, int n_nibbles) {
    // If there are no steps and no neq_pairs, probability is purely product over independent components!
    if (cl.steps.empty() && cl.neq_pairs.empty()) {
        double p = 1.0;
        std::set<int> seen_vars;
        for (int i = 0; i < n_nibbles; i++) {
            int pop = __builtin_popcount(cl.allowed[i]);
            if (cl.var_id[i] < 0) {
                p *= static_cast<double>(pop) / 16.0;
            } else {
                if (seen_vars.insert(cl.var_id[i]).second) {
                    p *= static_cast<double>(pop) / 16.0;
                } else {
                    p *= 1.0 / 16.0;
                }
            }
        }
        return p;
    }

    // General case with steps or neq_pairs: exact per connected component (small!) or inclusion
    // For single clause with steps/neq_pairs, decompose into connected components of positions:
    // Positions linked by same var_id, step, or neq_pair.
    std::array<int, 64> parent;
    std::iota(parent.begin(), parent.end(), 0);
    auto find_p = [&](int x) {
        while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
        return x;
    };
    auto unite = [&](int a, int b) {
        a = find_p(a); b = find_p(b);
        if (a != b) parent[a] = b;
    };

    std::map<int, int> first_var;
    for (int i = 0; i < n_nibbles; i++) {
        if (cl.var_id[i] >= 0) {
            auto it = first_var.find(cl.var_id[i]);
            if (it == first_var.end()) first_var[cl.var_id[i]] = i;
            else unite(it->second, i);
        }
    }
    for (const auto &st : cl.steps) unite(st.pos, st.pos + 1);
    for (const auto &nq : cl.neq_pairs) unite(nq.first, nq.second);

    std::map<int, std::vector<int>> comps;
    for (int i = 0; i < n_nibbles; i++) comps[find_p(i)].push_back(i);

    double total_p = 1.0;
    for (const auto &kv : comps) {
        const auto &nodes = kv.second;
        if (nodes.size() == 1) {
            total_p *= static_cast<double>(__builtin_popcount(cl.allowed[nodes[0]])) / 16.0;
            continue;
        }
        // Check if component is a pure asc/desc chain without neq_pairs
        bool has_neq = false;
        for (const auto &nq : cl.neq_pairs) {
            if (find_p(nq.first) == kv.first) { has_neq = true; break; }
        }
        bool has_step = false;
        for (const auto &st : cl.steps) {
            if (find_p(st.pos) == kv.first) { has_step = true; break; }
        }
        if (has_step && !has_neq) {
            // Enumerate all 16 starting values for the first node in the chain
            int valid = 0;
            int min_p = *std::min_element(nodes.begin(), nodes.end());
            int max_p = *std::max_element(nodes.begin(), nodes.end());
            int len = max_p - min_p + 1;
            int delta = 0;
            for (const auto &st : cl.steps)
                if (find_p(st.pos) == kv.first) { delta = st.delta; break; }
            for (int start_d = 0; start_d < 16; start_d++) {
                bool ok = true;
                for (int k = 0; k < len; k++) {
                    int d = start_d + k * delta;
                    if (d < 0 || d > 15 || !((cl.allowed[min_p + k] >> d) & 1u)) {
                        ok = false; break;
                    }
                }
                if (ok) valid++;
            }
            total_p *= static_cast<double>(valid) / std::pow(16.0, static_cast<double>(len));
            continue;
        }
        if (has_neq && !has_step) {
            // Pure variables with pairwise != : count assignments to distinct variables
            std::map<int, std::vector<int>> vmap;
            for (int p : nodes) vmap[cl.var_id[p]].push_back(p);
            std::vector<uint16_t> masks;
            size_t total_slots = 0;
            for (const auto &vk : vmap) {
                masks.push_back(cl.allowed[vk.second.front()]);
                total_slots += vk.second.size();
            }
            // Backtrack count of distinct assignments (usually <= 6 variables, instant)
            uint64_t ways = 0;
            if (masks.size() <= 6) {
                auto dfs = [&](auto &&self, size_t idx, uint16_t used) -> void {
                    if (idx == masks.size()) { ways++; return; }
                    uint16_t avail = masks[idx] & static_cast<uint16_t>(~used);
                    for (int d = 0; d < 16; d++) {
                        if ((avail >> d) & 1u)
                            self(self, idx + 1, static_cast<uint16_t>(used | (1u << d)));
                    }
                };
                dfs(dfs, 0, 0);
                total_p *= static_cast<double>(ways) / std::pow(16.0, static_cast<double>(total_slots));
            } else {
                // Fallback approximation for >6 distinct variables
                double f = 1.0;
                for (size_t k = 0; k < masks.size(); k++)
                    f *= std::max(0.0, static_cast<double>(__builtin_popcount(masks[k]) - static_cast<int>(k)));
                total_p *= f / std::pow(16.0, static_cast<double>(total_slots));
            }
            continue;
        }
        // Fallback: Monte Carlo for exotic hybrid component
        total_p *= std::pow(1.0 / 16.0, static_cast<double>(nodes.size() - 1));
    }
    return total_p;
}

// ---- 6-bit Base64 SWAR compiler helpers (OpenSSH SHA256:<43-char Base64>) -------------------

static int b64_char_to_idx(char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return 26 + (c - 'a');
    if (c >= '0' && c <= '9') return 52 + (c - '0');
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

static uint64_t expand_b64_case_mask(uint64_t mask, bool ignore_case) {
    if (!ignore_case)
        return mask;
    const uint64_t letters_hi = mask & ((1ULL << 26) - 1ULL);
    const uint64_t letters_lo = (mask >> 26) & ((1ULL << 26) - 1ULL);
    const uint64_t merged = letters_hi | letters_lo;
    return (mask & ~((1ULL << 52) - 1ULL)) | merged | (merged << 26);
}

static inline uint32_t extract_b64_sextet(const uint32_t *h, int p) {
    if (p == 42)
        return (h[7] & 0xFu) << 2;
    const int bit0 = p * 6;
    const int w0 = bit0 / 32;
    const int b0 = bit0 % 32;
    if (b0 <= 26)
        return (h[w0] >> (26 - b0)) & 0x3Fu;
    const int k_hi = 32 - b0; // 4 or 2
    const int k_lo = 6 - k_hi;
    const uint32_t hi = h[w0] & ((1u << k_hi) - 1u);
    const uint32_t lo = (w0 + 1 < 8) ? (h[w0 + 1] >> (32 - k_lo)) : 0u;
    return (hi << k_lo) | lo;
}

struct B64SeqParser {
    const std::string &src;
    size_t pos = 0;
    bool ignore_case = false;

    std::vector<uint64_t> parse_seq(bool stop_on_rparen) {
        std::vector<uint64_t> out;
        while (pos < src.size()) {
            const char c = src[pos];
            if (stop_on_rparen && c == ')')
                break;
            if (c == ')' || c == '{' || c == '}')
                throw std::runtime_error(std::string("unexpected '") + c + "' in Base64 pattern: " + src);

            std::vector<uint64_t> unit;
            if (c == '(') {
                pos++;
                unit = parse_seq(true);
                if (pos >= src.size() || src[pos] != ')')
                    throw std::runtime_error("unmatched '(' in Base64 pattern: " + src);
                pos++;
                if (unit.empty())
                    throw std::runtime_error("empty group '()' in Base64 pattern: " + src);
            } else if (c == '.' || c == '?') {
                pos++;
                unit.push_back(~0ULL);
            } else if (c == '[') {
                pos++;
                bool neg = false;
                if (pos < src.size() && src[pos] == '^') {
                    neg = true;
                    pos++;
                }
                if (pos >= src.size() || src[pos] == ']')
                    throw std::runtime_error("empty character class '[]' in Base64 pattern: " + src);
                uint64_t mask = 0;
                while (pos < src.size() && src[pos] != ']') {
                    const char a = src[pos++];
                    const int ia = b64_char_to_idx(a);
                    if (ia < 0)
                        throw std::runtime_error(std::string("invalid Base64 char '") + a +
                                                 "' in character class: " + src);
                    if (pos + 1 < src.size() && src[pos] == '-' && src[pos + 1] != ']') {
                        pos++;
                        const char b = src[pos++];
                        const int ib = b64_char_to_idx(b);
                        if ((a >= 'A' && a <= 'Z' && b >= 'A' && b <= 'Z' && a <= b) ||
                            (a >= 'a' && a <= 'z' && b >= 'a' && b <= 'z' && a <= b) ||
                            (a >= '0' && a <= '9' && b >= '0' && b <= '9' && a <= b)) {
                            for (char ch = a; ch <= b; ++ch)
                                mask |= (1ULL << b64_char_to_idx(ch));
                        } else if (ib >= 0 && ia <= ib) {
                            for (int k = ia; k <= ib; ++k)
                                mask |= (1ULL << k);
                        } else {
                            throw std::runtime_error("invalid range in Base64 character class: " + src);
                        }
                    } else {
                        mask |= (1ULL << ia);
                    }
                }
                if (pos >= src.size() || src[pos] != ']')
                    throw std::runtime_error("unterminated '[' in Base64 pattern: " + src);
                pos++;
                mask = expand_b64_case_mask(mask, ignore_case);
                if (neg)
                    mask = ~mask;
                if (mask == 0ULL)
                    throw std::runtime_error("character class excludes all Base64 symbols: " + src);
                unit.push_back(mask);
            } else {
                const int idx = b64_char_to_idx(c);
                if (idx < 0)
                    throw std::runtime_error(std::string("invalid Base64 character '") + c +
                                             "' in pattern (valid: A-Z, a-z, 0-9, +, /): " + src);
                pos++;
                unit.push_back(expand_b64_case_mask(1ULL << idx, ignore_case));
            }

            size_t rep = 1;
            if (pos < src.size() && src[pos] == '{') {
                pos++;
                if (pos >= src.size() || !std::isdigit(static_cast<unsigned char>(src[pos])))
                    throw std::runtime_error("expected repeat count after '{' in Base64 pattern: " + src);
                rep = 0;
                while (pos < src.size() && std::isdigit(static_cast<unsigned char>(src[pos]))) {
                    rep = rep * 10 + static_cast<size_t>(src[pos] - '0');
                    if (rep > 43)
                        throw std::runtime_error("repeat count exceeds 43 Base64 chars: " + src);
                    pos++;
                }
                if (pos >= src.size() || src[pos] != '}')
                    throw std::runtime_error("expected '}' after repeat count in Base64 pattern: " + src);
                pos++;
                if (rep == 0)
                    throw std::runtime_error("repeat count {0} is not allowed: " + src);
            }
            if (out.size() + unit.size() * rep > 43)
                throw std::runtime_error("Base64 pattern exceeds 43 characters: " + src);
            for (size_t r = 0; r < rep; ++r)
                out.insert(out.end(), unit.begin(), unit.end());
        }
        return out;
    }
};

static bool finalize_b64_clause(Base64PatternClause &cl) {
    cl.allowed[42] &= kSshBase64Pos42ValidMask;
    for (int p = 0; p < 43; ++p) {
        if (cl.allowed[p] == 0ULL)
            return false;
    }
    cl.word_mask.fill(0u);
    cl.word_val.fill(0u);
    cl.class_positions.clear();

    for (int p = 0; p < 43; ++p) {
        const uint64_t full = (p == 42) ? kSshBase64Pos42ValidMask : ~0ULL;
        const uint64_t m = cl.allowed[p];
        if (m == full)
            continue;

        uint32_t must_one = 0x3Fu;
        uint32_t must_zero = 0x3Fu;
        int pop = 0;
        for (uint64_t tmp = m; tmp != 0; tmp &= (tmp - 1)) {
            const uint32_t idx = static_cast<uint32_t>(__builtin_ctzll(tmp));
            must_one &= idx;
            must_zero &= (~idx & 0x3Fu);
            pop++;
        }
        const uint32_t fixed_mask = (must_one | must_zero) & 0x3Fu;
        const uint32_t fixed_val = must_one & 0x3Fu;

        if (fixed_mask != 0u) {
            if (p == 42) {
                cl.word_mask[7] |= ((fixed_mask >> 2) & 0xFu);
                cl.word_val[7] |= ((fixed_val >> 2) & 0xFu);
            } else {
                const int bit0 = p * 6;
                const int w0 = bit0 / 32;
                const int b0 = bit0 % 32;
                if (b0 <= 26) {
                    const int sh = 26 - b0;
                    cl.word_mask[w0] |= (fixed_mask << sh);
                    cl.word_val[w0] |= (fixed_val << sh);
                } else {
                    const int k_hi = 32 - b0;
                    const int k_lo = 6 - k_hi;
                    cl.word_mask[w0] |= (fixed_mask >> k_lo);
                    cl.word_val[w0] |= (fixed_val >> k_lo);
                    cl.word_mask[w0 + 1] |= ((fixed_mask & ((1u << k_lo) - 1u)) << (32 - k_lo));
                    cl.word_val[w0 + 1] |= ((fixed_val & ((1u << k_lo) - 1u)) << (32 - k_lo));
                }
            }
        }

        const int n_free_bits =
            (p == 42 ? 4 : 6) - __builtin_popcount(p == 42 ? (fixed_mask & 0x3Cu) : fixed_mask);
        if (pop != (1 << n_free_bits))
            cl.class_positions.push_back(p);
    }

    bool any_h7_class = false;
    for (int p : cl.class_positions) {
        if (p >= 38)
            any_h7_class = true;
    }
    cl.h7_has_guard = (cl.word_mask[7] != 0u) || any_h7_class;
    cl.h7_exact_only = !any_h7_class;
    return true;
}

static std::string b64_sextet_expr(int p) {
    if (p == 42)
        return "((h7 & 0xFu) << 2u)";
    const int bit0 = p * 6;
    const int w0 = bit0 / 32;
    const int b0 = bit0 % 32;
    const std::string hw0 = "h" + std::to_string(w0);
    if (b0 <= 26) {
        const int sh = 26 - b0;
        if (sh == 0)
            return "(" + hw0 + " & 0x3Fu)";
        return "((" + hw0 + " >> " + std::to_string(sh) + "u) & 0x3Fu)";
    }
    const int k_hi = 32 - b0;
    const int k_lo = 6 - k_hi;
    const std::string hw1 = "h" + std::to_string(w0 + 1);
    return "(((" + hw0 + " & " + hex32((1u << k_hi) - 1u) + ") << " +
           std::to_string(k_lo) + "u) | (" + hw1 + " >> " + std::to_string(32 - k_lo) + "u))";
}

static std::string b64_class_membership_expr(uint64_t mask, const std::string &sx) {
    const uint32_t lo = static_cast<uint32_t>(mask & 0xFFFFFFFFULL);
    const uint32_t hi = static_cast<uint32_t>(mask >> 32);
    if (hi == 0u)
        return "((" + sx + " < 32u) && (((" + hex32(lo) + " >> " + sx + ") & 1u) != 0u))";
    if (lo == 0u)
        return "((" + sx + " >= 32u) && (((" + hex32(hi) + " >> (" + sx + " - 32u)) & 1u) != 0u))";
    return "(((((" + sx + " < 32u) ? (" + hex32(lo) + " >> " + sx + ") : (" +
           hex32(hi) + " >> (" + sx + " - 32u)))) & 1u) != 0u)";
}

static ClauseCode emit_b64_clause_swar(const Base64PatternClause &cl) {
    std::vector<std::string> h7_terms;
    std::vector<std::string> rest_terms;
    GuardSummary guard;

    if (cl.word_mask[7] != 0u) {
        if (cl.word_mask[7] == 0xFFFFFFFFu)
            h7_terms.push_back("(h7 == " + hex32(cl.word_val[7]) + ")");
        else
            h7_terms.push_back("((h7 & " + hex32(cl.word_mask[7]) + ") == " +
                               hex32(cl.word_val[7]) + ")");
        guard.lit_mask = cl.word_mask[7];
        guard.lit_val = cl.word_val[7] & cl.word_mask[7];
    }
    for (int w = 0; w < 7; ++w) {
        if (cl.word_mask[w] != 0u) {
            const std::string hw = "h" + std::to_string(w);
            if (cl.word_mask[w] == 0xFFFFFFFFu)
                rest_terms.push_back("(" + hw + " == " + hex32(cl.word_val[w]) + ")");
            else
                rest_terms.push_back("((" + hw + " & " + hex32(cl.word_mask[w]) + ") == " +
                                     hex32(cl.word_val[w]) + ")");
        }
    }
    for (int p : cl.class_positions) {
        const std::string expr = b64_class_membership_expr(cl.allowed[p], b64_sextet_expr(p));
        if (p >= 38) {
            h7_terms.push_back(expr);
            guard.extra_terms.insert(expr);
        } else {
            rest_terms.push_back(expr);
        }
    }

    auto join_and = [](const std::vector<std::string> &v) -> std::string {
        if (v.empty())
            return "true";
        std::ostringstream oss;
        for (size_t i = 0; i < v.size(); ++i) {
            if (i > 0)
                oss << " && ";
            oss << v[i];
        }
        return oss.str();
    };
    return {join_and(h7_terms), join_and(rest_terms), std::move(guard)};
}

} // namespace

bool CompiledPattern::matches_last_word_cpu(uint32_t hw) const {
    if (base64) {
        const uint32_t dummy[8] = {0, 0, 0, 0, 0, 0, 0, hw};
        for (const auto &cl : b64_clauses) {
            if ((hw & cl.word_mask[7]) != cl.word_val[7])
                continue;
            if (cl.h7_exact_only)
                return true;
            bool ok = true;
            for (int p : cl.class_positions) {
                if (p >= 38) {
                    const uint32_t sx = extract_b64_sextet(dummy, p);
                    if (((cl.allowed[p] >> sx) & 1ULL) == 0ULL) {
                        ok = false;
                        break;
                    }
                }
            }
            if (ok)
                return true;
        }
        return false;
    }

    const int last_base = (sha256 ? 7 : 4) * 8;
    uint8_t nib[8];
    bool unpacked = false;

    for (const auto &cl : clauses) {
        if ((hw & cl.last_word_mask) != cl.last_word_val)
            continue;
        if (cl.last_word_exact_only)
            return true;

        if (!unpacked) {
            for (int j = 0; j < 8; j++)
                nib[j] = static_cast<uint8_t>((hw >> ((7 - j) * 4)) & 0xFu);
            unpacked = true;
        }
        bool ok = true;
        int var_val[64];
        for (int i = 0; i < 64; i++)
            var_val[i] = -1;
        for (int j = 0; j < 8; j++) {
            const int pos = last_base + j;
            const uint8_t d = nib[j];
            if (!((cl.allowed[pos] >> d) & 1u)) {
                ok = false;
                break;
            }
            const int vid = cl.var_id[pos];
            if (vid >= 0) {
                if (var_val[vid] < 0)
                    var_val[vid] = d;
                else if (var_val[vid] != d) {
                    ok = false;
                    break;
                }
            }
        }
        if (!ok)
            continue;
        for (const auto &st : cl.steps) {
            if (st.pos >= last_base && st.pos + 1 < last_base + 8) {
                if (static_cast<int>(nib[st.pos + 1 - last_base]) !=
                    static_cast<int>(nib[st.pos - last_base]) + st.delta) {
                    ok = false;
                    break;
                }
            }
        }
        if (!ok)
            continue;
        for (const auto &nq : cl.neq_pairs) {
            if (nq.first >= last_base && nq.second >= last_base) {
                if (nib[nq.first - last_base] == nib[nq.second - last_base]) {
                    ok = false;
                    break;
                }
            }
        }
        if (ok)
            return true;
    }
    return false;
}

bool CompiledPattern::matches_cpu(const uint32_t *h) const {
    if (base64) {
        for (const auto &cl : b64_clauses) {
            if (((h[7] & cl.word_mask[7]) != cl.word_val[7]) ||
                ((h[0] & cl.word_mask[0]) != cl.word_val[0]) ||
                ((h[1] & cl.word_mask[1]) != cl.word_val[1]) ||
                ((h[2] & cl.word_mask[2]) != cl.word_val[2]) ||
                ((h[3] & cl.word_mask[3]) != cl.word_val[3]) ||
                ((h[4] & cl.word_mask[4]) != cl.word_val[4]) ||
                ((h[5] & cl.word_mask[5]) != cl.word_val[5]) ||
                ((h[6] & cl.word_mask[6]) != cl.word_val[6])) {
                continue;
            }
            bool ok = true;
            for (int p : cl.class_positions) {
                const uint32_t sx = extract_b64_sextet(h, p);
                if (((cl.allowed[p] >> sx) & 1ULL) == 0ULL) {
                    ok = false;
                    break;
                }
            }
            if (ok)
                return true;
        }
        return false;
    }

    const int words = sha256 ? 8 : 5;
    const int n_nibbles = words * 8;

    uint8_t nib[64];
    for (int w = 0; w < words; w++) {
        uint32_t v = h[w];
        for (int j = 0; j < 8; j++)
            nib[w * 8 + j] = static_cast<uint8_t>((v >> ((7 - j) * 4)) & 0xFu);
    }

    for (const auto &cl : clauses) {
        bool ok = true;
        int var_val[64];
        for (int i = 0; i < n_nibbles; i++) var_val[i] = -1;

        for (int i = 0; i < n_nibbles; i++) {
            uint8_t d = nib[i];
            if (!((cl.allowed[i] >> d) & 1u)) { ok = false; break; }
            int vid = cl.var_id[i];
            if (vid >= 0) {
                if (var_val[vid] < 0) var_val[vid] = d;
                else if (var_val[vid] != d) { ok = false; break; }
            }
        }
        if (!ok) continue;

        for (const auto &st : cl.steps) {
            if (static_cast<int>(nib[st.pos + 1]) != static_cast<int>(nib[st.pos]) + st.delta) {
                ok = false; break;
            }
        }
        if (!ok) continue;

        for (const auto &nq : cl.neq_pairs) {
            if (nib[nq.first] == nib[nq.second]) { ok = false; break; }
        }
        if (ok) return true;
    }
    return false;
}

bool CompiledPattern::matches_base64(const std::string &b64_in) const {
    if (!base64)
        return false;
    std::string s = b64_in;
    if (s.rfind("SHA256:", 0) == 0 || s.rfind("sha256:", 0) == 0)
        s.erase(0, 7);
    if (s.size() != 43)
        return false;
    for (const auto &cl : b64_clauses) {
        bool ok = true;
        for (int p = 0; p < 43; ++p) {
            const int idx = b64_char_to_idx(s[static_cast<size_t>(p)]);
            if (idx < 0 || ((cl.allowed[p] >> idx) & 1ULL) == 0ULL) {
                ok = false;
                break;
            }
        }
        if (ok)
            return true;
    }
    return false;
}

namespace {

constexpr uint32_t kSha256IV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
};

constexpr uint32_t kSha256K[64] = {
    0x428A2F98u, 0x71374491u, 0xB5C0FBCFu, 0xE9B5DBA5u, 0x3956C25Bu, 0x59F111F1u, 0x923F82A4u,
    0xAB1C5ED5u, 0xD807AA98u, 0x12835B01u, 0x243185BEu, 0x550C7DC3u, 0x72BE5D74u, 0x80DEB1FEu,
    0x9BDC06A7u, 0xC19BF174u, 0xE49B69C1u, 0xEFBE4786u, 0x0FC19DC6u, 0x240CA1CCu, 0x2DE92C6Fu,
    0x4A7484AAu, 0x5CB0A9DCu, 0x76F988DAu, 0x983E5152u, 0xA831C66Du, 0xB00327C8u, 0xBF597FC7u,
    0xC6E00BF3u, 0xD5A79147u, 0x06CA6351u, 0x14292967u, 0x27B70A85u, 0x2E1B2138u, 0x4D2C6DFCu,
    0x53380D13u, 0x650A7354u, 0x766A0ABBu, 0x81C2C92Eu, 0x92722C85u, 0xA2BFE8A1u, 0xA81A664Bu,
    0xC24B8B70u, 0xC76C51A3u, 0xD192E819u, 0xD6990624u, 0xF40E3585u, 0x106AA070u, 0x19A4C116u,
    0x1E376C08u, 0x2748774Cu, 0x34B0BCB5u, 0x391C0CB3u, 0x4ED8AA4Au, 0x5B9CCA4Fu, 0x682E6FF3u,
    0x748F82EEu, 0x78A5636Fu, 0x84C87814u, 0x8CC70208u, 0x90BEFFFAu, 0xA4506CEBu, 0xBEF9A3F7u,
    0xC67178F2u,
};

inline uint32_t host_rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }
inline uint32_t host_ch(uint32_t x, uint32_t y, uint32_t z) { return z ^ (x & (y ^ z)); }
inline uint32_t host_maj(uint32_t x, uint32_t y, uint32_t z) { return (x & y) | (z & (x | y)); }
inline uint32_t host_big_s0(uint32_t x) {
    return host_rotr32(x, 2) ^ host_rotr32(x, 13) ^ host_rotr32(x, 22);
}
inline uint32_t host_big_s1(uint32_t x) {
    return host_rotr32(x, 6) ^ host_rotr32(x, 11) ^ host_rotr32(x, 25);
}
inline uint32_t host_small_s0(uint32_t x) {
    return host_rotr32(x, 7) ^ host_rotr32(x, 18) ^ (x >> 3);
}
inline uint32_t host_small_s1(uint32_t x) {
    return host_rotr32(x, 17) ^ host_rotr32(x, 19) ^ (x >> 10);
}

inline void host_sha256_step(uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d,
                             uint32_t &e, uint32_t &f, uint32_t &g, uint32_t &h, uint32_t wk) {
    const uint32_t t1 = h + host_big_s1(e) + host_ch(e, f, g) + wk;
    const uint32_t t2 = host_big_s0(a) + host_maj(a, b, c);
    h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
}

// Evaluates Block 0 up to Round 59 using the constant-folded b0 precomputation.
inline void host_sha256_block0_r0_59(const Sha256Block0Precomp &b0, uint32_t ts,
                                     uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d,
                                     uint32_t &e, uint32_t &f, uint32_t &g, uint32_t &h,
                                     uint32_t (&w)[16]) {
    const uint32_t ts_hi = ts >> 16;
    const uint32_t ts_lo = ts << 16;
    const uint32_t t1_1 = b0.r1_t1_base + ts_hi;
    const uint32_t e2 = kSha256IV[2] + t1_1;
    const uint32_t a2 = t1_1 + b0.r1_t2;
    const uint32_t t1_2 =
        b0.r2_t1_base + ts_lo + host_big_s1(e2) + host_ch(e2, b0.e1, kSha256IV[4]);
    const uint32_t t2_2 = host_big_s0(a2) + host_maj(a2, b0.a1, kSha256IV[0]);

    a = t1_2 + t2_2;
    b = a2;
    c = b0.a1;
    d = kSha256IV[0];
    e = kSha256IV[1] + t1_2;
    f = e2;
    g = b0.e1;
    h = kSha256IV[4];

    for (int i = 0; i < 13; i++)
        host_sha256_step(a, b, c, d, e, f, g, h, b0.wk_3_15[i]);

    const uint32_t w1 = b0.w1_base | ts_hi;
    const uint32_t w2 = b0.w2_base | ts_lo;
    w[0] = b0.w_base_16_30[0] + host_small_s0(w1);
    host_sha256_step(a, b, c, d, e, f, g, h, kSha256K[16] + w[0]);
    w[1] = b0.w_base_16_30[1] + ts_hi + host_small_s0(w2);
    host_sha256_step(a, b, c, d, e, f, g, h, kSha256K[17] + w[1]);
    w[2] = b0.w_base_16_30[2] + ts_lo + host_small_s1(w[0]);
    host_sha256_step(a, b, c, d, e, f, g, h, kSha256K[18] + w[2]);
    for (int k = 3; k <= 6; k++) {
        w[k] = b0.w_base_16_30[k] + host_small_s1(w[k - 2]);
        host_sha256_step(a, b, c, d, e, f, g, h, kSha256K[16 + k] + w[k]);
    }
    for (int k = 7; k <= 14; k++) {
        w[k] = b0.w_base_16_30[k] + w[k - 7] + host_small_s1(w[k - 2]);
        host_sha256_step(a, b, c, d, e, f, g, h, kSha256K[16 + k] + w[k]);
    }
    w[15] = b0.w15 + host_small_s0(w[0]) + w[8] + host_small_s1(w[13]);
    host_sha256_step(a, b, c, d, e, f, g, h, kSha256K[31] + w[15]);

    for (int i = 32; i < 60; i++) {
        const uint32_t wi = w[i & 15] + host_small_s1(w[(i - 2) & 15]) + w[(i - 7) & 15] +
                            host_small_s0(w[(i - 15) & 15]);
        w[i & 15] = wi;
        host_sha256_step(a, b, c, d, e, f, g, h, kSha256K[i] + wi);
    }
}

inline void host_sha256_tail_60_63_rolling(uint32_t st[8], uint32_t &a, uint32_t &b, uint32_t &c,
                                           uint32_t &d, uint32_t &e, uint32_t &f, uint32_t &g,
                                           uint32_t &h, uint32_t (&w)[16]) {
    for (int i = 60; i < 64; i++) {
        const uint32_t wi = w[i & 15] + host_small_s1(w[(i - 2) & 15]) + w[(i - 7) & 15] +
                            host_small_s0(w[(i - 15) & 15]);
        w[i & 15] = wi;
        host_sha256_step(a, b, c, d, e, f, g, h, kSha256K[i] + wi);
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

inline void host_sha256_compress_raw(uint32_t st[8], const uint32_t block[16]) {
    uint32_t w[16];
    for (int i = 0; i < 16; i++)
        w[i] = block[i];
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
    uint32_t e = st[4], f = st[5], g = st[6], h = st[7];
    for (int i = 0; i < 16; i++)
        host_sha256_step(a, b, c, d, e, f, g, h, kSha256K[i] + w[i]);
    for (int i = 16; i < 64; i++) {
        const uint32_t wi = w[i & 15] + host_small_s1(w[(i - 2) & 15]) + w[(i - 7) & 15] +
                            host_small_s0(w[(i - 15) & 15]);
        w[i & 15] = wi;
        host_sha256_step(a, b, c, d, e, f, g, h, kSha256K[i] + wi);
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

// Evaluates Block 0 Rounds 0..59 in `ssh_rsa_mode` (`exp_val` at bytes 15..18 across W[3] & W[4]).
inline void host_sha256_block0_ssh_r0_59(const Sha256SearchJob &job, uint32_t exp_val,
                                         uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d,
                                         uint32_t &e, uint32_t &f, uint32_t &g, uint32_t &h,
                                         uint32_t (&w)[16]) {
    const Sha256Block0Precomp &b0 = job.b0;
    a = b0.a1; b = b0.e1; c = b0.r1_t1_base; d = b0.r1_t2;
    e = b0.r2_t1_base; f = b0.w1_base; g = b0.w2_base; h = b0.w15;

    const uint32_t w3 = job.w[0][3] | (exp_val >> 24);
    const uint32_t w4 = job.w[0][4] | (exp_val << 8);
    host_sha256_step(a, b, c, d, e, f, g, h, kSha256K[3] + w3);
    host_sha256_step(a, b, c, d, e, f, g, h, kSha256K[4] + w4);
    for (int i = 0; i < 11; i++)
        host_sha256_step(a, b, c, d, e, f, g, h, b0.wk_3_15[i]);

    w[0] = b0.wk_3_15[11];
    host_sha256_step(a, b, c, d, e, f, g, h, kSha256K[16] + w[0]);
    w[1] = b0.wk_3_15[12];
    host_sha256_step(a, b, c, d, e, f, g, h, kSha256K[17] + w[1]);
    w[2] = b0.w_base_16_30[0] + host_small_s0(w3);
    host_sha256_step(a, b, c, d, e, f, g, h, kSha256K[18] + w[2]);
    w[3] = b0.w_base_16_30[1] + w3 + host_small_s0(w4);
    host_sha256_step(a, b, c, d, e, f, g, h, kSha256K[19] + w[3]);
    w[4] = b0.w_base_16_30[2] + w4 + host_small_s1(w[2]);
    host_sha256_step(a, b, c, d, e, f, g, h, kSha256K[20] + w[4]);
    for (int k = 5; k <= 8; k++) {
        w[k] = b0.w_base_16_30[k - 2] + host_small_s1(w[k - 2]);
        host_sha256_step(a, b, c, d, e, f, g, h, kSha256K[16 + k] + w[k]);
    }
    for (int k = 9; k <= 14; k++) {
        w[k] = b0.w_base_16_30[k - 2] + w[k - 7] + host_small_s1(w[k - 2]);
        host_sha256_step(a, b, c, d, e, f, g, h, kSha256K[16 + k] + w[k]);
    }
    w[15] = b0.w_base_16_30[13] + w[8] + host_small_s1(w[13]);
    host_sha256_step(a, b, c, d, e, f, g, h, kSha256K[31] + w[15]);

    for (int i = 32; i < 60; i++) {
        const uint32_t wi = w[i & 15] + host_small_s1(w[(i - 2) & 15]) + w[(i - 7) & 15] +
                            host_small_s0(w[(i - 15) & 15]);
        w[i & 15] = wi;
        host_sha256_step(a, b, c, d, e, f, g, h, kSha256K[i] + wi);
    }
}

// Reads pre-expanded WK[r] for block `blk` (2..12) stored in `job.w[2 + (blk-2)*4 + (r>>4)][r&15]`.
inline uint32_t ssh_rsa_preexp_wk(const Sha256SearchJob &job, uint32_t blk, int r) {
    return job.w[2u + (blk - 2u) * 4u + static_cast<uint32_t>(r >> 4)][r & 15];
}

} // namespace

Sha256SearchJob build_sha256_search_block(const std::vector<uint8_t> &packet, bool ssh_rsa_mode) {
    // Accepted preimages:
    //   OpenPGP (!ssh_rsa_mode): `tag || 4-octet length || public key packet body` (10..3063 bytes).
    //   OpenSSH RSA (ssh_rsa_mode): `string "ssh-rsa" || mpint e (4 bytes at 15..18) || mpint n`
    //                               (2..13 blocks = up to 823 bytes, covering RSA-2048/3072/4096/6144).
    static constexpr size_t kMinPreimage = 10;
    const size_t max_preimage = ssh_rsa_mode ? (13u * 64u - 9u) : (kMaxSha256Blocks * 64u - 9u);
    if (packet.size() < (ssh_rsa_mode ? 24u : kMinPreimage) || packet.size() > max_preimage)
        throw std::runtime_error(
            "SHA-256 fingerprint preimage size out of range (" + std::to_string(packet.size()) +
            " bytes)");

    const size_t n = packet.size();
    const uint32_t n_blocks = static_cast<uint32_t>((n + 9 + 63) / 64);
    if (ssh_rsa_mode && (n_blocks < 2u || n_blocks > 13u))
        throw std::runtime_error("ssh-rsa preimage requires 2..13 SHA-256 blocks");

    std::array<uint8_t, kMaxSha256Blocks * 64> msg{};
    std::copy(packet.begin(), packet.end(), msg.begin());

    if (ssh_rsa_mode) {
        // Zero the 4-byte RSA public exponent `e` at bytes 15..18 (`W[3] |= e >> 24`, `W[4] |= e << 8`).
        msg[15] = msg[16] = msg[17] = msg[18] = 0;
    } else {
        // Zero the 4-octet creation-time field at preimage offsets 6..9 (`W[1] |= ts >> 16`, `W[2] |= ts << 16`).
        msg[6] = msg[7] = msg[8] = msg[9] = 0;
    }

    // SHA-256 padding: 0x80 right after the message, zeros, then the 64-bit big-endian
    // bit length in the last 8 bytes of the final block (offset 56 for a single block).
    msg[n] = 0x80;
    const uint64_t bit_len = static_cast<uint64_t>(n) * 8ull;
    const size_t len_off = static_cast<size_t>(n_blocks) * 64 - 8;
    for (size_t i = 0; i < 8; i++)
        msg[len_off + i] = static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xFFu);

    uint32_t raw_w[kMaxSha256Blocks][16] = {};
    for (uint32_t b = 0; b < n_blocks; b++) {
        for (size_t i = 0; i < 16; i++) {
            const size_t o = static_cast<size_t>(b) * 64 + i * 4;
            raw_w[b][i] = (static_cast<uint32_t>(msg[o + 0]) << 24) |
                          (static_cast<uint32_t>(msg[o + 1]) << 16) |
                          (static_cast<uint32_t>(msg[o + 2]) << 8) |
                          (static_cast<uint32_t>(msg[o + 3]));
        }
    }

    Sha256SearchJob job{};
    job.n_blocks = n_blocks;

    // Precompute Block 1 full message schedule + round constants (W_1[0..63] + K[0..63]).
    if (n_blocks >= 2u) {
        uint32_t w1_exp[64];
        for (int i = 0; i < 16; i++)
            w1_exp[i] = raw_w[1][i];
        for (int i = 16; i < 64; i++)
            w1_exp[i] = w1_exp[i - 16] + host_small_s1(w1_exp[i - 2]) + w1_exp[i - 7] +
                        host_small_s0(w1_exp[i - 15]);
        for (int i = 0; i < 64; i++)
            job.b1_wk[i] = w1_exp[i] + kSha256K[i];
    }

    if (ssh_rsa_mode) {
        for (int i = 0; i < 16; i++)
            job.w[0][i] = raw_w[0][i];
        const uint32_t *w0 = job.w[0];

        // Fold constant Rounds 0..2 (`W[0..2]` = `00000007 "ssh-rsa\0"`).
        uint32_t a = kSha256IV[0], b = kSha256IV[1], c = kSha256IV[2], d = kSha256IV[3];
        uint32_t e = kSha256IV[4], f = kSha256IV[5], g = kSha256IV[6], h = kSha256IV[7];
        for (int i = 0; i < 3; i++)
            host_sha256_step(a, b, c, d, e, f, g, h, kSha256K[i] + w0[i]);
        job.b0.a1 = a; job.b0.e1 = b; job.b0.r1_t1_base = c; job.b0.r1_t2 = d;
        job.b0.r2_t1_base = e; job.b0.w1_base = f; job.b0.w2_base = g; job.b0.w15 = h;

        for (int i = 5; i < 16; i++)
            job.b0.wk_3_15[i - 5] = w0[i] + kSha256K[i];
        const uint32_t w16 = w0[0] + host_small_s1(w0[14]) + w0[9] + host_small_s0(w0[1]);
        const uint32_t w17 = w0[1] + host_small_s1(w0[15]) + w0[10] + host_small_s0(w0[2]);
        job.b0.wk_3_15[11] = w16;
        job.b0.wk_3_15[12] = w17;

        job.b0.w_base_16_30[0] = w0[2] + w0[11] + host_small_s1(w16);
        job.b0.w_base_16_30[1] = w0[12] + host_small_s1(w17);
        job.b0.w_base_16_30[2] = w0[13] + host_small_s0(w0[5]);
        job.b0.w_base_16_30[3] = w0[5] + host_small_s0(w0[6]) + w0[14];
        job.b0.w_base_16_30[4] = w0[6] + host_small_s0(w0[7]) + w0[15];
        job.b0.w_base_16_30[5] = w0[7] + host_small_s0(w0[8]) + w16;
        job.b0.w_base_16_30[6] = w0[8] + host_small_s0(w0[9]) + w17;
        for (int k = 9; k <= 14; k++)
            job.b0.w_base_16_30[k - 2] = w0[k] + host_small_s0(w0[k + 1]);
        job.b0.w_base_16_30[13] = w0[15] + host_small_s0(w16);

        // Pre-expand full WK[0..63] for Blocks 2..n_blocks-1 into job.w[2 + (blk-2)*4 + (r>>4)][r&15]!
        for (uint32_t blk = 2; blk < n_blocks; blk++) {
            uint32_t wb_exp[64];
            for (int i = 0; i < 16; i++)
                wb_exp[i] = raw_w[blk][i];
            for (int i = 16; i < 64; i++)
                wb_exp[i] = wb_exp[i - 16] + host_small_s1(wb_exp[i - 2]) + wb_exp[i - 7] +
                            host_small_s0(wb_exp[i - 15]);
            for (int r = 0; r < 64; r++) {
                job.w[2u + (blk - 2u) * 4u + static_cast<uint32_t>(r >> 4)][r & 15] =
                    wb_exp[r] + kSha256K[r];
            }
        }
        return job;
    }

    for (uint32_t b = 0; b < n_blocks; b++) {
        for (int i = 0; i < 16; i++)
            job.w[b][i] = raw_w[b][i];
    }

    // Precompute Block 0 constant folding (Rounds 0..2, W[3..15]+K[3..15], and W[16..30] bases).
    const uint32_t *w0 = job.w[0];
    const uint32_t t1_0 =
        kSha256IV[7] + host_big_s1(kSha256IV[4]) + host_ch(kSha256IV[4], kSha256IV[5], kSha256IV[6]) +
        kSha256K[0] + w0[0];
    const uint32_t t2_0 =
        host_big_s0(kSha256IV[0]) + host_maj(kSha256IV[0], kSha256IV[1], kSha256IV[2]);
    job.b0.a1 = t1_0 + t2_0;
    job.b0.e1 = kSha256IV[3] + t1_0;
    job.b0.r1_t1_base = kSha256IV[6] + host_big_s1(job.b0.e1) +
                        host_ch(job.b0.e1, kSha256IV[4], kSha256IV[5]) + kSha256K[1] + w0[1];
    job.b0.r1_t2 = host_big_s0(job.b0.a1) + host_maj(job.b0.a1, kSha256IV[0], kSha256IV[1]);
    job.b0.r2_t1_base = kSha256IV[5] + kSha256K[2] + w0[2];
    job.b0.w1_base = w0[1];
    job.b0.w2_base = w0[2];
    job.b0.w15 = w0[15];
    for (int i = 3; i < 16; i++)
        job.b0.wk_3_15[i - 3] = w0[i] + kSha256K[i];

    job.b0.w_base_16_30[0] = w0[0] + w0[9] + host_small_s1(w0[14]);
    job.b0.w_base_16_30[1] = w0[1] + w0[10] + host_small_s1(w0[15]);
    job.b0.w_base_16_30[2] = w0[2] + host_small_s0(w0[3]) + w0[11];
    for (int k = 3; k <= 6; k++)
        job.b0.w_base_16_30[k] = w0[k] + host_small_s0(w0[k + 1]) + w0[k + 9];
    for (int k = 7; k <= 14; k++)
        job.b0.w_base_16_30[k] = w0[k] + host_small_s0(w0[k + 1]);

    return job;
}

void sha256_eval_precomp_cpu(const Sha256SearchJob &job, uint32_t cand_val, uint32_t out[8],
                             bool ssh_rsa_mode) {
    uint32_t st[8] = {kSha256IV[0], kSha256IV[1], kSha256IV[2], kSha256IV[3],
                      kSha256IV[4], kSha256IV[5], kSha256IV[6], kSha256IV[7]};
    uint32_t a, b, c, d, e, f, g, h;
    uint32_t w[16];
    if (ssh_rsa_mode)
        host_sha256_block0_ssh_r0_59(job, cand_val, a, b, c, d, e, f, g, h, w);
    else
        host_sha256_block0_r0_59(job.b0, cand_val, a, b, c, d, e, f, g, h, w);
    host_sha256_tail_60_63_rolling(st, a, b, c, d, e, f, g, h, w);
    if (job.n_blocks >= 2u) {
        a = st[0]; b = st[1]; c = st[2]; d = st[3];
        e = st[4]; f = st[5]; g = st[6]; h = st[7];
        for (int i = 0; i < 64; i++)
            host_sha256_step(a, b, c, d, e, f, g, h, job.b1_wk[i]);
        st[0] += a; st[1] += b; st[2] += c; st[3] += d;
        st[4] += e; st[5] += f; st[6] += g; st[7] += h;
    }
    if (ssh_rsa_mode) {
        for (uint32_t blk = 2; blk < job.n_blocks; blk++) {
            a = st[0]; b = st[1]; c = st[2]; d = st[3];
            e = st[4]; f = st[5]; g = st[6]; h = st[7];
            for (int r = 0; r < 64; r++)
                host_sha256_step(a, b, c, d, e, f, g, h, ssh_rsa_preexp_wk(job, blk, r));
            st[0] += a; st[1] += b; st[2] += c; st[3] += d;
            st[4] += e; st[5] += f; st[6] += g; st[7] += h;
        }
    } else {
        for (uint32_t blk = 2; blk < job.n_blocks; blk++)
            host_sha256_compress_raw(st, job.w[blk]);
    }
    for (int i = 0; i < 8; i++)
        out[i] = st[i];
}

bool sha256_eval_and_match_cpu(const Sha256SearchJob &job, uint32_t cand_val,
                               const CompiledPattern &pattern) {
    uint32_t st[8] = {kSha256IV[0], kSha256IV[1], kSha256IV[2], kSha256IV[3],
                      kSha256IV[4], kSha256IV[5], kSha256IV[6], kSha256IV[7]};
    uint32_t a, b, c, d, e, f, g, h;
    uint32_t w[16];
    if (pattern.ssh_rsa_mode)
        host_sha256_block0_ssh_r0_59(job, cand_val, a, b, c, d, e, f, g, h, w);
    else
        host_sha256_block0_r0_59(job.b0, cand_val, a, b, c, d, e, f, g, h, w);

    if (job.n_blocks == 1u) {
        const uint32_t w60 = w[12] + host_small_s1(w[10]) + w[5] + host_small_s0(w[13]);
        w[12] = w60;
        const uint32_t t1_60 = h + host_big_s1(e) + host_ch(e, f, g) + kSha256K[60] + w60;
        if (pattern.can_early_exit_r60 &&
            !pattern.matches_last_word_cpu(kSha256IV[7] + d + t1_60))
            return false;
        const uint32_t t2_60 = host_big_s0(a) + host_maj(a, b, c);
        h = g; g = f; f = e; e = d + t1_60; d = c; c = b; b = a; a = t1_60 + t2_60;
        for (int i = 61; i < 64; i++) {
            const uint32_t wi = w[i & 15] + host_small_s1(w[(i - 2) & 15]) + w[(i - 7) & 15] +
                                host_small_s0(w[(i - 15) & 15]);
            w[i & 15] = wi;
            host_sha256_step(a, b, c, d, e, f, g, h, kSha256K[i] + wi);
        }
        st[0] += a; st[1] += b; st[2] += c; st[3] += d;
        st[4] += e; st[5] += f; st[6] += g; st[7] += h;
        return pattern.matches_cpu(st);
    }

    host_sha256_tail_60_63_rolling(st, a, b, c, d, e, f, g, h, w);

    if (job.n_blocks == 2u) {
        a = st[0]; b = st[1]; c = st[2]; d = st[3];
        e = st[4]; f = st[5]; g = st[6]; h = st[7];
        for (int i = 0; i < 60; i++)
            host_sha256_step(a, b, c, d, e, f, g, h, job.b1_wk[i]);
        const uint32_t t1_60 = h + host_big_s1(e) + host_ch(e, f, g) + job.b1_wk[60];
        if (pattern.can_early_exit_r60 &&
            !pattern.matches_last_word_cpu(st[7] + d + t1_60))
            return false;
        const uint32_t t2_60 = host_big_s0(a) + host_maj(a, b, c);
        h = g; g = f; f = e; e = d + t1_60; d = c; c = b; b = a; a = t1_60 + t2_60;
        for (int i = 61; i < 64; i++)
            host_sha256_step(a, b, c, d, e, f, g, h, job.b1_wk[i]);
        st[0] += a; st[1] += b; st[2] += c; st[3] += d;
        st[4] += e; st[5] += f; st[6] += g; st[7] += h;
        return pattern.matches_cpu(st);
    }

    // 3..48 blocks (OpenSSH RSA 2048/3072/4096 uses pre-expanded WK[0..63]; PQC uses raw blocks)
    a = st[0]; b = st[1]; c = st[2]; d = st[3];
    e = st[4]; f = st[5]; g = st[6]; h = st[7];
    for (int i = 0; i < 64; i++)
        host_sha256_step(a, b, c, d, e, f, g, h, job.b1_wk[i]);
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;

    if (pattern.ssh_rsa_mode) {
        for (uint32_t blk = 2; blk + 1 < job.n_blocks; blk++) {
            a = st[0]; b = st[1]; c = st[2]; d = st[3];
            e = st[4]; f = st[5]; g = st[6]; h = st[7];
            for (int r = 0; r < 64; r++)
                host_sha256_step(a, b, c, d, e, f, g, h, ssh_rsa_preexp_wk(job, blk, r));
            st[0] += a; st[1] += b; st[2] += c; st[3] += d;
            st[4] += e; st[5] += f; st[6] += g; st[7] += h;
        }
        const uint32_t last_blk = job.n_blocks - 1u;
        a = st[0]; b = st[1]; c = st[2]; d = st[3];
        e = st[4]; f = st[5]; g = st[6]; h = st[7];
        for (int r = 0; r < 60; r++)
            host_sha256_step(a, b, c, d, e, f, g, h, ssh_rsa_preexp_wk(job, last_blk, r));
        const uint32_t t1_60 =
            h + host_big_s1(e) + host_ch(e, f, g) + ssh_rsa_preexp_wk(job, last_blk, 60);
        if (pattern.can_early_exit_r60 &&
            !pattern.matches_last_word_cpu(st[7] + d + t1_60))
            return false;
        const uint32_t t2_60 = host_big_s0(a) + host_maj(a, b, c);
        h = g; g = f; f = e; e = d + t1_60; d = c; c = b; b = a; a = t1_60 + t2_60;
        for (int r = 61; r < 64; r++)
            host_sha256_step(a, b, c, d, e, f, g, h, ssh_rsa_preexp_wk(job, last_blk, r));
        st[0] += a; st[1] += b; st[2] += c; st[3] += d;
        st[4] += e; st[5] += f; st[6] += g; st[7] += h;
        return pattern.matches_cpu(st);
    }

    for (uint32_t blk = 2; blk + 1 < job.n_blocks; blk++)
        host_sha256_compress_raw(st, job.w[blk]);

    const uint32_t last_blk = job.n_blocks - 1u;
    for (int i = 0; i < 16; i++)
        w[i] = job.w[last_blk][i];
    a = st[0]; b = st[1]; c = st[2]; d = st[3];
    e = st[4]; f = st[5]; g = st[6]; h = st[7];
    for (int i = 0; i < 16; i++)
        host_sha256_step(a, b, c, d, e, f, g, h, kSha256K[i] + w[i]);
    for (int i = 16; i < 60; i++) {
        const uint32_t wi = w[i & 15] + host_small_s1(w[(i - 2) & 15]) + w[(i - 7) & 15] +
                            host_small_s0(w[(i - 15) & 15]);
        w[i & 15] = wi;
        host_sha256_step(a, b, c, d, e, f, g, h, kSha256K[i] + wi);
    }
    const uint32_t w60 = w[12] + host_small_s1(w[10]) + w[5] + host_small_s0(w[13]);
    w[12] = w60;
    const uint32_t t1_60 = h + host_big_s1(e) + host_ch(e, f, g) + kSha256K[60] + w60;
    if (pattern.can_early_exit_r60 &&
        !pattern.matches_last_word_cpu(st[7] + d + t1_60))
        return false;
    const uint32_t t2_60 = host_big_s0(a) + host_maj(a, b, c);
    h = g; g = f; f = e; e = d + t1_60; d = c; c = b; b = a; a = t1_60 + t2_60;
    for (int i = 61; i < 64; i++) {
        const uint32_t wi = w[i & 15] + host_small_s1(w[(i - 2) & 15]) + w[(i - 7) & 15] +
                            host_small_s0(w[(i - 15) & 15]);
        w[i & 15] = wi;
        host_sha256_step(a, b, c, d, e, f, g, h, kSha256K[i] + wi);
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
    return pattern.matches_cpu(st);
}

// True when every clause carries a non-trivial last-word guard, enabling SHA-1
// Round-75 (`h4`) or SHA-256 Round-60 (`h7`) warp/SIMD-group early exit.
static bool all_clauses_have_h4_guard(const std::vector<ClauseCode> &codes) {
    if (codes.empty())
        return false;
    for (const auto &cc : codes) {
        if (cc.h4_pred == "true")
            return false;
    }
    return true;
}

// Per-dialect table. Everything that differs between the four kernel languages lives here: the
// helper-function qualifier, the 64-bit literal suffix, the job/last-chunk/output access prefixes
// and the handful of structural switches. The emitters below are written once and reach fields
// through these prefixes, so there is no post-hoc source rewriting.
struct KernelDialect {
    GpuBackendKind kind;
    const char *name;
    const char *device_qual; // qualifier for emitted helper functions ("" for GLSL 4.50)
    const char *u64_suffix;  // 64-bit literal suffix; empty in dialects without a u64 type
    const char *job_prefix;  // CUDA/MSL/GLSL "job."
    const char *last_prefix; // "last." or the direct SSBO path for GLSL
    const char *out_prefix;  // "out->" (CUDA/MSL) or "out_buf." (GLSL SSBO)
    bool metal;
    bool vulkan;
    bool slang;
    bool has_u64;           // 64-bit grid-stride counters (Vulkan is pure 32-bit)
    bool ballot;            // warp/SIMD-group-wide all() for the Round-75/60 early exit
    bool flat_sha256_words; // SSBO lays the padded blocks out as a flat u32 w[768]
    bool inline_last_extra; // GLSL/Slang addresses the final extra chunk directly
    bool cuda_ptx;          // inline PTX LOP3 / funnel shifts (CUDA & Slang-CUDA)

    std::string job(const std::string &member) const { return std::string(job_prefix) + member; }
    std::string last(const std::string &member) const { return std::string(last_prefix) + member; }
    std::string out(const std::string &member) const { return std::string(out_prefix) + member; }
    std::string u64lit(const std::string &n) const { return n + u64_suffix; }
};

// Explicit field assignment (no positional aggregate): 15 flags/strings are too easy to miscount.
KernelDialect make_dialect(GpuBackendKind kind) {
    KernelDialect d{};
    d.kind = kind;
    d.name = gpu_backend_name(kind);
    d.device_qual = "static inline";
    d.u64_suffix = "UL";       // MSL has no `unsigned long long`
    d.job_prefix = "job.";
    d.last_prefix = "last.";
    d.out_prefix = "out->";
    d.metal = d.vulkan = d.slang = false;
    d.has_u64 = true;
    d.ballot = false;
    d.flat_sha256_words = false;
    d.inline_last_extra = false;
    d.cuda_ptx = false;
    switch (kind) {
    case GpuBackendKind::Cuda:
        d.device_qual = "__device__ __forceinline__";
        d.u64_suffix = "ULL";
        d.ballot = true;
        d.cuda_ptx = true;
        break;
    case GpuBackendKind::Metal:
        d.metal = true;
        d.ballot = true;
        break;
    case GpuBackendKind::Vulkan:
        d.vulkan = true;
        d.device_qual = "";
        d.u64_suffix = "";
        d.last_prefix = "job.extra[";
        d.out_prefix = "out_buf.";
        d.has_u64 = false;
        d.flat_sha256_words = true;
        d.inline_last_extra = true;
        break;
    case GpuBackendKind::Slang:
        d.slang = true;
        d.device_qual = "[ForceInline]";
        d.u64_suffix = "ULL";
        d.ballot = true;
        d.flat_sha256_words = true;
        d.inline_last_extra = true;
        d.cuda_ptx = true;
        break;
    }
    return d;
}

const KernelDialect &dialect_of(GpuBackendKind backend) {
    static const KernelDialect cuda = make_dialect(GpuBackendKind::Cuda);
    static const KernelDialect metal = make_dialect(GpuBackendKind::Metal);
    static const KernelDialect vulkan = make_dialect(GpuBackendKind::Vulkan);
    static const KernelDialect slang = make_dialect(GpuBackendKind::Slang);
    switch (backend) {
    case GpuBackendKind::Metal:
        return metal;
    case GpuBackendKind::Vulkan:
        return vulkan;
    case GpuBackendKind::Slang:
        return slang;
    case GpuBackendKind::Cuda:
        break;
    }
    return cuda;
}

// Dual-lane (2-way ILP) SHA-1 round macros. `do_tail` is `while(0)` in the C-family dialects and
// `while(false)` in GLSL / Slang, which reject an integer loop condition.
static std::string sha1_round_macros(const char *do_tail) {
    std::ostringstream m;
    m << "\n#define RND0_1(a,b,c,d,e,wk) do { u32 _t = rotl32(a, 5) + lop3_ch(b, c, d) + e + (wk); "
         "e = d; d = c; c = rotl32(b, 30); b = a; a = _t; } " << do_tail << "\n"
         "#define RND1_1(a,b,c,d,e,wk) do { u32 _t = rotl32(a, 5) + lop3_xor3(b, c, d) + e + (wk); "
         "e = d; d = c; c = rotl32(b, 30); b = a; a = _t; } " << do_tail << "\n"
         "#define RND2_1(a,b,c,d,e,wk) do { u32 _t = rotl32(a, 5) + lop3_maj(b, c, d) + e + (wk); "
         "e = d; d = c; c = rotl32(b, 30); b = a; a = _t; } " << do_tail << "\n\n"
         "#define RND0_2(wkA, wkB) do { \\\n"
         "    u32 _tA = (rotl32(aA, 5) + eA) + (lop3_ch(bA, cA, dA) + (wkA)); \\\n"
         "    u32 _tB = (rotl32(aB, 5) + eB) + (lop3_ch(bB, cB, dB) + (wkB)); \\\n"
         "    eA = dA; dA = cA; cA = rotl32(bA, 30); bA = aA; aA = _tA; \\\n"
         "    eB = dB; dB = cB; cB = rotl32(bB, 30); bB = aB; aB = _tB; \\\n"
         "} " << do_tail << "\n\n"
         "#define RND1_2(wkA, wkB) do { \\\n"
         "    u32 _tA = (rotl32(aA, 5) + eA) + (lop3_xor3(bA, cA, dA) + (wkA)); \\\n"
         "    u32 _tB = (rotl32(aB, 5) + eB) + (lop3_xor3(bB, cB, dB) + (wkB)); \\\n"
         "    eA = dA; dA = cA; cA = rotl32(bA, 30); bA = aA; aA = _tA; \\\n"
         "    eB = dB; dB = cB; cB = rotl32(bB, 30); bB = aB; aB = _tB; \\\n"
         "} " << do_tail << "\n\n"
         "#define RND2_2(wkA, wkB) do { \\\n"
         "    u32 _tA = (rotl32(aA, 5) + eA) + (lop3_maj(bA, cA, dA) + (wkA)); \\\n"
         "    u32 _tB = (rotl32(aB, 5) + eB) + (lop3_maj(bB, cB, dB) + (wkB)); \\\n"
         "    eA = dA; dA = cA; cA = rotl32(bA, 30); bA = aA; aA = _tA; \\\n"
         "    eB = dB; dB = cB; cB = rotl32(bB, 30); bB = aB; aB = _tB; \\\n"
         "} " << do_tail << "\n\n"
         "#define RND0_4(wkA, wkB, wkC, wkD) do { \\\n"
         "    u32 _tA = rotl32(aA, 5) + lop3_ch(bA, cA, dA) + eA + (wkA); \\\n"
         "    u32 _tB = rotl32(aB, 5) + lop3_ch(bB, cB, dB) + eB + (wkB); \\\n"
         "    u32 _tC = rotl32(aC, 5) + lop3_ch(bC, cC, dC) + eC + (wkC); \\\n"
         "    u32 _tD = rotl32(aD, 5) + lop3_ch(bD, cD, dD) + eD + (wkD); \\\n"
         "    eA = dA; dA = cA; cA = rotl32(bA, 30); bA = aA; aA = _tA; \\\n"
         "    eB = dB; dB = cB; cB = rotl32(bB, 30); bB = aB; aB = _tB; \\\n"
         "    eC = dC; dC = cC; cC = rotl32(bC, 30); bC = aC; aC = _tC; \\\n"
         "    eD = dD; dD = cD; cD = rotl32(bD, 30); bD = aD; aD = _tD; \\\n"
         "} " << do_tail << "\n\n"
         "#define RND1_4(wkA, wkB, wkC, wkD) do { \\\n"
         "    u32 _tA = rotl32(aA, 5) + lop3_xor3(bA, cA, dA) + eA + (wkA); \\\n"
         "    u32 _tB = rotl32(aB, 5) + lop3_xor3(bB, cB, dB) + eB + (wkB); \\\n"
         "    u32 _tC = rotl32(aC, 5) + lop3_xor3(bC, cC, dC) + eC + (wkC); \\\n"
         "    u32 _tD = rotl32(aD, 5) + lop3_xor3(bD, cD, dD) + eD + (wkD); \\\n"
         "    eA = dA; dA = cA; cA = rotl32(bA, 30); bA = aA; aA = _tA; \\\n"
         "    eB = dB; dB = cB; cB = rotl32(bB, 30); bB = aB; aB = _tB; \\\n"
         "    eC = dC; dC = cC; cC = rotl32(bC, 30); bC = aC; aC = _tC; \\\n"
         "    eD = dD; dD = cD; cD = rotl32(bD, 30); bD = aD; aD = _tD; \\\n"
         "} " << do_tail << "\n\n"
         "#define RND2_4(wkA, wkB, wkC, wkD) do { \\\n"
         "    u32 _tA = rotl32(aA, 5) + lop3_maj(bA, cA, dA) + eA + (wkA); \\\n"
         "    u32 _tB = rotl32(aB, 5) + lop3_maj(bB, cB, dB) + eB + (wkB); \\\n"
         "    u32 _tC = rotl32(aC, 5) + lop3_maj(bC, cC, dC) + eC + (wkC); \\\n"
         "    u32 _tD = rotl32(aD, 5) + lop3_maj(bD, cD, dD) + eD + (wkD); \\\n"
         "    eA = dA; dA = cA; cA = rotl32(bA, 30); bA = aA; aA = _tA; \\\n"
         "    eB = dB; dB = cB; cB = rotl32(bB, 30); bB = aB; aB = _tB; \\\n"
         "    eC = dC; dC = cC; cC = rotl32(bC, 30); bC = aC; aC = _tC; \\\n"
         "    eD = dD; dD = cD; cD = rotl32(bD, 30); bD = aD; aD = _tD; \\\n"
         "} " << do_tail << "\n";
    return m.str();
}

// Emits check_h4/check_h7 and factored check_full in the requested dialect from the shared SWAR predicates.
static std::string emit_match_functions(const std::vector<ClauseCode> &clause_codes, bool sha256,
                                        const KernelDialect &d) {
    const std::string qual = d.device_qual;
    // GLSL & Slang reject `(void)x;` casts; C-family dialects use them to silence unused-param warnings.
    const bool no_void_cast = d.vulkan || d.slang;
    const char *const unused_guard =
        no_void_cast ? "" : (sha256 ? "    (void)h7;\n" : "    (void)h4;\n");
    const char *const unused_full_v4 =
        no_void_cast ? "" : "    (void)h0; (void)h1; (void)h2; (void)h3; (void)h4;\n";
    const char *const unused_full_v8 =
        no_void_cast ? "" : "    (void)h0; (void)h1; (void)h2; (void)h3; (void)h4; (void)h5; (void)h6; (void)h7;\n";
    std::ostringstream ss;

    // Grouping by identical last-word guard (`h4` for SHA-1, `h7` for SHA-256) factors common
    // trailing guards across multi-pattern unions and powers both Round-75 and Round-60 early exit.
    std::vector<std::string> h4_order;
    std::map<std::string, std::vector<std::string>> grouped_by_h4;
    std::map<std::string, GuardSummary> guard_by_h4;
    const bool all_have_h4 = all_clauses_have_h4_guard(clause_codes);

    for (const auto &cc : clause_codes) {
        if (grouped_by_h4.find(cc.h4_pred) == grouped_by_h4.end()) {
            h4_order.push_back(cc.h4_pred);
            guard_by_h4[cc.h4_pred] = cc.guard;
        }
        grouped_by_h4[cc.h4_pred].push_back(cc.rest_pred);
    }

    // Prune guard predicates logically subsumed by another guard in the disjunction:
    // if G_i(h) => G_j(h) for every 32-bit h, then (G_i || G_j) === G_j.
    // E.g. "x{14}|x{14}.|x{14}.." collapses 3 adjacent-nibble masks down to the single weakest mask.
    std::vector<std::string> pruned_h4;
    if (all_have_h4) {
        pruned_h4.reserve(h4_order.size());
        for (size_t i = 0; i < h4_order.size(); i++) {
            const auto &gi = guard_by_h4[h4_order[i]];
            bool subsumed = false;
            for (size_t j = 0; j < h4_order.size(); j++) {
                if (i == j)
                    continue;
                const auto &gj = guard_by_h4[h4_order[j]];
                if (guard_implies(gi, gj) && (!guard_implies(gj, gi) || j < i)) {
                    subsumed = true;
                    break;
                }
            }
            if (!subsumed)
                pruned_h4.push_back(h4_order[i]);
        }
    }

    ss << qual << (sha256 ? " bool check_h7(u32 h7) {\n" : " bool check_h4(u32 h4) {\n");
    if (!all_have_h4) {
        ss << unused_guard << "    return true;\n";
    } else {
        for (const auto &h4p : pruned_h4) {
            ss << "    if (" << h4p << ") return true;\n";
        }
        ss << "    return false;\n";
    }
    ss << "}\n\n";

    if (sha256) {
        ss << qual << " bool check_full(u32 h0, u32 h1, u32 h2, u32 h3, u32 h4, u32 h5, u32 h6, u32 h7) {\n";
        ss << unused_full_v8;
    } else {
        ss << qual << " bool check_full(u32 h0, u32 h1, u32 h2, u32 h3, u32 h4) {\n";
        ss << unused_full_v4;
    }
    for (const auto &h4p : h4_order) {
        const auto &rests = grouped_by_h4[h4p];
        bool has_unconditional = false;
        for (const auto &r : rests)
            if (r == "true") has_unconditional = true;

        if (h4p == "true") {
            if (has_unconditional) {
                ss << "    return true;\n";
            } else {
                for (const auto &r : rests)
                    ss << "    if (" << r << ") return true;\n";
            }
        } else {
            ss << "    if (" << h4p << ") {\n";
            if (has_unconditional) {
                ss << "        return true;\n";
            } else {
                for (const auto &r : rests)
                    ss << "        if (" << r << ") return true;\n";
            }
            ss << "    }\n";
        }
    }
    ss << "    return false;\n";
    ss << "}\n";
    return ss.str();
}

std::string generate_match_functions(GpuBackendKind backend, const CompiledPattern &compiled) {
    std::vector<ClauseCode> clause_codes;
    if (compiled.base64) {
        clause_codes.reserve(compiled.b64_clauses.size());
        for (const auto &cl : compiled.b64_clauses)
            clause_codes.push_back(emit_b64_clause_swar(cl));
        return emit_match_functions(clause_codes, /*sha256=*/true, dialect_of(backend));
    }
    const int n_words = compiled.sha256 ? 8 : 5;
    clause_codes.reserve(compiled.clauses.size());
    for (const auto &cl : compiled.clauses)
        clause_codes.push_back(emit_clause_swar(cl, n_words));
    return emit_match_functions(clause_codes, compiled.sha256, dialect_of(backend));
}

CompiledPattern compile_pattern_spec(const std::string &input, const PatternCompileOptions &opts) {
    if (input.empty())
        throw std::runtime_error("empty pattern");

    CompiledPattern result;
    result.raw_input = input;
    result.base64 = opts.base64;
    result.ignore_case = opts.ignore_case;
    result.ssh_rsa_mode = opts.ssh_rsa_mode;
    result.sha256 = opts.sha256 || opts.base64;

#if GPG_EARLY_EXIT_MODE == 2
    const bool allow_early = false;
#elif GPG_EARLY_EXIT_MODE == 1 || GPG_EARLY_EXIT_MODE == 3
    const bool allow_early = true;
#else
    const bool allow_early = opts.early_exit_r75;
#endif

    if (opts.base64) {
        std::string clean = input;
        if (clean.rfind("SHA256:", 0) == 0 || clean.rfind("sha256:", 0) == 0)
            clean.erase(0, 7);
        if (clean.empty())
            throw std::runtime_error("empty OpenSSH Base64 pattern");

        bool saw_unsatisfiable_pos42 = false;
        size_t start = 0;
        while (start <= clean.size()) {
            const size_t bar = clean.find('|', start);
            std::string alt = (bar == std::string::npos) ? clean.substr(start)
                                                         : clean.substr(start, bar - start);
            if (alt.rfind("SHA256:", 0) == 0 || alt.rfind("sha256:", 0) == 0)
                alt.erase(0, 7);
            if (alt.empty())
                throw std::runtime_error("empty alternative in Base64 pattern: '" + input + "'");

            auto add_b64_placement = [&](const std::vector<std::pair<int, uint64_t>> &pl) {
                Base64PatternClause cl;
                cl.allowed.fill(~0ULL);
                cl.allowed[42] = kSshBase64Pos42ValidMask;
                for (const auto &kv : pl) {
                    if (kv.first < 0 || kv.first >= 43)
                        throw std::runtime_error("Base64 pattern exceeds 43 characters: " + alt);
                    cl.allowed[static_cast<size_t>(kv.first)] &= kv.second;
                }
                if (finalize_b64_clause(cl))
                    result.b64_clauses.push_back(std::move(cl));
                else
                    saw_unsatisfiable_pos42 = true;
            };

            if (alt.size() >= 2 && alt.front() == '*' && alt.back() == '*') {
                const std::string body = alt.substr(1, alt.size() - 2);
                if (body.empty() || body.find('*') != std::string::npos)
                    throw std::runtime_error("invalid '*...*' substring Base64 pattern: " + alt);
                B64SeqParser parser{body, 0, opts.ignore_case};
                const auto masks = parser.parse_seq(false);
                if (masks.empty() || masks.size() > 43)
                    throw std::runtime_error("invalid substring length in Base64 pattern: " + alt);
                for (int off = 0; off <= 43 - static_cast<int>(masks.size()); ++off) {
                    std::vector<std::pair<int, uint64_t>> pl;
                    pl.reserve(masks.size());
                    for (size_t i = 0; i < masks.size(); ++i)
                        pl.emplace_back(off + static_cast<int>(i), masks[i]);
                    add_b64_placement(pl);
                }
            } else {
                bool anchor_start = false;
                bool anchor_end = false;
                std::string body = alt;
                if (!body.empty() && body.front() == '^') {
                    anchor_start = true;
                    body.erase(body.begin());
                }
                if (!body.empty() && body.back() == '$') {
                    anchor_end = true;
                    body.pop_back();
                }
                if (!anchor_start && !anchor_end)
                    anchor_end = true;

                const size_t star = body.find('*');
                if (star != std::string::npos) {
                    if (body.find('*', star + 1) != std::string::npos)
                        throw std::runtime_error("at most one '*' wildcard is allowed per clause: " + alt);
                    if (star == 0 && anchor_start)
                        throw std::runtime_error("invalid anchor combination '^*pat': " + alt);
                    if (star + 1 == body.size() && anchor_end)
                        throw std::runtime_error("invalid anchor combination 'pat*$': " + alt);
                    const std::string pre_s = body.substr(0, star);
                    const std::string suf_s = body.substr(star + 1);
                    if (pre_s.empty() && suf_s.empty())
                        throw std::runtime_error("bare '*' wildcard matches everything: " + alt);
                    B64SeqParser p1{pre_s, 0, opts.ignore_case}, p2{suf_s, 0, opts.ignore_case};
                    const auto pre = p1.parse_seq(false);
                    const auto suf = p2.parse_seq(false);
                    if (pre.size() + suf.size() > 43)
                        throw std::runtime_error("prefix + suffix exceeds 43 Base64 chars: " + alt);
                    std::vector<std::pair<int, uint64_t>> pl;
                    for (size_t i = 0; i < pre.size(); ++i)
                        pl.emplace_back(static_cast<int>(i), pre[i]);
                    for (size_t i = 0; i < suf.size(); ++i)
                        pl.emplace_back(43 - static_cast<int>(suf.size()) + static_cast<int>(i), suf[i]);
                    add_b64_placement(pl);
                } else {
                    B64SeqParser parser{body, 0, opts.ignore_case};
                    const auto masks = parser.parse_seq(false);
                    if (masks.empty())
                        throw std::runtime_error("Base64 pattern clause matches zero characters: " + alt);
                    if (anchor_start && anchor_end && masks.size() != 43)
                        throw std::runtime_error(
                            "exact ^...$ Base64 pattern must be 43 characters (got " +
                            std::to_string(masks.size()) + "): " + alt);
                    const int off = anchor_start ? 0 : (43 - static_cast<int>(masks.size()));
                    std::vector<std::pair<int, uint64_t>> pl;
                    pl.reserve(masks.size());
                    for (size_t i = 0; i < masks.size(); ++i)
                        pl.emplace_back(off + static_cast<int>(i), masks[i]);
                    add_b64_placement(pl);
                }
            }

            if (bar == std::string::npos)
                break;
            start = bar + 1;
        }

        if (result.b64_clauses.empty()) {
            if (saw_unsatisfiable_pos42) {
                throw std::runtime_error(
                    "impossible 43rd Base64 character in suffix pattern '" + input +
                    "': a 256-bit SHA-256 digest leaves 4 bits + 2 zero pad bits in the final char, "
                    "so only 'AEIMQUYcgkosw048' can appear at the end (tip: use '^" + clean +
                    "' for prefix match or '" + clean + ".' to match one char before the tail)");
            }
            throw std::runtime_error("Base64 pattern produced no valid clauses: " + input);
        }

        std::vector<ClauseCode> clause_codes;
        clause_codes.reserve(result.b64_clauses.size());
        for (const auto &cl : result.b64_clauses)
            clause_codes.push_back(emit_b64_clause_swar(cl));
        result.cuda_match_functions =
            emit_match_functions(clause_codes, /*sha256=*/true, dialect_of(GpuBackendKind::Cuda));
        result.can_early_exit_r75 = false;
        result.can_early_exit_r60 = allow_early && all_clauses_have_h4_guard(clause_codes);

        double log_miss = 0.0;
        bool guaranteed_hit = false;
        for (const auto &cl : result.b64_clauses) {
            double pc = 1.0;
            for (int i = 0; i < 42; ++i)
                pc *= static_cast<double>(__builtin_popcountll(cl.allowed[i])) / 64.0;
            pc *= static_cast<double>(__builtin_popcountll(cl.allowed[42] & kSshBase64Pos42ValidMask)) / 16.0;
            if (pc >= 1.0) {
                guaranteed_hit = true;
                break;
            }
            if (pc > 0.0)
                log_miss += std::log1p(-pc);
        }
        double p_est = guaranteed_hit ? 1.0 : -std::expm1(log_miss);
        if (p_est > 1e-2 && result.b64_clauses.size() > 1) {
            SplitMix64 rng;
            constexpr int SAMPLES = 200000;
            int hits = 0;
            for (int s = 0; s < SAMPLES; s++) {
                const uint64_t r0 = rng.next(), r1 = rng.next(), r2 = rng.next(), r3 = rng.next();
                const uint32_t h[8] = {
                    static_cast<uint32_t>(r0), static_cast<uint32_t>(r0 >> 32),
                    static_cast<uint32_t>(r1), static_cast<uint32_t>(r1 >> 32),
                    static_cast<uint32_t>(r2), static_cast<uint32_t>(r2 >> 32),
                    static_cast<uint32_t>(r3), static_cast<uint32_t>(r3 >> 32),
                };
                if (result.matches_cpu(h))
                    hits++;
            }
            if (hits >= 20)
                p_est = static_cast<double>(hits) / static_cast<double>(SAMPLES);
        }
        result.estimated_hit_probability = p_est;
        result.estimated_difficulty_bits = (p_est > 0.0) ? -std::log2(p_est) : 256.0;
        return result;
    }

    const int n_nibbles = result.sha256 ? 64 : 40;
    const int n_words = n_nibbles / 8;

    // Split by '|'
    std::vector<std::string> alts;
    size_t start = 0;
    while (start <= input.size()) {
        size_t bar = input.find('|', start);
        std::string part = (bar == std::string::npos) ? input.substr(start) : input.substr(start, bar - start);
        if (part.empty())
            throw std::runtime_error("empty alternative in pattern: '" + input + "'");
        alts.push_back(part);
        if (bar == std::string::npos) break;
        start = bar + 1;
    }

    for (const std::string &alt : alts) {
        std::string body = alt;
        bool anchor_start = false;
        bool anchor_end = false;
        if (!body.empty() && body.front() == '^') {
            anchor_start = true;
            body.erase(body.begin());
        }
        if (!body.empty() && body.back() == '$') {
            anchor_end = true;
            body.pop_back();
        }
        if (body.empty())
            throw std::runtime_error("empty pattern alternative: '" + alt + "'");

        // Handle '*' modes:
        //   1) *pat* (substring anywhere)
        //   2) pre*suf (prefix + suffix)
        //   3) *suf (explicit suffix) / pre* (explicit prefix)
        std::vector<size_t> stars;
        for (size_t i = 0; i < body.size(); i++)
            if (body[i] == '*') stars.push_back(i);

        std::map<char, int> var_map;
        int next_var = 0;

        auto collect_user_vars = [&]() {
            std::set<int> s;
            for (const auto &kv : var_map) s.insert(kv.second);
            return s;
        };

        if (stars.size() == 2 && stars[0] == 0 && stars[1] == body.size() - 1) {
            // Substring match: *pat*
            if (anchor_start || anchor_end)
                throw std::runtime_error("cannot combine '^' or '$' with '*pat*' substring syntax: " + alt);
            std::string inner = body.substr(1, body.size() - 2);
            if (inner.empty())
                throw std::runtime_error("empty substring pattern '**'");
            SeqParser parser(inner, var_map, next_var, n_nibbles);
            auto atoms = parser.parse_all();
            auto uvars = collect_user_vars();
            for (int off = 0; off <= n_nibbles - static_cast<int>(atoms.size()); off++) {
                std::vector<std::pair<int, Atom>> pl;
                pl.reserve(atoms.size());
                for (size_t i = 0; i < atoms.size(); i++)
                    pl.emplace_back(off + static_cast<int>(i), atoms[i]);
                result.clauses.push_back(build_clause_from_placements(pl, opts.distinct_vars, uvars, n_nibbles));
            }
        } else if (stars.size() == 1) {
            std::string left = body.substr(0, stars[0]);
            std::string right = body.substr(stars[0] + 1);
            if (left.empty() && right.empty())
                throw std::runtime_error("bare '*' wildcard matches everything (not allowed): " + alt);
            if (left.empty() && anchor_start)
                throw std::runtime_error("invalid anchor combination '^*pat': " + alt);
            if (right.empty() && anchor_end)
                throw std::runtime_error("invalid anchor combination 'pat*$': " + alt);
            std::vector<Atom> latoms, ratoms;
            if (!left.empty()) {
                SeqParser lp(left, var_map, next_var, n_nibbles);
                latoms = lp.parse_all();
            }
            if (!right.empty()) {
                SeqParser rp(right, var_map, next_var, n_nibbles);
                ratoms = rp.parse_all();
            }
            if (latoms.size() + ratoms.size() > static_cast<size_t>(n_nibbles))
                throw std::runtime_error("pattern exceeds " + std::to_string(n_nibbles) +
                                         " hex digits: " + alt);
            auto uvars = collect_user_vars();
            std::vector<std::pair<int, Atom>> pl;
            for (size_t i = 0; i < latoms.size(); i++)
                pl.emplace_back(static_cast<int>(i), latoms[i]);
            int roff = n_nibbles - static_cast<int>(ratoms.size());
            for (size_t i = 0; i < ratoms.size(); i++)
                pl.emplace_back(roff + static_cast<int>(i), ratoms[i]);
            result.clauses.push_back(build_clause_from_placements(pl, opts.distinct_vars, uvars, n_nibbles));
        } else if (stars.empty()) {
            SeqParser parser(body, var_map, next_var, n_nibbles);
            auto atoms = parser.parse_all();
            auto uvars = collect_user_vars();
            if (anchor_start && anchor_end && atoms.size() != static_cast<size_t>(n_nibbles))
                throw std::runtime_error("exact ^...$ pattern must be " + std::to_string(n_nibbles) +
                                         " hex digits (use '*' for middle wildcard): " + alt);
            int off = anchor_start ? 0 : (n_nibbles - static_cast<int>(atoms.size()));
            std::vector<std::pair<int, Atom>> pl;
            pl.reserve(atoms.size());
            for (size_t i = 0; i < atoms.size(); i++)
                pl.emplace_back(off + static_cast<int>(i), atoms[i]);
            result.clauses.push_back(build_clause_from_placements(pl, opts.distinct_vars, uvars, n_nibbles));
        } else {
            throw std::runtime_error("at most one internal '*' or surrounding '*...*' is supported: " + alt);
        }
    }

    // Compile all clauses into SWAR predicates. The CUDA-dialect copy is cached in the
    // CompiledPattern for backwards compatibility; generate_match_functions() re-emits the
    // same predicates for whichever backend is active.
    // Populate fast trailing-word literal masks for CPU Round-60 / Round-75 early exit.
    const int last_base = (n_words - 1) * 8;
    for (auto &cl : result.clauses) {
        uint32_t mask = 0;
        uint32_t val = 0;
        bool exact_only = true;
        for (int j = 0; j < 8; j++) {
            const int pos = last_base + j;
            const uint16_t m = cl.allowed[pos];
            const int sh = (7 - j) * 4;
            if (__builtin_popcount(m) == 1) {
                mask |= (0xFu << sh);
                val |= (static_cast<uint32_t>(__builtin_ctz(m)) << sh);
            } else if (m != 0xFFFFu) {
                exact_only = false;
            }
            if (cl.var_id[pos] >= 0) {
                for (int k = j + 1; k < 8; k++) {
                    if (cl.var_id[last_base + k] == cl.var_id[pos])
                        exact_only = false;
                }
            }
        }
        for (const auto &st : cl.steps) {
            if (st.pos >= last_base && st.pos + 1 < last_base + 8)
                exact_only = false;
        }
        for (const auto &nq : cl.neq_pairs) {
            if (nq.first >= last_base && nq.second >= last_base)
                exact_only = false;
        }
        cl.last_word_mask = mask;
        cl.last_word_val = val;
        cl.last_word_exact_only = exact_only;
    }

    std::vector<ClauseCode> clause_codes;
    clause_codes.reserve(result.clauses.size());
    for (const auto &cl : result.clauses)
        clause_codes.push_back(emit_clause_swar(cl, n_words));

    result.cuda_match_functions =
        emit_match_functions(clause_codes, result.sha256, dialect_of(GpuBackendKind::Cuda));
    const bool all_have_guard = all_clauses_have_h4_guard(clause_codes);
    result.can_early_exit_r75 = allow_early && !result.sha256 && all_have_guard;
    result.can_early_exit_r60 = allow_early && result.sha256 && all_have_guard;

    // Estimate overall hit probability using log1p/expm1 so patterns >= 53 bits (down to 2^-160/2^-256)
    // never suffer IEEE-754 catastrophic cancellation to 0.0.
    double log_miss = 0.0;
    bool guaranteed_hit = false;
    for (const auto &cl : result.clauses) {
        double pc = std::min(1.0, std::max(0.0, exact_clause_prob(cl, n_nibbles)));
        if (pc >= 1.0) {
            guaranteed_hit = true;
            break;
        }
        if (pc > 0.0)
            log_miss += std::log1p(-pc);
    }
    double p_est = guaranteed_hit ? 1.0 : -std::expm1(log_miss);
    if (p_est > 1e-2 && result.clauses.size() > 1) {
        // Quick Monte Carlo refinement for high-probability overlapping clauses (>= ~2,000
        // expected hits over 200k samples keeps relative sampling error under ~2.2%).
        SplitMix64 rng;
        constexpr int SAMPLES = 200000;
        int hits = 0;
        if (result.sha256) {
            for (int s = 0; s < SAMPLES; s++) {
                uint64_t r0 = rng.next(), r1 = rng.next(), r2 = rng.next(), r3 = rng.next();
                std::array<uint32_t, 8> h = {
                    static_cast<uint32_t>(r0), static_cast<uint32_t>(r0 >> 32),
                    static_cast<uint32_t>(r1), static_cast<uint32_t>(r1 >> 32),
                    static_cast<uint32_t>(r2), static_cast<uint32_t>(r2 >> 32),
                    static_cast<uint32_t>(r3), static_cast<uint32_t>(r3 >> 32)
                };
                if (result.matches_cpu(h.data())) hits++;
            }
        } else {
            for (int s = 0; s < SAMPLES; s++) {
                uint64_t r0 = rng.next(), r1 = rng.next(), r2 = rng.next();
                std::array<uint32_t, 5> h = {
                    static_cast<uint32_t>(r0), static_cast<uint32_t>(r0 >> 32),
                    static_cast<uint32_t>(r1), static_cast<uint32_t>(r1 >> 32),
                    static_cast<uint32_t>(r2)
                };
                if (result.matches_cpu(h)) hits++;
            }
        }
        if (hits >= 20)
            p_est = static_cast<double>(hits) / static_cast<double>(SAMPLES);
    }
    result.estimated_hit_probability = p_est;
    result.estimated_difficulty_bits = (p_est > 0.0) ? -std::log2(p_est) : (result.sha256 ? 256.0 : 160.0);

    return result;
}

std::string load_pattern_file(const std::string &path) {
    std::ifstream fin(path);
    if (!fin.is_open())
        throw std::runtime_error("failed to open pattern file: " + path);

    std::string combined;
    std::string line;
    while (std::getline(fin, line)) {
        size_t hash_pos = line.find('#');
        if (hash_pos != std::string::npos)
            line.erase(hash_pos);
        // Trim whitespace
        size_t b = 0;
        while (b < line.size() && std::isspace(static_cast<unsigned char>(line[b]))) b++;
        size_t e = line.size();
        while (e > b && std::isspace(static_cast<unsigned char>(line[e - 1]))) e--;
        if (e > b) {
            if (!combined.empty()) combined.push_back('|');
            combined.append(line.substr(b, e - b));
        }
    }
    if (combined.empty())
        throw std::runtime_error("pattern file contains no active patterns: " + path);
    return combined;
}

// Generates the SHA-256 fused kernel source for RFC 9580 v6 (1 block), LibrePGP v5 (2 blocks),
// and multi-block PQC preimages (up to 48 blocks):
//   - Block 0: CPU constant-folded Rounds 0..2, pre-added W[3..15]+K[3..15], and precomputed
//     W[16..30] schedule bases (eliminates 15 sigma0/sigma1 calls and ~165 ALU ops per hash,
//     with zero initial w[0..15] copy loop).
//   - Block 1: CPU pre-expanded b1_wk[0..63] = W_1[0..63] + K[0..63] (zero GPU schedule expansion
//     for LibrePGP v5 Ed448/Cv448 and block 1 of PQC keys).
//   - Final Block Round-60 `h7` Early-Exit: `st7_final = st7_in + d + t1_60` is exact 3.5 rounds
//     early; warp/SIMD-group/subgroup ballot pruning skips `t2_60` and Rounds 61..63.
static std::string generate_sha256_fused_kernel(const KernelDialect &d,
                                                const CompiledPattern &compiled,
                                                uint32_t n_chunk) {
    const bool metal = d.metal;
    const bool metal_dual_pipe = metal && (n_chunk <= 2);
    const bool vulkan = d.vulkan;
    const bool slang = d.slang;
    const bool flat = vulkan || slang;
    const bool ssh_rsa = compiled.ssh_rsa_mode;
#if GPG_EARLY_EXIT_MODE == 3
    const bool thread_early_exit = true;
#else
    const bool thread_early_exit = false;
#endif
    const bool use_r60 =
        compiled.can_early_exit_r60 && (thread_early_exit || d.ballot);
    const bool use_r60_ballot = use_r60 && !thread_early_exit && d.ballot;

    auto b0f = [&](const std::string &field) -> std::string {
        return flat ? ("job.b0_" + field) : d.job("b0." + field);
    };
    auto ssh_wk_expr = [&](const std::string &blk_expr, int r) -> std::string {
        const std::string r_hi = std::to_string(r >> 4);
        const std::string r_lo = std::to_string(r & 15);
        if (flat) {
            return "job.w[(2u + (" + blk_expr + " - 2u) * 4u + " + r_hi + "u) * 16u + " + r_lo +
                   "u]";
        }
        return d.job("w[2u + (" + blk_expr + " - 2u) * 4u + " + r_hi + "u][" + r_lo + "]");
    };

    std::ostringstream ss;
    if (metal) {
        ss << R"MSL(
#include <metal_stdlib>
using namespace metal;

typedef unsigned int u32;
typedef ulong u64;

static inline u32 rotr32(u32 x, u32 n) {
    return rotate(x, 32u - n);
}
)MSL";
        if (use_r60_ballot) {
            ss << R"MSL(
static inline bool warp_all(bool cond) {
    return simd_all(cond);
}
)MSL";
        }
        ss << R"MSL(
constant constexpr u32 MAX_MATCHES = 64u;

constant constexpr u32 SHA256_IV0 = 0x6A09E667u;
constant constexpr u32 SHA256_IV1 = 0xBB67AE85u;
constant constexpr u32 SHA256_IV2 = 0x3C6EF372u;
constant constexpr u32 SHA256_IV3 = 0xA54FF53Au;
constant constexpr u32 SHA256_IV4 = 0x510E527Fu;
constant constexpr u32 SHA256_IV5 = 0x9B05688Cu;
constant constexpr u32 SHA256_IV6 = 0x1F83D9ABu;
constant constexpr u32 SHA256_IV7 = 0x5BE0CD19u;

struct MatchBuffer {
    atomic_uint count;
    uint offsets[MAX_MATCHES];
};

struct Sha256Block0PrecompArgs {
    u32 a1;
    u32 e1;
    u32 r1_t1_base;
    u32 r1_t2;
    u32 r2_t1_base;
    u32 w1_base;
    u32 w2_base;
    u32 w15;
    u32 wk_3_15[13];
    u32 w_base_16_30[15];
};

// Must stay layout-identical to Sha256SearchJob in pattern_compiler.hpp (3,476 bytes).
struct KernelJobArgs {
    u32 n_blocks;
    Sha256Block0PrecompArgs b0;
    u32 b1_wk[64];
    u32 w[48][16];
};

struct DispatchParams {
    u32 base_time;
    u32 total_offsets;
    u32 m30; // 1u << 30: rotr32(x, 2) via 32x32->64 mul pipe (dual-issues with extr on Apple GPU)
    u32 m26; // 1u << 26: rotr32(x, 6) via 32x32->64 mul pipe
    u32 m29; // 1u << 29: (x >> 3) via mulhi pipe
};

static inline u32 sha256_ch(u32 x, u32 y, u32 z) {
    return z ^ (x & (y ^ z));
}

static inline u32 sha256_maj(u32 x, u32 y, u32 z) {
    return (x & y) | (z & (x | y));
}
)MSL";
        if (metal_dual_pipe) {
            ss << R"MSL(
// Runtime-uniform power-of-2 multipliers route 1/3 of SHA-256 rotates/shifts onto Apple Silicon's
// independent integer multiply pipe (~402 G-ops/s) while extr runs at ~804 G-ops/s (2:1 balance).
// Scoped to n_chunk <= 2 (v6/v5) so multi-block kernels (ssh-rsa/PQC) stay within L1 I-cache.
static inline u32 rotl_mul(u32 x, u32 m) {
    u64 p = (u64)x * (u64)m;
    return (u32)p | (u32)(p >> 32u);
}

static inline u32 shr_mul(u32 x, u32 m) {
    return (u32)(((u64)x * (u64)m) >> 32u);
}

static inline u32 sha256_big_sigma0_m(u32 x, u32 m30) {
    return rotl_mul(x, m30) ^ rotr32(x, 13) ^ rotr32(x, 22);
}

static inline u32 sha256_big_sigma1_m(u32 x, u32 m26) {
    return rotl_mul(x, m26) ^ rotr32(x, 11) ^ rotr32(x, 25);
}

static inline u32 sha256_small_sigma0_m(u32 x, u32 m29) {
    return rotr32(x, 7) ^ rotr32(x, 18) ^ shr_mul(x, m29);
}

static inline u32 sha256_small_sigma1(u32 x) {
    return rotr32(x, 17) ^ rotr32(x, 19) ^ (x >> 10);
}

#define sha256_big_sigma0(x) sha256_big_sigma0_m((x), _m30)
#define sha256_big_sigma1(x) sha256_big_sigma1_m((x), _m26)
#define sha256_small_sigma0(x) sha256_small_sigma0_m((x), _m29)
)MSL";
        } else {
            ss << R"MSL(
static inline u32 sha256_big_sigma0(u32 x) {
    return rotr32(x, 2) ^ rotr32(x, 13) ^ rotr32(x, 22);
}

static inline u32 sha256_big_sigma1(u32 x) {
    return rotr32(x, 6) ^ rotr32(x, 11) ^ rotr32(x, 25);
}

static inline u32 sha256_small_sigma0(u32 x) {
    return rotr32(x, 7) ^ rotr32(x, 18) ^ (x >> 3);
}

static inline u32 sha256_small_sigma1(u32 x) {
    return rotr32(x, 17) ^ rotr32(x, 19) ^ (x >> 10);
}
)MSL";
        }
    } else if (vulkan) {
        ss << "#version 450\n";
        if (use_r60_ballot)
            ss << "#extension GL_KHR_shader_subgroup_vote : require\n";
        ss << R"GLSL(
#define u32 uint

layout(local_size_x_id = 0) in;

const u32 MAX_MATCHES = 64u;

const u32 SHA256_IV0 = 0x6A09E667u;
const u32 SHA256_IV1 = 0xBB67AE85u;
const u32 SHA256_IV2 = 0x3C6EF372u;
const u32 SHA256_IV3 = 0xA54FF53Au;
const u32 SHA256_IV4 = 0x510E527Fu;
const u32 SHA256_IV5 = 0x9B05688Cu;
const u32 SHA256_IV6 = 0x1F83D9ABu;
const u32 SHA256_IV7 = 0x5BE0CD19u;

// Flat std430 SSBO layout matching Sha256SearchJob byte-for-byte (3,476 bytes).
struct KernelJobArgs {
    u32 n_blocks;
    u32 b0_a1;
    u32 b0_e1;
    u32 b0_r1_t1_base;
    u32 b0_r1_t2;
    u32 b0_r2_t1_base;
    u32 b0_w1_base;
    u32 b0_w2_base;
    u32 b0_w15;
    u32 b0_wk_3_15[13];
    u32 b0_w_base_16_30[15];
    u32 b1_wk[64];
    u32 w[768];
};

layout(push_constant) uniform PushConstants {
    u32 base_time;
    u32 total_offsets;
} params;

layout(set = 0, binding = 0) readonly buffer JobBuffer { KernelJobArgs job; };
layout(set = 0, binding = 1) buffer MatchBufferBlock { u32 count; u32 offsets[MAX_MATCHES]; } out_buf;

u32 rotr32(u32 x, u32 n) {
    return (x >> n) | (x << (32u - n));
}

u32 sha256_ch(u32 x, u32 y, u32 z) {
    return z ^ (x & (y ^ z));
}

u32 sha256_maj(u32 x, u32 y, u32 z) {
    return (x & y) | (z & (x | y));
}

u32 sha256_big_sigma0(u32 x) {
    return rotr32(x, 2u) ^ rotr32(x, 13u) ^ rotr32(x, 22u);
}

u32 sha256_big_sigma1(u32 x) {
    return rotr32(x, 6u) ^ rotr32(x, 11u) ^ rotr32(x, 25u);
}

u32 sha256_small_sigma0(u32 x) {
    return rotr32(x, 7u) ^ rotr32(x, 18u) ^ (x >> 3u);
}

u32 sha256_small_sigma1(u32 x) {
    return rotr32(x, 17u) ^ rotr32(x, 19u) ^ (x >> 10u);
}
)GLSL";
        if (use_r60_ballot) {
            ss << "\nbool warp_all(bool cond) { return subgroupAll(cond); }\n";
        }
    } else if (slang) {
        ss << R"SLANG(
typedef uint u32;
typedef uint64_t u64;

static const u32 MAX_MATCHES = 64u;

static const u32 SHA256_IV0 = 0x6A09E667u;
static const u32 SHA256_IV1 = 0xBB67AE85u;
static const u32 SHA256_IV2 = 0x3C6EF372u;
static const u32 SHA256_IV3 = 0xA54FF53Au;
static const u32 SHA256_IV4 = 0x510E527Fu;
static const u32 SHA256_IV5 = 0x9B05688Cu;
static const u32 SHA256_IV6 = 0x1F83D9ABu;
static const u32 SHA256_IV7 = 0x5BE0CD19u;

struct MatchBuffer {
    u32 count;
    u32 offsets[MAX_MATCHES];
};

// Flat std430 layout matching Sha256SearchJob byte-for-byte (3,476 bytes).
struct KernelJobArgs {
    u32 n_blocks;
    u32 b0_a1;
    u32 b0_e1;
    u32 b0_r1_t1_base;
    u32 b0_r1_t2;
    u32 b0_r2_t1_base;
    u32 b0_w1_base;
    u32 b0_w2_base;
    u32 b0_w15;
    u32 b0_wk_3_15[13];
    u32 b0_w_base_16_30[15];
    u32 b1_wk[64];
    u32 w[768];
};

struct DispatchParams {
    u32 base_time;
    u32 total_offsets;
    u32 grid_stride;
};

StructuredBuffer<KernelJobArgs> job_buf;
ConstantBuffer<DispatchParams> params;
RWStructuredBuffer<MatchBuffer> out_buf;

[ForceInline] u32 rotr32(u32 x, u32 n) {
    return (x >> n) | (x << (32u - n));
}

[ForceInline] u32 sha256_ch(u32 x, u32 y, u32 z) {
    return z ^ (x & (y ^ z));
}

[ForceInline] u32 sha256_maj(u32 x, u32 y, u32 z) {
    return (x & y) | (z & (x | y));
}

[ForceInline] u32 sha256_big_sigma0(u32 x) {
    return rotr32(x, 2u) ^ rotr32(x, 13u) ^ rotr32(x, 22u);
}

[ForceInline] u32 sha256_big_sigma1(u32 x) {
    return rotr32(x, 6u) ^ rotr32(x, 11u) ^ rotr32(x, 25u);
}

[ForceInline] u32 sha256_small_sigma0(u32 x) {
    return rotr32(x, 7u) ^ rotr32(x, 18u) ^ (x >> 3u);
}

[ForceInline] u32 sha256_small_sigma1(u32 x) {
    return rotr32(x, 17u) ^ rotr32(x, 19u) ^ (x >> 10u);
}
)SLANG";
        if (use_r60_ballot) {
            ss << "\n[ForceInline] bool warp_all(bool cond) { return WaveActiveAllTrue(cond); }\n";
        }
    } else {
        ss << R"CUDA(
typedef unsigned int u32;
typedef unsigned long long u64;

#ifndef CPU_SHIM_MODE
)CUDA";
#if !GPG_CUDA_USE_FUNNEL
        ss << R"CUDA(__device__ __forceinline__ u32 rotr32(u32 x, u32 n) {
    return (x >> n) | (x << (32u - n));
}
)CUDA";
#else
        ss << R"CUDA(__device__ __forceinline__ u32 rotr32(u32 x, u32 n) {
    return __funnelshift_r(x, x, n);
}
)CUDA";
#endif
#if !GPG_CUDA_USE_LOP3
        ss << R"CUDA(
__device__ __forceinline__ u32 lop3_ch(u32 x, u32 y, u32 z) {
    return z ^ (x & (y ^ z));
}
__device__ __forceinline__ u32 lop3_xor3(u32 a, u32 b, u32 c) {
    return a ^ b ^ c;
}
__device__ __forceinline__ u32 lop3_maj(u32 x, u32 y, u32 z) {
    return (x & y) | (z & (x | y));
}
)CUDA";
#else
        ss << R"CUDA(
__device__ __forceinline__ u32 lop3_ch(u32 x, u32 y, u32 z) {
    u32 r;
    asm("lop3.b32 %0, %1, %2, %3, 0xCA;" : "=r"(r) : "r"(x), "r"(y), "r"(z));
    return r;
}
__device__ __forceinline__ u32 lop3_xor3(u32 a, u32 b, u32 c) {
    u32 r;
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
__device__ __forceinline__ u32 lop3_maj(u32 x, u32 y, u32 z) {
    u32 r;
    asm("lop3.b32 %0, %1, %2, %3, 0xE8;" : "=r"(r) : "r"(x), "r"(y), "r"(z));
    return r;
}
)CUDA";
#endif
        ss << R"CUDA(#else
__device__ __forceinline__ u32 rotr32(u32 x, u32 n) {
    return (x >> n) | (x << (32u - n));
}
#endif
)CUDA";
        if (use_r60_ballot) {
            ss << R"CUDA(
__device__ __forceinline__ bool warp_all(bool cond) {
    return __all_sync(0xffffffffu, cond) != 0;
}
)CUDA";
        }
        ss << R"CUDA(
static constexpr u32 MAX_MATCHES = 64u;

static constexpr u32 SHA256_IV0 = 0x6A09E667u;
static constexpr u32 SHA256_IV1 = 0xBB67AE85u;
static constexpr u32 SHA256_IV2 = 0x3C6EF372u;
static constexpr u32 SHA256_IV3 = 0xA54FF53Au;
static constexpr u32 SHA256_IV4 = 0x510E527Fu;
static constexpr u32 SHA256_IV5 = 0x9B05688Cu;
static constexpr u32 SHA256_IV6 = 0x1F83D9ABu;
static constexpr u32 SHA256_IV7 = 0x5BE0CD19u;

struct MatchBuffer {
    u32 count;
    u32 offsets[MAX_MATCHES];
};

struct Sha256Block0PrecompArgs {
    u32 a1;
    u32 e1;
    u32 r1_t1_base;
    u32 r1_t2;
    u32 r2_t1_base;
    u32 w1_base;
    u32 w2_base;
    u32 w15;
    u32 wk_3_15[13];
    u32 w_base_16_30[15];
};

// Must stay layout-identical to Sha256SearchJob in pattern_compiler.hpp (3,476 bytes < 4 KiB).
struct KernelJobArgs {
    u32 n_blocks;
    Sha256Block0PrecompArgs b0;
    u32 b1_wk[64];
    u32 w[48][16];
};

__device__ __forceinline__ u32 sha256_ch(u32 x, u32 y, u32 z) {
    return lop3_ch(x, y, z);
}

__device__ __forceinline__ u32 sha256_maj(u32 x, u32 y, u32 z) {
    return lop3_maj(x, y, z);
}

__device__ __forceinline__ u32 sha256_big_sigma0(u32 x) {
    return lop3_xor3(rotr32(x, 2u), rotr32(x, 13u), rotr32(x, 22u));
}

__device__ __forceinline__ u32 sha256_big_sigma1(u32 x) {
    return lop3_xor3(rotr32(x, 6u), rotr32(x, 11u), rotr32(x, 25u));
}

__device__ __forceinline__ u32 sha256_small_sigma0(u32 x) {
    return lop3_xor3(rotr32(x, 7u), rotr32(x, 18u), x >> 3u);
}

__device__ __forceinline__ u32 sha256_small_sigma1(u32 x) {
    return lop3_xor3(rotr32(x, 17u), rotr32(x, 19u), x >> 10u);
}
)CUDA";
    }

    // Shared SHA-256 round constants table.
    if (vulkan) {
        ss << "\nconst u32 SHA256_K[64] = u32[64](\n";
    } else if (metal) {
        ss << "\nconstant constexpr u32 SHA256_K[64] = {\n";
    } else if (slang) {
        ss << "\nstatic const u32 SHA256_K[64] = {\n";
    } else {
        ss << "\nstatic constexpr u32 SHA256_K[64] = {\n";
    }
    ss << R"K(    0x428A2F98u, 0x71374491u, 0xB5C0FBCFu, 0xE9B5DBA5u,
    0x3956C25Bu, 0x59F111F1u, 0x923F82A4u, 0xAB1C5ED5u,
    0xD807AA98u, 0x12835B01u, 0x243185BEu, 0x550C7DC3u,
    0x72BE5D74u, 0x80DEB1FEu, 0x9BDC06A7u, 0xC19BF174u,
    0xE49B69C1u, 0xEFBE4786u, 0x0FC19DC6u, 0x240CA1CCu,
    0x2DE92C6Fu, 0x4A7484AAu, 0x5CB0A9DCu, 0x76F988DAu,
    0x983E5152u, 0xA831C66Du, 0xB00327C8u, 0xBF597FC7u,
    0xC6E00BF3u, 0xD5A79147u, 0x06CA6351u, 0x14292967u,
    0x27B70A85u, 0x2E1B2138u, 0x4D2C6DFCu, 0x53380D13u,
    0x650A7354u, 0x766A0ABBu, 0x81C2C92Eu, 0x92722C85u,
    0xA2BFE8A1u, 0xA81A664Bu, 0xC24B8B70u, 0xC76C51A3u,
    0xD192E819u, 0xD6990624u, 0xF40E3585u, 0x106AA070u,
    0x19A4C116u, 0x1E376C08u, 0x2748774Cu, 0x34B0BCB5u,
    0x391C0CB3u, 0x4ED8AA4Au, 0x5B9CCA4Fu, 0x682E6FF3u,
    0x748F82EEu, 0x78A5636Fu, 0x84C87814u, 0x8CC70208u,
    0x90BEFFFAu, 0xA4506CEBu, 0xBEF9A3F7u, 0xC67178F2u)K";
    ss << (vulkan ? "\n);\n" : "\n};\n");

    const char *do_tail = flat ? "while (false)" : "while (0)";
    if (metal) {
        // Carry-Forward Maj: Maj(a,b,c) == b ^ ((a^b) & (b^c)), reusing a^b from the prior round
        // as b^c (saves 64 bitwise ops/block) paired with a balanced add tree for Apple AGX.
        ss << "\n#define SHA256_STEP(a, b, c, d, e, f, g, h, wk) do { \\\n"
           << "    const u32 _t1 = ((h) + (wk)) + (sha256_big_sigma1(e) + sha256_ch((e), (f), (g))); \\\n"
           << "    const u32 _ab = (a) ^ (b); \\\n"
           << "    const u32 _maj = (b) ^ (_ab & _bc); \\\n"
           << "    _bc = _ab; \\\n"
           << "    const u32 _t2 = sha256_big_sigma0(a) + _maj; \\\n"
           << "    (h) = (g); (g) = (f); (f) = (e); (e) = (d) + _t1; \\\n"
           << "    (d) = (c); (c) = (b); (b) = (a); (a) = _t1 + _t2; \\\n"
           << "} while (0)\n";
    } else {
        ss << "\n#define SHA256_STEP(a, b, c, d, e, f, g, h, wk) do { \\\n"
           << "    const u32 _t1 = (h) + sha256_big_sigma1(e) + sha256_ch((e), (f), (g)) + (wk); \\\n"
           << "    const u32 _t2 = sha256_big_sigma0(a) + sha256_maj((a), (b), (c)); \\\n"
           << "    (h) = (g); (g) = (f); (f) = (e); (e) = (d) + _t1; \\\n"
           << "    (d) = (c); (c) = (b); (b) = (a); (a) = _t1 + _t2; \\\n"
           << "} " << do_tail << "\n";
    }

    // Generic 16-word rolling compressor is only needed for non-RSA PQC multi-block tails (n_chunk > 2).
    if (n_chunk > 2 && !ssh_rsa) {
        if (vulkan) {
            ss << "\nvoid sha256_compress(inout u32 st[8], inout u32 w[16]) {\n";
        } else if (slang) {
            ss << "\n[ForceInline] void sha256_compress(inout u32 st[8], inout u32 w[16]) {\n";
        } else {
            ss << "\n" << d.device_qual << " void sha256_compress(u32 (&st)[8], u32 (&w)[16]) {\n";
        }
        ss << "    u32 a = st[0], b = st[1], c = st[2], d = st[3];\n"
           << "    u32 e = st[4], f = st[5], g = st[6], h = st[7];\n";
        if (metal)
            ss << "    u32 _bc = b ^ c;\n";
        if (flat) {
            for (int i = 0; i < 16; ++i)
                ss << "    SHA256_STEP(a, b, c, d, e, f, g, h, SHA256_K[" << i << "] + w[" << i << "]);\n";
            for (int i = 16; i < 64; ++i) {
                const int j0 = i & 15, j2 = (i - 2) & 15, j7 = (i - 7) & 15, j15 = (i - 15) & 15;
                ss << "    { const u32 wi = w[" << j0 << "] + sha256_small_sigma1(w[" << j2
                   << "]) + w[" << j7 << "] + sha256_small_sigma0(w[" << j15 << "]); w[" << j0
                   << "] = wi; SHA256_STEP(a, b, c, d, e, f, g, h, SHA256_K[" << i << "] + wi); }\n";
            }
        } else {
            ss << "    #pragma unroll\n"
               << "    for (int i = 0; i < 16; i++) {\n"
               << "        SHA256_STEP(a, b, c, d, e, f, g, h, SHA256_K[i] + w[i]);\n"
               << "    }\n"
               << "    #pragma unroll\n"
               << "    for (int i = 16; i < 64; i++) {\n"
               << "        const u32 wi = w[i & 15] + sha256_small_sigma1(w[(i - 2) & 15]) +\n"
               << "                       w[(i - 7) & 15] + sha256_small_sigma0(w[(i - 15) & 15]);\n"
               << "        w[i & 15] = wi;\n"
               << "        SHA256_STEP(a, b, c, d, e, f, g, h, SHA256_K[i] + wi);\n"
               << "    }\n";
        }
        ss << "    st[0] += a; st[1] += b; st[2] += c; st[3] += d;\n"
           << "    st[4] += e; st[5] += f; st[6] += g; st[7] += h;\n"
           << "}\n";
    }

    if (metal) {
        ss << R"MSL(
static inline void record_match(device MatchBuffer *out, u32 offset) {
    uint slot = atomic_fetch_add_explicit(&out->count, 1u, memory_order_relaxed);
    if (slot < MAX_MATCHES) {
        out->offsets[slot] = offset;
    }
}
)MSL";
    } else if (vulkan) {
        ss << R"GLSL(
void record_match(u32 offset) {
    u32 slot = atomicAdd(out_buf.count, 1u);
    if (slot < MAX_MATCHES) {
        out_buf.offsets[slot] = offset;
    }
}
)GLSL";
    } else if (slang) {
        ss << R"SLANG(
[ForceInline] void record_match(u32 offset) {
    u32 slot;
    InterlockedAdd(out_buf[0].count, 1u, slot);
    if (slot < MAX_MATCHES) {
        out_buf[0].offsets[slot] = offset;
    }
}
)SLANG";
    } else {
        ss << R"CUDA(
__device__ __forceinline__ void record_match(MatchBuffer *out, u32 offset) {
    u32 slot = atomicAdd(&out->count, 1u);
    if (slot < MAX_MATCHES) {
        out->offsets[slot] = offset;
    }
}
)CUDA";
    }

    // SWAR pattern predicates (check_h7 + check_full) in the requested dialect.
    ss << "\n" << generate_match_functions(d.kind, compiled) << "\n";

    // Helper to emit the Round-60 early-exit gate in the active loop dialect.
    auto emit_r60_gate = [&](const char *pad, const std::string &st7_expr) {
        if (!use_r60)
            return;
        ss << pad << "const bool pass_r60 = has_lane && check_h7(" << st7_expr << " + d + t1_60);\n";
        if (thread_early_exit) {
            if (vulkan) {
                ss << pad << "if (!pass_r60) {\n"
                   << pad << "    if (off > 0xFFFFFFFFu - stride) break;\n"
                   << pad << "    off += stride;\n"
                   << pad << "    continue;\n"
                   << pad << "}\n";
            } else {
                ss << pad << "if (!pass_r60) continue;\n";
            }
        } else {
            if (vulkan) {
                ss << pad << "if (warp_all(!pass_r60)) {\n"
                   << pad << "    if (off > 0xFFFFFFFFu - stride) break;\n"
                   << pad << "    off += stride;\n"
                   << pad << "    continue;\n"
                   << pad << "}\n";
            } else {
                ss << pad << "if (warp_all(!pass_r60)) continue;\n";
            }
        }
    };

    const char *cand_expr =
        ssh_rsa ? "has_lane ? (base_time - 2u * off) : base_time"
                : "has_lane ? (base_time - off) : base_time";

    if (metal) {
        ss << R"MSL(
kernel void sha256_vanity_fused(constant const KernelJobArgs &job [[buffer(0)]],
                                constant const DispatchParams &params [[buffer(1)]],
                                device MatchBuffer *out [[buffer(2)]],
                                uint gid [[thread_position_in_grid]],
                                uint gstride [[threads_per_grid]]) {
    const u32 base_time = params.base_time;
    const u32 total_offsets = params.total_offsets;
)MSL";
        if (metal_dual_pipe) {
            ss << "    const u32 _m30 = params.m30;\n"
               << "    const u32 _m26 = params.m26;\n"
               << "    const u32 _m29 = params.m29;\n";
        }
        ss << R"MSL(    // Overflow-safe pure 32-bit loop counter (avoids emulated 64-bit counter ops on Apple AGX).
    const u64 loop_end = ((u64)total_offsets + 31UL) & ~31UL;
    const u32 n_iters = (loop_end > (u64)gid)
                            ? (u32)(((loop_end - 1UL - (u64)gid) / (u64)gstride) + 1UL)
                            : 0u;
    const u32 valid_iters = (total_offsets > gid)
                                ? ((total_offsets - 1u - gid) / gstride + 1u)
                                : 0u;

    for (u32 _it = 0u, off = gid; _it < n_iters; ++_it, off += gstride) {
        const bool has_lane = (_it < valid_iters);
        const u32 ts = )MSL"
           << cand_expr << ";\n";
    } else if (vulkan) {
        ss << R"GLSL(
void main() {
    const u32 base_time = params.base_time;
    const u32 total_offsets = params.total_offsets;
    const u32 tid = gl_GlobalInvocationID.x;
    const u32 stride = gl_WorkGroupSize.x * gl_NumWorkGroups.x;
    const u32 loop_end = (total_offsets > 0xFFFFFFE0u)
                             ? total_offsets
                             : ((total_offsets + 31u) & ~31u);

    for (u32 off = tid; off < loop_end; ) {
        const bool has_lane = (off < total_offsets);
        const u32 ts = )GLSL"
           << cand_expr << ";\n";
    } else if (slang) {
        ss << R"SLANG(
[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    const KernelJobArgs job = job_buf[0];
    const u32 base_time = params.base_time;
    const u32 total_offsets = params.total_offsets;
    const u64 tid = (u64)dispatchThreadID.x;
    const u64 stride = (u64)params.grid_stride;
    const u64 total64 = (u64)total_offsets;
    const u64 loop_end = (total64 + 31ULL) & ~31ULL;

    for (u64 off64 = tid; off64 < loop_end; off64 += stride) {
        const bool has_lane = (off64 < total64);
        const u32 off = (u32)off64;
        const u32 ts = )SLANG"
           << cand_expr << ";\n";
    } else {
        ss << R"CUDA(
extern "C" __global__
void sha256_vanity_fused(const KernelJobArgs job, u32 base_time, u32 total_offsets, MatchBuffer *out) {
    const u64 tid = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    const u64 stride = (u64)gridDim.x * (u64)blockDim.x;
    const u64 total64 = (u64)total_offsets;
    const u64 loop_end = (total64 + 31ULL) & ~31ULL;

    for (u64 off64 = tid; off64 < loop_end; off64 += stride) {
        const bool has_lane = (off64 < total64);
        const u32 off = (u32)off64;
        const u32 ts = )CUDA"
           << cand_expr << ";\n";
    }

    // Emit Block 0 Rounds 0..59.
    if (ssh_rsa) {
        const std::string w3_base = flat ? "job.w[3]" : d.job("w[0][3]");
        const std::string w4_base = flat ? "job.w[4]" : d.job("w[0][4]");
        ss << "        u32 a = " << b0f("a1") << ", b = " << b0f("e1") << ", c = " << b0f("r1_t1_base")
           << ", d = " << b0f("r1_t2") << ";\n"
           << "        u32 e = " << b0f("r2_t1_base") << ", f = " << b0f("w1_base")
           << ", g = " << b0f("w2_base") << ", h = " << b0f("w15") << ";\n";
        if (metal)
            ss << "        u32 _bc = b ^ c;\n";
        ss << "        const u32 w3 = " << w3_base << " | (ts >> 24u);\n"
           << "        const u32 w4 = " << w4_base << " | (ts << 8u);\n"
           << "        SHA256_STEP(a, b, c, d, e, f, g, h, SHA256_K[3] + w3);\n"
           << "        SHA256_STEP(a, b, c, d, e, f, g, h, SHA256_K[4] + w4);\n";
        if (flat) {
            for (int i = 0; i < 11; ++i)
                ss << "        SHA256_STEP(a, b, c, d, e, f, g, h, " << b0f("wk_3_15") << "[" << i
                   << "]);\n";
        } else {
            ss << "        #pragma unroll\n"
               << "        for (int i = 0; i < 11; i++) {\n"
               << "            SHA256_STEP(a, b, c, d, e, f, g, h, " << b0f("wk_3_15") << "[i]);\n"
               << "        }\n";
        }
        ss << "        u32 w[16];\n"
           << "        w[0] = " << b0f("wk_3_15") << "[11];\n"
           << "        SHA256_STEP(a, b, c, d, e, f, g, h, SHA256_K[16] + w[0]);\n"
           << "        w[1] = " << b0f("wk_3_15") << "[12];\n"
           << "        SHA256_STEP(a, b, c, d, e, f, g, h, SHA256_K[17] + w[1]);\n"
           << "        w[2] = " << b0f("w_base_16_30") << "[0] + sha256_small_sigma0(w3);\n"
           << "        SHA256_STEP(a, b, c, d, e, f, g, h, SHA256_K[18] + w[2]);\n"
           << "        w[3] = " << b0f("w_base_16_30") << "[1] + w3 + sha256_small_sigma0(w4);\n"
           << "        SHA256_STEP(a, b, c, d, e, f, g, h, SHA256_K[19] + w[3]);\n"
           << "        w[4] = " << b0f("w_base_16_30") << "[2] + w4 + sha256_small_sigma1(w[2]);\n"
           << "        SHA256_STEP(a, b, c, d, e, f, g, h, SHA256_K[20] + w[4]);\n";
        for (int k = 5; k <= 8; ++k) {
            ss << "        w[" << k << "] = " << b0f("w_base_16_30") << "[" << (k - 2)
               << "] + sha256_small_sigma1(w[" << (k - 2) << "]);\n"
               << "        SHA256_STEP(a, b, c, d, e, f, g, h, SHA256_K[" << (16 + k) << "] + w["
               << k << "]);\n";
        }
        for (int k = 9; k <= 14; ++k) {
            ss << "        w[" << k << "] = " << b0f("w_base_16_30") << "[" << (k - 2) << "] + w["
               << (k - 7) << "] + sha256_small_sigma1(w[" << (k - 2) << "]);\n"
               << "        SHA256_STEP(a, b, c, d, e, f, g, h, SHA256_K[" << (16 + k) << "] + w["
               << k << "]);\n";
        }
        ss << "        w[15] = " << b0f("w_base_16_30")
           << "[13] + w[8] + sha256_small_sigma1(w[13]);\n"
           << "        SHA256_STEP(a, b, c, d, e, f, g, h, SHA256_K[31] + w[15]);\n";
    } else {
        ss << "        const u32 ts_hi = ts >> 16u;\n"
           << "        const u32 ts_lo = ts << 16u;\n"
           << "        const u32 t1_1 = " << b0f("r1_t1_base") << " + ts_hi;\n"
           << "        const u32 e2 = SHA256_IV2 + t1_1;\n"
           << "        const u32 a2 = t1_1 + " << b0f("r1_t2") << ";\n"
           << "        const u32 t1_2 = " << b0f("r2_t1_base")
           << " + ts_lo + sha256_big_sigma1(e2) + sha256_ch(e2, " << b0f("e1") << ", SHA256_IV4);\n"
           << "        const u32 t2_2 = sha256_big_sigma0(a2) + sha256_maj(a2, " << b0f("a1")
           << ", SHA256_IV0);\n"
           << "        u32 a = t1_2 + t2_2, b = a2, c = " << b0f("a1") << ", d = SHA256_IV0;\n"
           << "        u32 e = SHA256_IV1 + t1_2, f = e2, g = " << b0f("e1") << ", h = SHA256_IV4;\n";
        if (metal)
            ss << "        u32 _bc = b ^ c;\n";

        if (flat) {
            for (int i = 0; i < 13; ++i)
                ss << "        SHA256_STEP(a, b, c, d, e, f, g, h, " << b0f("wk_3_15") << "[" << i << "]);\n";
        } else {
            ss << "        #pragma unroll\n"
               << "        for (int i = 0; i < 13; i++) {\n"
               << "            SHA256_STEP(a, b, c, d, e, f, g, h, " << b0f("wk_3_15") << "[i]);\n"
               << "        }\n";
        }

        ss << "        u32 w[16];\n"
           << "        const u32 w1_val = " << b0f("w1_base") << " | ts_hi;\n"
           << "        const u32 w2_val = " << b0f("w2_base") << " | ts_lo;\n"
           << "        w[0] = " << b0f("w_base_16_30") << "[0] + sha256_small_sigma0(w1_val);\n"
           << "        SHA256_STEP(a, b, c, d, e, f, g, h, SHA256_K[16] + w[0]);\n"
           << "        w[1] = " << b0f("w_base_16_30") << "[1] + ts_hi + sha256_small_sigma0(w2_val);\n"
           << "        SHA256_STEP(a, b, c, d, e, f, g, h, SHA256_K[17] + w[1]);\n"
           << "        w[2] = " << b0f("w_base_16_30") << "[2] + ts_lo + sha256_small_sigma1(w[0]);\n"
           << "        SHA256_STEP(a, b, c, d, e, f, g, h, SHA256_K[18] + w[2]);\n";

        for (int k = 3; k <= 6; ++k) {
            ss << "        w[" << k << "] = " << b0f("w_base_16_30") << "[" << k
               << "] + sha256_small_sigma1(w[" << (k - 2) << "]);\n"
               << "        SHA256_STEP(a, b, c, d, e, f, g, h, SHA256_K[" << (16 + k) << "] + w[" << k << "]);\n";
        }
        for (int k = 7; k <= 14; ++k) {
            ss << "        w[" << k << "] = " << b0f("w_base_16_30") << "[" << k << "] + w[" << (k - 7)
               << "] + sha256_small_sigma1(w[" << (k - 2) << "]);\n"
               << "        SHA256_STEP(a, b, c, d, e, f, g, h, SHA256_K[" << (16 + k) << "] + w[" << k << "]);\n";
        }
        ss << "        w[15] = " << b0f("w15")
           << " + sha256_small_sigma0(w[0]) + w[8] + sha256_small_sigma1(w[13]);\n"
           << "        SHA256_STEP(a, b, c, d, e, f, g, h, SHA256_K[31] + w[15]);\n";
    }

    if (flat) {
        for (int i = 32; i < 60; ++i) {
            const int j0 = i & 15, j2 = (i - 2) & 15, j7 = (i - 7) & 15, j15 = (i - 15) & 15;
            ss << "        { const u32 wi = w[" << j0 << "] + sha256_small_sigma1(w[" << j2
               << "]) + w[" << j7 << "] + sha256_small_sigma0(w[" << j15 << "]); w[" << j0
               << "] = wi; SHA256_STEP(a, b, c, d, e, f, g, h, SHA256_K[" << i << "] + wi); }\n";
        }
    } else {
        ss << "        #pragma unroll\n"
           << "        for (int i = 32; i < 60; i++) {\n"
           << "            const u32 wi = w[i & 15] + sha256_small_sigma1(w[(i - 2) & 15]) +\n"
           << "                           w[(i - 7) & 15] + sha256_small_sigma0(w[(i - 15) & 15]);\n"
           << "            w[i & 15] = wi;\n"
           << "            SHA256_STEP(a, b, c, d, e, f, g, h, SHA256_K[i] + wi);\n"
           << "        }\n";
    }

    if (n_chunk == 1) {
        // Single-block preimage (RFC 9580 v6): Round-60 `h7` early exit directly in Block 0!
        ss << "        const u32 w60 = w[12] + sha256_small_sigma1(w[10]) + w[5] + sha256_small_sigma0(w[13]);\n"
           << "        w[12] = w60;\n"
           << "        const u32 t1_60 = h + sha256_big_sigma1(e) + sha256_ch(e, f, g) + SHA256_K[60] + w60;\n";
        emit_r60_gate("        ", "SHA256_IV7");
        ss << "        {\n"
           << "            const u32 t2_60 = sha256_big_sigma0(a) + sha256_maj(a, b, c);\n"
           << (metal ? "            _bc = a ^ b;\n" : "")
           << "            h = g; g = f; f = e; e = d + t1_60; d = c; c = b; b = a; a = t1_60 + t2_60;\n"
           << "        }\n";
        for (int i = 61; i < 64; ++i) {
            const int j0 = i & 15, j2 = (i - 2) & 15, j7 = (i - 7) & 15, j15 = (i - 15) & 15;
            ss << "        { const u32 wi = w[" << j0 << "] + sha256_small_sigma1(w[" << j2
               << "]) + w[" << j7 << "] + sha256_small_sigma0(w[" << j15 << "]); w[" << j0
               << "] = wi; SHA256_STEP(a, b, c, d, e, f, g, h, SHA256_K[" << i << "] + wi); }\n";
        }
        const std::string match_guard = use_r60 ? "pass_r60" : "has_lane";
        ss << "        if (" << match_guard
           << " && check_full(SHA256_IV0 + a, SHA256_IV1 + b, SHA256_IV2 + c, SHA256_IV3 + d,\n"
           << "                          SHA256_IV4 + e, SHA256_IV5 + f, SHA256_IV6 + g, SHA256_IV7 + h)) {\n"
           << "            " << (flat ? "record_match(off);" : "record_match(out, off);") << "\n"
           << "        }\n";
    } else if (n_chunk == 2) {
        // Two-block preimage (LibrePGP v5 Ed448/Cv448): finish Block 0, then compress Block 1
        // directly from precomputed b1_wk[0..63] (zero message schedule expansion!) with Round-60 early exit.
        for (int i = 60; i < 64; ++i) {
            const int j0 = i & 15, j2 = (i - 2) & 15, j7 = (i - 7) & 15, j15 = (i - 15) & 15;
            ss << "        { const u32 wi = w[" << j0 << "] + sha256_small_sigma1(w[" << j2
               << "]) + w[" << j7 << "] + sha256_small_sigma0(w[" << j15 << "]); w[" << j0
               << "] = wi; SHA256_STEP(a, b, c, d, e, f, g, h, SHA256_K[" << i << "] + wi); }\n";
        }
        ss << "        const u32 st0 = SHA256_IV0 + a, st1 = SHA256_IV1 + b, st2 = SHA256_IV2 + c, st3 = SHA256_IV3 + d;\n"
           << "        const u32 st4 = SHA256_IV4 + e, st5 = SHA256_IV5 + f, st6 = SHA256_IV6 + g, st7 = SHA256_IV7 + h;\n"
           << "        a = st0; b = st1; c = st2; d = st3; e = st4; f = st5; g = st6; h = st7;\n"
           << (metal ? "        _bc = b ^ c;\n" : "");
        if (flat) {
            for (int i = 0; i < 60; ++i)
                ss << "        SHA256_STEP(a, b, c, d, e, f, g, h, job.b1_wk[" << i << "]);\n";
        } else {
            ss << "        #pragma unroll\n"
               << "        for (int i = 0; i < 60; i++) {\n"
               << "            SHA256_STEP(a, b, c, d, e, f, g, h, " << d.job("b1_wk[i]") << ");\n"
               << "        }\n";
        }
        ss << "        const u32 t1_60 = h + sha256_big_sigma1(e) + sha256_ch(e, f, g) + "
           << d.job("b1_wk[60]") << ";\n";
        emit_r60_gate("        ", "st7");
        ss << "        {\n"
           << "            const u32 t2_60 = sha256_big_sigma0(a) + sha256_maj(a, b, c);\n"
           << (metal ? "            _bc = a ^ b;\n" : "")
           << "            h = g; g = f; f = e; e = d + t1_60; d = c; c = b; b = a; a = t1_60 + t2_60;\n"
           << "        }\n";
        for (int i = 61; i < 64; ++i) {
            ss << "        SHA256_STEP(a, b, c, d, e, f, g, h, " << d.job("b1_wk[" + std::to_string(i) + "]")
               << ");\n";
        }
        const std::string match_guard = use_r60 ? "pass_r60" : "has_lane";
        ss << "        if (" << match_guard
           << " && check_full(st0 + a, st1 + b, st2 + c, st3 + d, st4 + e, st5 + f, st6 + g, st7 + h)) {\n"
           << "            " << (flat ? "record_match(off);" : "record_match(out, off);") << "\n"
           << "        }\n";
    } else {
        // Multi-block preimage (3..48 blocks):
        // Block 0 (precomputed) -> Block 1 (precomputed b1_wk[0..63]) -> Blocks 2..n_blocks-2
        // -> Final Block (n_blocks - 1) with Round-60 `h7` early exit.
        for (int i = 60; i < 64; ++i) {
            const int j0 = i & 15, j2 = (i - 2) & 15, j7 = (i - 7) & 15, j15 = (i - 15) & 15;
            ss << "        { const u32 wi = w[" << j0 << "] + sha256_small_sigma1(w[" << j2
               << "]) + w[" << j7 << "] + sha256_small_sigma0(w[" << j15 << "]); w[" << j0
               << "] = wi; SHA256_STEP(a, b, c, d, e, f, g, h, SHA256_K[" << i << "] + wi); }\n";
        }
        if (vulkan) {
            ss << "        u32 st[8] = u32[8](SHA256_IV0 + a, SHA256_IV1 + b, SHA256_IV2 + c, SHA256_IV3 + d,\n"
               << "                           SHA256_IV4 + e, SHA256_IV5 + f, SHA256_IV6 + g, SHA256_IV7 + h);\n";
        } else {
            ss << "        u32 st[8] = {SHA256_IV0 + a, SHA256_IV1 + b, SHA256_IV2 + c, SHA256_IV3 + d,\n"
               << "                     SHA256_IV4 + e, SHA256_IV5 + f, SHA256_IV6 + g, SHA256_IV7 + h};\n";
        }
        ss << "        a = st[0]; b = st[1]; c = st[2]; d = st[3]; e = st[4]; f = st[5]; g = st[6]; h = st[7];\n"
           << (metal ? "        _bc = b ^ c;\n" : "");
        if (flat) {
            for (int i = 0; i < 64; ++i)
                ss << "        SHA256_STEP(a, b, c, d, e, f, g, h, job.b1_wk[" << i << "]);\n";
        } else {
            ss << "        #pragma unroll\n"
               << "        for (int i = 0; i < 64; i++) {\n"
               << "            SHA256_STEP(a, b, c, d, e, f, g, h, " << d.job("b1_wk[i]") << ");\n"
               << "        }\n";
        }
        ss << "        st[0] += a; st[1] += b; st[2] += c; st[3] += d;\n"
           << "        st[4] += e; st[5] += f; st[6] += g; st[7] += h;\n";

        if (ssh_rsa) {
            ss << "        for (u32 blk = 2u; blk + 1u < " << d.job("n_blocks") << "; ++blk) {\n"
               << "            a = st[0]; b = st[1]; c = st[2]; d = st[3];\n"
               << "            e = st[4]; f = st[5]; g = st[6]; h = st[7];\n"
               << (metal ? "            _bc = b ^ c;\n" : "");
            if (flat) {
                for (int r = 0; r < 64; ++r)
                    ss << "            SHA256_STEP(a, b, c, d, e, f, g, h, "
                       << ssh_wk_expr("blk", r) << ");\n";
            } else {
                ss << "            #pragma unroll\n"
                   << "            for (int r = 0; r < 64; r++) {\n"
                   << "                SHA256_STEP(a, b, c, d, e, f, g, h, "
                   << d.job("w[2u + (blk - 2u) * 4u + (u32)(r >> 4)][r & 15]") << ");\n"
                   << "            }\n";
            }
            ss << "            st[0] += a; st[1] += b; st[2] += c; st[3] += d;\n"
               << "            st[4] += e; st[5] += f; st[6] += g; st[7] += h;\n"
               << "        }\n"
               << "        const u32 last_blk = " << d.job("n_blocks") << " - 1u;\n"
               << "        a = st[0]; b = st[1]; c = st[2]; d = st[3]; e = st[4]; f = st[5]; g = st[6]; h = st[7];\n"
               << (metal ? "        _bc = b ^ c;\n" : "");
            if (flat) {
                for (int r = 0; r < 60; ++r)
                    ss << "        SHA256_STEP(a, b, c, d, e, f, g, h, "
                       << ssh_wk_expr("last_blk", r) << ");\n";
            } else {
                ss << "        #pragma unroll\n"
                   << "        for (int r = 0; r < 60; r++) {\n"
                   << "            SHA256_STEP(a, b, c, d, e, f, g, h, "
                   << d.job("w[2u + (last_blk - 2u) * 4u + (u32)(r >> 4)][r & 15]") << ");\n"
                   << "        }\n";
            }
            ss << "        const u32 t1_60 = h + sha256_big_sigma1(e) + sha256_ch(e, f, g) + "
               << ssh_wk_expr("last_blk", 60) << ";\n";
            emit_r60_gate("        ", "st[7]");
            ss << "        {\n"
               << "            const u32 t2_60 = sha256_big_sigma0(a) + sha256_maj(a, b, c);\n"
               << (metal ? "            _bc = a ^ b;\n" : "")
               << "            h = g; g = f; f = e; e = d + t1_60; d = c; c = b; b = a; a = t1_60 + t2_60;\n"
               << "        }\n";
            for (int r = 61; r < 64; ++r) {
                ss << "        SHA256_STEP(a, b, c, d, e, f, g, h, "
                   << ssh_wk_expr("last_blk", r) << ");\n";
            }
        } else {
            ss << "        for (u32 b = 2u; b + 1u < " << d.job("n_blocks") << "; ++b) {\n";
            for (int i = 0; i < 16; ++i) {
                if (flat)
                    ss << "            w[" << i << "] = job.w[b * 16u + " << i << "u];\n";
                else
                    ss << "            w[" << i << "] = " << d.job("w[b][" + std::to_string(i) + "]") << ";\n";
            }
            ss << "            sha256_compress(st, w);\n"
               << "        }\n"
               << "        const u32 last_blk = " << d.job("n_blocks") << " - 1u;\n";
            for (int i = 0; i < 16; ++i) {
                if (flat)
                    ss << "        w[" << i << "] = job.w[last_blk * 16u + " << i << "u];\n";
                else
                    ss << "        w[" << i << "] = " << d.job("w[last_blk][" + std::to_string(i) + "]") << ";\n";
            }
            ss << "        a = st[0]; b = st[1]; c = st[2]; d = st[3]; e = st[4]; f = st[5]; g = st[6]; h = st[7];\n"
               << (metal ? "        _bc = b ^ c;\n" : "");
            for (int i = 0; i < 16; ++i)
                ss << "        SHA256_STEP(a, b, c, d, e, f, g, h, SHA256_K[" << i << "] + w[" << i << "]);\n";
            if (flat) {
                for (int i = 16; i < 60; ++i) {
                    const int j0 = i & 15, j2 = (i - 2) & 15, j7 = (i - 7) & 15, j15 = (i - 15) & 15;
                    ss << "        { const u32 wi = w[" << j0 << "] + sha256_small_sigma1(w[" << j2
                       << "]) + w[" << j7 << "] + sha256_small_sigma0(w[" << j15 << "]); w[" << j0
                       << "] = wi; SHA256_STEP(a, b, c, d, e, f, g, h, SHA256_K[" << i << "] + wi); }\n";
                }
            } else {
                ss << "        #pragma unroll\n"
                   << "        for (int i = 16; i < 60; i++) {\n"
                   << "            const u32 wi = w[i & 15] + sha256_small_sigma1(w[(i - 2) & 15]) +\n"
                   << "                           w[(i - 7) & 15] + sha256_small_sigma0(w[(i - 15) & 15]);\n"
                   << "            w[i & 15] = wi;\n"
                   << "            SHA256_STEP(a, b, c, d, e, f, g, h, SHA256_K[i] + wi);\n"
                   << "        }\n";
            }
            ss << "        const u32 w60 = w[12] + sha256_small_sigma1(w[10]) + w[5] + sha256_small_sigma0(w[13]);\n"
               << "        w[12] = w60;\n"
               << "        const u32 t1_60 = h + sha256_big_sigma1(e) + sha256_ch(e, f, g) + SHA256_K[60] + w60;\n";
            emit_r60_gate("        ", "st[7]");
            ss << "        {\n"
               << "            const u32 t2_60 = sha256_big_sigma0(a) + sha256_maj(a, b, c);\n"
               << (metal ? "            _bc = a ^ b;\n" : "")
               << "            h = g; g = f; f = e; e = d + t1_60; d = c; c = b; b = a; a = t1_60 + t2_60;\n"
               << "        }\n";
            for (int i = 61; i < 64; ++i) {
                const int j0 = i & 15, j2 = (i - 2) & 15, j7 = (i - 7) & 15, j15 = (i - 15) & 15;
                ss << "        { const u32 wi = w[" << j0 << "] + sha256_small_sigma1(w[" << j2
                   << "]) + w[" << j7 << "] + sha256_small_sigma0(w[" << j15 << "]); w[" << j0
                   << "] = wi; SHA256_STEP(a, b, c, d, e, f, g, h, SHA256_K[" << i << "] + wi); }\n";
            }
        }
        const std::string match_guard = use_r60 ? "pass_r60" : "has_lane";
        ss << "        st[0] += a; st[1] += b; st[2] += c; st[3] += d;\n"
           << "        st[4] += e; st[5] += f; st[6] += g; st[7] += h;\n"
           << "        if (" << match_guard
           << " && check_full(st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7])) {\n"
           << "            " << (flat ? "record_match(off);" : "record_match(out, off);") << "\n"
           << "        }\n";
    }

    if (vulkan) {
        ss << R"GLSL(
        if (off > 0xFFFFFFFFu - stride) break;
        off += stride;
    }
}
)GLSL";
    } else {
        ss << "    }\n}\n";
    }
    return ss.str();
}

// Metal's clang front end does not honor CUDA's `#pragma unroll` spelling. Without full
// unrolling, the rolling wA/wB arrays stay in thread-local memory and the schedule becomes a
// dynamic-index loop, which measured ~4.7x slower than the full-unroll path on M4 Pro.
static std::string rewrite_metal_unroll(std::string source) {
    const std::string cuda_pragma = "#pragma unroll";
    const std::string metal_pragma = "#pragma clang loop unroll(full)";
    for (size_t pos = 0; (pos = source.find(cuda_pragma, pos)) != std::string::npos;
         pos += metal_pragma.size()) {
        source.replace(pos, cuda_pragma.size(), metal_pragma);
    }
    return source;
}

std::string generate_fused_kernel(GpuBackendKind backend, uint32_t n_chunk,
                                  const CompiledPattern &compiled, bool vulkan_subgroup,
                                  bool prefer_2way_ilp) {
    if (compiled.sha256) {
        // `n_chunk == 1`, `n_chunk == 2`, and `n_chunk > 2` emit specialized 1-block, 2-block
        // (`b1_wk`), and multi-block PQC pipelines respectively, so `n_chunk` is the cache key.
        if (n_chunk < 1 || n_chunk > kMaxSha256Blocks)
            throw std::runtime_error("SHA-256 (v6/v5/PQC) patterns require n_chunk 1..48");
        KernelDialect d = dialect_of(backend);
        if (d.vulkan && vulkan_subgroup)
            d.ballot = true;
        std::string source = generate_sha256_fused_kernel(d, compiled, n_chunk);
        return backend == GpuBackendKind::Metal ? rewrite_metal_unroll(std::move(source))
                                               : std::move(source);
    }

    if (n_chunk < 1 || n_chunk > 11)
        throw std::runtime_error("invalid n_chunk for fused kernel generation");

    KernelDialect d = dialect_of(backend);
    const bool metal = d.metal;
    const bool vulkan = d.vulkan;
    const bool slang = d.slang;
    const bool flat = vulkan || slang;
    // Vulkan only has a subgroup ballot when the device advertises BASIC subgroup ops and the
    // caller explicitly enables it; otherwise keep the portable full-80-round kernel.
    if (vulkan && vulkan_subgroup)
        d.ballot = true;
    // 64-bit literal suffix: MSL has no `unsigned long long` (`ulong` is the 64-bit type);
    // GLSL has no 64-bit arithmetic at all, hence the pure 32-bit loop.
    const std::string U = d.u64_suffix;
    const uint32_t n_extra = n_chunk - 1;
    std::ostringstream ss;

    if (metal) {
        ss << R"MSL(
#include <metal_stdlib>
using namespace metal;

typedef unsigned int u32;
typedef ulong u64;

static inline u32 rotl32(u32 x, u32 n) {
    return rotate(x, n);
}

// MSL has no LOP3 intrinsic; these boolean forms fold to the same 3-input logic.
static inline u32 lop3_ch(u32 b, u32 c, u32 d) {
    return d ^ (b & (c ^ d));
}

static inline u32 lop3_xor3(u32 a, u32 b, u32 c) {
    return a ^ b ^ c;
}

static inline u32 lop3_maj(u32 b, u32 c, u32 d) {
    return (b & c) | (b & d) | (c & d);
}

// SIMD-group-wide convergence primitive used by the Round-75 Early-Exit.
static inline bool warp_all(bool cond) {
    return simd_all(cond);
}

constant constexpr u32 SHA1_K0 = 0x5A827999u;
constant constexpr u32 SHA1_K1 = 0x6ED9EBA1u;
constant constexpr u32 SHA1_K2 = 0x8F1BBCDCu;
constant constexpr u32 SHA1_K3 = 0xCA62C1D6u;
constant constexpr u32 SHA1_IV0 = 0x67452301u;
constant constexpr u32 SHA1_IV1 = 0xEFCDAB89u;
constant constexpr u32 SHA1_IV2 = 0x98BADCFEu;
constant constexpr u32 SHA1_IV3 = 0x10325476u;
constant constexpr u32 SHA1_IV4 = 0xC3D2E1F0u;
constant constexpr u32 MAX_MATCHES = 64u;

struct MatchBuffer {
    atomic_uint count;
    uint offsets[MAX_MATCHES];
};

struct Chunk0Args {
    u32 r1_base, r2_base, c3, d3, r3_ek, r4_ek, r5_ek;
    u32 wk_6_15[10];
    u32 wbase_16_79[64];
};

struct ExtraChunkArgs {
    u32 wk[80];
};

// Must stay layout-identical to the `c0 + extra[]` prefix of Sha1KeyPrecomp.
struct KernelJobArgs {
    Chunk0Args c0;
)MSL";
    } else if (vulkan) {
        ss << R"GLSL(
#version 450
)GLSL";
        if (vulkan_subgroup)
            ss << "#extension GL_KHR_shader_subgroup_vote : require\n";
        ss << R"GLSL(
#define u32 uint

layout(local_size_x_id = 0) in;

const u32 MAX_MATCHES = 64u;

const u32 SHA1_K0 = 0x5A827999u;
const u32 SHA1_K1 = 0x6ED9EBA1u;
const u32 SHA1_K2 = 0x8F1BBCDCu;
const u32 SHA1_K3 = 0xCA62C1D6u;
const u32 SHA1_IV0 = 0x67452301u;
const u32 SHA1_IV1 = 0xEFCDAB89u;
const u32 SHA1_IV2 = 0x98BADCFEu;
const u32 SHA1_IV3 = 0x10325476u;
const u32 SHA1_IV4 = 0xC3D2E1F0u;

struct Chunk0Args {
    u32 r1_base, r2_base, c3, d3, r3_ek, r4_ek, r5_ek;
    u32 wk_6_15[10];
    u32 wbase_16_79[64];
};

struct ExtraChunkArgs {
    u32 wk[80];
};

// std430 SSBO layout, layout-identical to the `c0 + extra[]` prefix of Sha1KeyPrecomp.
struct KernelJobArgs {
    Chunk0Args c0;
)GLSL";
        if (n_extra > 0)
            ss << "    ExtraChunkArgs extra[" << n_extra << "];\n";
        ss << R"GLSL(
};

// 8-byte push constant: base_time + window size.
layout(push_constant) uniform PushConstants {
    u32 base_time;
    u32 total_offsets;
} params;

layout(set = 0, binding = 0) readonly buffer JobBuffer { KernelJobArgs job; };
layout(set = 0, binding = 1) buffer MatchBufferBlock { u32 count; u32 offsets[MAX_MATCHES]; } out_buf;

// GLSL has no LOP3 intrinsic; these boolean forms fold to the same 3-input logic.
u32 rotl32(u32 x, u32 n) {
    return (x << n) | (x >> (32u - n));
}

u32 lop3_ch(u32 b, u32 c, u32 d) {
    return d ^ (b & (c ^ d));
}

u32 lop3_xor3(u32 a, u32 b, u32 c) {
    return a ^ b ^ c;
}

u32 lop3_maj(u32 b, u32 c, u32 d) {
    return (b & c) | (b & d) | (c & d);
}
)GLSL";
        if (vulkan_subgroup)
            ss << "\n// Subgroup-wide convergence primitive used by the Round-75 Early-Exit.\n"
                  "bool warp_all(bool cond) { return subgroupAll(cond); }\n";
    } else if (slang) {
        ss << R"SLANG(
typedef uint u32;
typedef uint64_t u64;

[ForceInline] u32 rotl32(u32 x, u32 n) {
    return (x << n) | (x >> (32u - n));
}

[ForceInline] u32 lop3_ch(u32 b, u32 c, u32 d) {
    return d ^ (b & (c ^ d));
}

[ForceInline] u32 lop3_xor3(u32 a, u32 b, u32 c) {
    return a ^ b ^ c;
}

[ForceInline] u32 lop3_maj(u32 b, u32 c, u32 d) {
    return (b & c) | (b & d) | (c & d);
}

[ForceInline] bool warp_all(bool cond) {
    return WaveActiveAllTrue(cond);
}

static const u32 SHA1_K0 = 0x5A827999u;
static const u32 SHA1_K1 = 0x6ED9EBA1u;
static const u32 SHA1_K2 = 0x8F1BBCDCu;
static const u32 SHA1_K3 = 0xCA62C1D6u;
static const u32 SHA1_IV0 = 0x67452301u;
static const u32 SHA1_IV1 = 0xEFCDAB89u;
static const u32 SHA1_IV2 = 0x98BADCFEu;
static const u32 SHA1_IV3 = 0x10325476u;
static const u32 SHA1_IV4 = 0xC3D2E1F0u;
static const u32 MAX_MATCHES = 64u;

struct MatchBuffer {
    u32 count;
    u32 offsets[MAX_MATCHES];
};

struct Chunk0Args {
    u32 r1_base, r2_base, c3, d3, r3_ek, r4_ek, r5_ek;
    u32 wk_6_15[10];
    u32 wbase_16_79[64];
};

struct ExtraChunkArgs {
    u32 wk[80];
};

struct KernelJobArgs {
    Chunk0Args c0;
)SLANG";
    } else {
        ss << R"CUDA(
typedef unsigned int u32;
typedef unsigned long long u64;

#ifndef CPU_SHIM_MODE
)CUDA";
#if !GPG_CUDA_USE_FUNNEL
        ss << R"CUDA(__device__ __forceinline__ u32 rotl32(u32 x, u32 n) {
    return (x << n) | (x >> (32u - n));
}
)CUDA";
#else
        ss << R"CUDA(__device__ __forceinline__ u32 rotl32(u32 x, u32 n) {
    return __funnelshift_l(x, x, n);
}
)CUDA";
#endif
#if !GPG_CUDA_USE_LOP3
        ss << R"CUDA(
// Ablation: portable boolean forms instead of inline LOP3 PTX.
__device__ __forceinline__ u32 lop3_ch(u32 b, u32 c, u32 d) {
    return d ^ (b & (c ^ d));
}

__device__ __forceinline__ u32 lop3_xor3(u32 a, u32 b, u32 c) {
    return a ^ b ^ c;
}

__device__ __forceinline__ u32 lop3_maj(u32 b, u32 c, u32 d) {
    return (b & c) | (b & d) | (c & d);
}
)CUDA";
#else
        ss << R"CUDA(
// Inline PTX LOP3.B32: 1-cycle arbitrary 3-input bitwise logic on Pascal/Volta/Turing/Ampere/Ada/Blackwell.
// Keeping this as inline PTX also prevents ptxas on Pascal (sm_61) from folding `e + wk + f` into
// half-rate `IADD3` (64 ops/clk/SM vs full-rate 128 ops/clk/SM `IADD`, measured -6.5% on GTX 1080 Ti).
__device__ __forceinline__ u32 lop3_ch(u32 b, u32 c, u32 d) {
    u32 r;
    asm("lop3.b32 %0, %1, %2, %3, 0xca;" : "=r"(r) : "r"(b), "r"(c), "r"(d));
    return r;
}

__device__ __forceinline__ u32 lop3_xor3(u32 a, u32 b, u32 c) {
    u32 r;
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ u32 lop3_maj(u32 b, u32 c, u32 d) {
    u32 r;
    asm("lop3.b32 %0, %1, %2, %3, 0xe8;" : "=r"(r) : "r"(b), "r"(c), "r"(d));
    return r;
}
)CUDA";
#endif
        ss << R"CUDA(
#endif

// Warp/SIMD-group-wide convergence primitive used by the Round-75 Early-Exit.
__device__ __forceinline__ bool warp_all(bool cond) {
    return __all_sync(0xffffffffu, cond);
}

static constexpr u32 SHA1_K0 = 0x5A827999u;
static constexpr u32 SHA1_K1 = 0x6ED9EBA1u;
static constexpr u32 SHA1_K2 = 0x8F1BBCDCu;
static constexpr u32 SHA1_K3 = 0xCA62C1D6u;
static constexpr u32 SHA1_IV0 = 0x67452301u;
static constexpr u32 SHA1_IV1 = 0xEFCDAB89u;
static constexpr u32 SHA1_IV2 = 0x98BADCFEu;
static constexpr u32 SHA1_IV3 = 0x10325476u;
static constexpr u32 SHA1_IV4 = 0xC3D2E1F0u;
static constexpr u32 MAX_MATCHES = 64u;

struct MatchBuffer {
    u32 count;
    u32 offsets[MAX_MATCHES];
};

struct Chunk0Args {
    u32 r1_base, r2_base, c3, d3, r3_ek, r4_ek, r5_ek;
    u32 wk_6_15[10];
    u32 wbase_16_79[64];
};

struct ExtraChunkArgs {
    u32 wk[80];
};

struct KernelJobArgs {
    Chunk0Args c0;
)CUDA";
    }

    if (!vulkan) {
        if (n_extra > 0) {
            ss << "    ExtraChunkArgs extra[" << n_extra << "];\n";
        }
        ss << "};\n\n";
    }
    if (metal) {
        // Host-side DispatchParams: base_time + window size + Apple GPU mul-pipe constants (buffer 1).
        ss << "struct DispatchParams {\n    u32 base_time;\n    u32 total_offsets;\n"
              "    u32 m30;\n    u32 m26;\n    u32 m29;\n};\n\n";
    } else if (slang) {
        ss << R"SLANG(struct DispatchParams {
    u32 base_time;
    u32 total_offsets;
    u32 grid_stride;
};

StructuredBuffer<KernelJobArgs> job_buf;
ConstantBuffer<DispatchParams> params;
RWStructuredBuffer<MatchBuffer> out_buf;

)SLANG";
    }

    // Emit SWAR pattern matching functions in the requested dialect
    ss << generate_match_functions(d.kind, compiled) << "\n";

    // Helper macros for dual-lane (2-way ILP) SHA-1 rounds. The `do { ... } while(...)` tail is
    // dialect-specific: GLSL/Slang require a boolean condition, C-family accepts `while(0)`.
    ss << sha1_round_macros(flat ? "while(false)" : "while(0)");

    if (metal) {
        ss << R"MSL(
static inline void record_match(device MatchBuffer *out, u32 offset) {
    uint slot = atomic_fetch_add_explicit(&out->count, 1u, memory_order_relaxed);
    if (slot < MAX_MATCHES) {
        out->offsets[slot] = offset;
    }
}

kernel void sha1_vanity_fused(constant const KernelJobArgs &job [[buffer(0)]],
                              constant const DispatchParams &params [[buffer(1)]],
                              device MatchBuffer *out [[buffer(2)]],
                              uint gid [[thread_position_in_grid]],
                              uint gstride [[threads_per_grid]]) {
    const u32 base_time = params.base_time;
    const u32 total_offsets = params.total_offsets;
    const u32 tid = gid;
    const u32 stride = gstride;
)MSL";
    } else if (vulkan) {
        ss << R"GLSL(
void record_match(u32 offset) {
    // std430 SSBO atomic; atomicAdd returns the pre-increment count.
    u32 slot = atomicAdd(out_buf.count, 1u);
    if (slot < MAX_MATCHES) {
        out_buf.offsets[slot] = offset;
    }
}

)GLSL";
        ss << (vulkan_subgroup
                   ? "// Round-75 early exit uses GL_KHR_shader_subgroup_vote's subgroupAll.\n"
                   : "// No Round-75 early exit: extension-free, full 80 rounds.\n");
        ss << R"GLSL(
void main() {
    const u32 base_time = params.base_time;
    const u32 total_offsets = params.total_offsets;
    const u32 tid = gl_GlobalInvocationID.x;
    const u32 stride = gl_WorkGroupSize.x * gl_NumWorkGroups.x;
)GLSL";
    } else if (slang) {
        ss << R"SLANG(
[ForceInline] void record_match(u32 offset) {
    u32 slot;
    InterlockedAdd(out_buf[0].count, 1u, slot);
    if (slot < MAX_MATCHES) {
        out_buf[0].offsets[slot] = offset;
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    const KernelJobArgs job = job_buf[0];
    const u32 base_time = params.base_time;
    const u32 total_offsets = params.total_offsets;
    const u32 tid = dispatchThreadID.x;
    const u32 stride = params.grid_stride;
)SLANG";
    } else {
        ss << R"CUDA(
__device__ __forceinline__ void record_match(MatchBuffer *out, u32 offset) {
    u32 slot = atomicAdd(&out->count, 1u);
    if (slot < MAX_MATCHES) {
        out->offsets[slot] = offset;
    }
}

extern "C" __global__
void sha1_vanity_fused(const KernelJobArgs job, u32 base_time, u32 total_offsets, MatchBuffer *out) {
    const u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 stride = gridDim.x * blockDim.x;
)CUDA";
    }

    // Field accessors: each dialect reaches the job / extra-chunk / output structs through its
    // own prefix (CUDA/MSL/GLSL "job."), so the body below is emitted once.
    auto c0f = [&](const std::string &field) { return d.job("c0." + field); };
    auto wbase = [&](int idx) { return d.job("c0.wbase_16_79[" + std::to_string(idx) + "]"); };
    auto wk6_15 = [&](const char *i) { return d.job("c0.wk_6_15[") + i + "]"; };
    const std::string extra_wk = d.job("extra[ch].wk[i]");
    const std::string last_wk_prefix =
        d.inline_last_extra ? d.job("extra[" + std::to_string(n_extra - 1) + "].wk[")
                            : d.last("wk[");
    auto last_wk = [&](const char *i) { return last_wk_prefix + i + "]"; };
    auto match_call = [&](const char *off) {
        return flat ? std::string("record_match(") + off + ")"
                    : std::string("record_match(out, ") + off + ")";
    };
    // Explicit round emission for Vulkan/Slang (avoids `#pragma unroll` dependency).
    auto emit_vulkan_last_rounds = [&](int start, int end, const char *macro, int indent) {
        if (!flat)
            return false;
        const std::string pad(static_cast<size_t>(indent), ' ');
        for (int i = start; i < end; ++i) {
            const std::string wi = last_wk_prefix + std::to_string(i) + "]";
            ss << pad << macro << "(" << wi << ", " << wi << ");\n";
        }
        return true;
    };
    auto emit_vulkan_wk_rounds = [&](int start, int end, int indent) {
        if (!flat)
            return false;
        const std::string pad(static_cast<size_t>(indent), ' ');
        for (int i = start; i < end; ++i) {
            const std::string wk = wk6_15(std::to_string(i).c_str());
            ss << pad << "RND0_2(" << wk << ", " << wk << ");\n";
        }
        return true;
    };
    auto emit_vulkan_extra_rounds = [&](int start, int end, const char *macro, int indent) {
        if (!flat)
            return false;
        const std::string pad(static_cast<size_t>(indent), ' ');
        for (int i = start; i < end; ++i) {
            const std::string wk = d.job("extra[ch].wk[" + std::to_string(i) + "]");
            ss << pad << macro << "(" << wk << ", " << wk << ");\n";
        }
        return true;
    };
    // Emit the Round-75 candidate gate: a warp ballot or a per-thread branch. The latter does not
    // require uniform warp trip counts and is the ablation alternative to the ballot path.
    auto emit_early_exit_skip = [&](int indent) {
        const std::string pad(static_cast<size_t>(indent), ' ');
#if GPG_EARLY_EXIT_MODE == 3
        if (vulkan) {
            ss << pad << "if (!(passA || passB)) {\n"
               << pad << "    if (pairA > 0xFFFFFFFFu - step) break;\n"
               << pad << "    pairA += step;\n"
               << pad << "    continue;\n"
               << pad << "}\n";
        } else {
            ss << pad << "if (!(passA || passB)) continue;\n";
        }
#else
        if (vulkan) {
            // Vulkan keeps the increment in the loop body, so `continue` must advance pairA here;
            // otherwise the subgroup loops forever on the skip path.
            ss << pad << "if (warp_all(!(passA || passB))) {\n"
               << pad << "    if (pairA > 0xFFFFFFFFu - step) break;\n"
               << pad << "    pairA += step;\n"
               << pad << "    continue;\n"
               << pad << "}\n";
        } else {
            ss << pad << "if (warp_all(!(passA || passB))) continue;\n";
        }
#endif
    };

    ss << R"K(
    // 2-way ILP grid-stride loop: each iteration evaluates two independent timestamps (offA, offB)
    // simultaneously to hide ALU dependency latency on Ampere (sm_86) and saturate unified INT32
    // pipelines on Blackwell (sm_120).
    // Use 64-bit outer loop counters so total_offsets up to UINT32_MAX never overflows loop_end or step.
)K";
    if (vulkan) {
        ss << "    // GLSL 4.50: pure 32-bit counters (no int64 extension); the loop tail breaks\n"
              "    // before offA += step could wrap around 2^32.\n";
    } else {
        ss << "    // Round loop_end up to a multiple of 64 (32 lanes * 2 ILP) so all 32 lanes of every\n"
              "    // warp/SIMD group stay converged on the final iteration (required for warp-wide\n"
              "    // __all_sync / simd_all).\n";
    }
    if (d.kind == GpuBackendKind::Cuda && !prefer_2way_ilp) {
        // Experimental 4-way ILP Chunk 0 (t ^ {0,1,2,3}) + split 2x2 extra/final chunks.
        // Amortizes Lane-A's GF(2) schedule over 4 hashes while keeping Chunk 1 register pressure low.
        ss << "\n    const u32 align_skip   = (3u - (base_time & 3u)) & 3u;\n"
           << "    const u32 base_aligned = base_time | 3u;\n"
           << "    const u64 total64      = (u64)total_offsets + (u64)align_skip;\n"
           << "    const u64 loop_end     = (total64 + 127ULL) & ~127ULL;\n"
           << "    const u64 step         = (u64)stride * 4ULL;\n"
           << "    for (u64 q64 = (u64)tid * 4ULL; q64 < loop_end; q64 += step) {\n"
           << "        const u32 tA = (q64 < total64) ? (base_aligned - (u32)q64) : base_aligned;\n"
           << "\n        // --- Chunk 0 (4-way ILP: tA, tA^1, tA^2, tA^3) ---\n"
           << "        const u32 a2A = " << c0f("r1_base") << " + tA, a2B = a2A - 1u, a2C = a2A - 2u, a2D = a2A - 3u;\n"
           << "        const u32 a3A = rotl32(a2A, 5u) + " << c0f("r2_base") << ";\n"
           << "        const u32 a3B = rotl32(a2B, 5u) + " << c0f("r2_base") << ";\n"
           << "        const u32 a3C = rotl32(a2C, 5u) + " << c0f("r2_base") << ";\n"
           << "        const u32 a3D = rotl32(a2D, 5u) + " << c0f("r2_base") << ";\n"
           << "        const u32 a4A = rotl32(a3A, 5u) + lop3_ch(a2A, " << c0f("c3") << ", " << c0f("d3") << ") + " << c0f("r3_ek") << ";\n"
           << "        const u32 a4B = rotl32(a3B, 5u) + lop3_ch(a2B, " << c0f("c3") << ", " << c0f("d3") << ") + " << c0f("r3_ek") << ";\n"
           << "        const u32 a4C = rotl32(a3C, 5u) + lop3_ch(a2C, " << c0f("c3") << ", " << c0f("d3") << ") + " << c0f("r3_ek") << ";\n"
           << "        const u32 a4D = rotl32(a3D, 5u) + lop3_ch(a2D, " << c0f("c3") << ", " << c0f("d3") << ") + " << c0f("r3_ek") << ";\n"
           << "        const u32 c4A = rotl32(a2A, 30u), c4B = rotl32(a2B, 30u), c4C = rotl32(a2C, 30u), c4D = rotl32(a2D, 30u);\n"
           << "        const u32 a5A = rotl32(a4A, 5u) + lop3_ch(a3A, c4A, " << c0f("c3") << ") + " << c0f("r4_ek") << ";\n"
           << "        const u32 a5B = rotl32(a4B, 5u) + lop3_ch(a3B, c4B, " << c0f("c3") << ") + " << c0f("r4_ek") << ";\n"
           << "        const u32 a5C = rotl32(a4C, 5u) + lop3_ch(a3C, c4C, " << c0f("c3") << ") + " << c0f("r4_ek") << ";\n"
           << "        const u32 a5D = rotl32(a4D, 5u) + lop3_ch(a3D, c4D, " << c0f("c3") << ") + " << c0f("r4_ek") << ";\n"
           << "        const u32 c5A = rotl32(a3A, 30u), c5B = rotl32(a3B, 30u), c5C = rotl32(a3C, 30u), c5D = rotl32(a3D, 30u);\n"
           << "        u32 aA = rotl32(a5A, 5u) + lop3_ch(a4A, c5A, c4A) + " << c0f("r5_ek") << ";\n"
           << "        u32 aB = rotl32(a5B, 5u) + lop3_ch(a4B, c5B, c4B) + " << c0f("r5_ek") << ";\n"
           << "        u32 aC = rotl32(a5C, 5u) + lop3_ch(a4C, c5C, c4C) + " << c0f("r5_ek") << ";\n"
           << "        u32 aD = rotl32(a5D, 5u) + lop3_ch(a4D, c5D, c4D) + " << c0f("r5_ek") << ";\n"
           << "        u32 bA = a5A, cA = rotl32(a4A, 30u), dA = c5A, eA = c4A;\n"
           << "        u32 bB = a5B, cB = rotl32(a4B, 30u), dB = c5B, eB = c4B;\n"
           << "        u32 bC = a5C, cC = rotl32(a4C, 30u), dC = c5C, eC = c4C;\n"
           << "        u32 bD = a5D, cD = rotl32(a4D, 30u), dD = c5D, eD = c4D;\n"
           << "        #pragma unroll\n"
           << "        for (int i = 0; i < 10; i++) {\n"
           << "            u32 wk = " << wk6_15("i") << ";\n"
           << "            RND0_4(wk, wk, wk, wk);\n"
           << "        }\n";

        auto emit_gf2_rnd4 = [&](const char *macro, const char *kconst, const std::string &wA_expr,
                                 uint32_t d1) {
            if (d1 == 0u) {
                ss << "        " << macro << "(" << wA_expr << ", " << wA_expr << ", "
                   << wA_expr << ", " << wA_expr << ");\n";
            } else {
                const uint32_t d2 = (d1 << 1) | (d1 >> 31);
                const uint32_t d3 = d1 ^ d2;
                ss << "        { const u32 _wA = " << wA_expr << "; " << macro
                   << "(_wA + " << kconst
                   << ", (_wA ^ " << hex32(d1) << ") + " << kconst
                   << ", (_wA ^ " << hex32(d2) << ") + " << kconst
                   << ", (_wA ^ " << hex32(d3) << ") + " << kconst << "); }\n";
            }
        };

        emit_gf2_rnd4("RND0_4", "SHA1_K0", wbase(0), 0u);
        emit_gf2_rnd4("RND0_4", "SHA1_K0", "(" + wbase(1) + " ^ rotl32(tA, 1u))", 0x00000002u);
        emit_gf2_rnd4("RND0_4", "SHA1_K0", wbase(2), 0u);
        emit_gf2_rnd4("RND0_4", "SHA1_K0", wbase(3), 0u);
        ss << "        const u32 r2A = rotl32(tA, 2u);\n";
        emit_gf2_rnd4("RND1_4", "SHA1_K1", "(" + wbase(4) + " ^ r2A)", 0x00000004u);
        emit_gf2_rnd4("RND1_4", "SHA1_K1", wbase(5), 0u);
        emit_gf2_rnd4("RND1_4", "SHA1_K1", wbase(6), 0u);
        ss << "        const u32 r3A = rotl32(tA, 3u);\n";
        emit_gf2_rnd4("RND1_4", "SHA1_K1", "(" + wbase(7) + " ^ r3A)", 0x00000008u);
        emit_gf2_rnd4("RND1_4", "SHA1_K1", wbase(8), 0u);
        emit_gf2_rnd4("RND1_4", "SHA1_K1", "(" + wbase(9) + " ^ r2A)", 0x00000004u);
        ss << "        const u32 r4A = rotl32(tA, 4u);\n";
        emit_gf2_rnd4("RND1_4", "SHA1_K1", "(" + wbase(10) + " ^ r4A)", 0x00000010u);
        emit_gf2_rnd4("RND1_4", "SHA1_K1", wbase(11), 0u);
        emit_gf2_rnd4("RND1_4", "SHA1_K1", wbase(12), 0u);
        ss << "        const u32 r5A = rotl32(tA, 5u);\n";
        emit_gf2_rnd4("RND1_4", "SHA1_K1", "(" + wbase(13) + " ^ r5A)", 0x00000020u);
        emit_gf2_rnd4("RND1_4", "SHA1_K1", wbase(14), 0u);
        emit_gf2_rnd4("RND1_4", "SHA1_K1", "lop3_xor3(" + wbase(15) + ", r2A, r4A)", 0x00000014u);
        ss << "        const u32 r6A = rotl32(tA, 6u);\n";
        emit_gf2_rnd4("RND1_4", "SHA1_K1", "(" + wbase(16) + " ^ r6A)", 0x00000040u);
        emit_gf2_rnd4("RND1_4", "SHA1_K1", "lop3_xor3(" + wbase(17) + ", r2A, r3A)", 0x0000000Cu);
        emit_gf2_rnd4("RND1_4", "SHA1_K1", wbase(18), 0u);
        ss << "        const u32 r7A = rotl32(tA, 7u);\n";
        emit_gf2_rnd4("RND1_4", "SHA1_K1", "(" + wbase(19) + " ^ r7A)", 0x00000080u);
        emit_gf2_rnd4("RND1_4", "SHA1_K1", "(" + wbase(20) + " ^ r4A)", 0x00000010u);
        ss << "        const u32 p4_6A = r4A ^ r6A;\n";
        emit_gf2_rnd4("RND1_4", "SHA1_K1", "(" + wbase(21) + " ^ p4_6A)", 0x00000050u);
        ss << "        const u32 r8A = rotl32(tA, 8u);\n";
        emit_gf2_rnd4("RND1_4", "SHA1_K1", "(" + wbase(22) + " ^ r8A)", 0x00000100u);
        emit_gf2_rnd4("RND1_4", "SHA1_K1", "(" + wbase(23) + " ^ r4A)", 0x00000010u);
        emit_gf2_rnd4("RND2_4", "SHA1_K2", wbase(24), 0u);
        emit_gf2_rnd4("RND2_4", "SHA1_K2", "lop3_xor3(" + wbase(25) + ", r4A, rotl32(tA, 9u))", 0x00000210u);
        emit_gf2_rnd4("RND2_4", "SHA1_K2", wbase(26), 0u);
        emit_gf2_rnd4("RND2_4", "SHA1_K2", "lop3_xor3(" + wbase(27) + ", r6A, r8A)", 0x00000140u);
        ss << "        const u32 r10A = rotl32(tA, 10u);\n";
        emit_gf2_rnd4("RND2_4", "SHA1_K2", "(" + wbase(28) + " ^ r10A)", 0x00000400u);
        emit_gf2_rnd4("RND2_4", "SHA1_K2", "(" + wbase(29) + " ^ lop3_xor3(r3A, r6A, r7A))", 0x000000C8u);
        emit_gf2_rnd4("RND2_4", "SHA1_K2", wbase(30), 0u);
        ss << "        const u32 r11A = rotl32(tA, 11u);\n";
        emit_gf2_rnd4("RND2_4", "SHA1_K2", "lop3_xor3(" + wbase(31) + ", r4A, r11A)", 0x00000810u);
        ss << "        const u32 p4_8A = r4A ^ r8A;\n";
        emit_gf2_rnd4("RND2_4", "SHA1_K2", "(" + wbase(32) + " ^ p4_8A)", 0x00000110u);
        emit_gf2_rnd4("RND2_4", "SHA1_K2", "lop3_xor3(" + wbase(33) + ", p4_8A, lop3_xor3(r3A, r5A, r10A))", 0x00000538u);
        ss << "        const u32 r12A = rotl32(tA, 12u);\n";
        emit_gf2_rnd4("RND2_4", "SHA1_K2", "(" + wbase(34) + " ^ r12A)", 0x00001000u);
        emit_gf2_rnd4("RND2_4", "SHA1_K2", "(" + wbase(35) + " ^ r8A)", 0x00000100u);
        emit_gf2_rnd4("RND2_4", "SHA1_K2", "(" + wbase(36) + " ^ p4_6A)", 0x00000050u);
        ss << "        const u32 r13A = rotl32(tA, 13u);\n";
        emit_gf2_rnd4("RND2_4", "SHA1_K2", "lop3_xor3(" + wbase(37) + ", p4_8A, r13A)", 0x00002110u);
        emit_gf2_rnd4("RND2_4", "SHA1_K2", wbase(38), 0u);
        emit_gf2_rnd4("RND2_4", "SHA1_K2", "(" + wbase(39) + " ^ lop3_xor3(r7A, r10A, r12A))", 0x00001480u);
        ss << "        const u32 r14A = rotl32(tA, 14u);\n";
        emit_gf2_rnd4("RND2_4", "SHA1_K2", "(" + wbase(40) + " ^ r14A)", 0x00004000u);
        emit_gf2_rnd4("RND2_4", "SHA1_K2", "lop3_xor3(" + wbase(41) + ", p4_6A, lop3_xor3(r7A, r10A, r11A))", 0x00000CD0u);
        emit_gf2_rnd4("RND2_4", "SHA1_K2", "(" + wbase(42) + " ^ r8A)", 0x00000100u);
        ss << "        const u32 r15A = rotl32(tA, 15u);\n";
        emit_gf2_rnd4("RND2_4", "SHA1_K2", "lop3_xor3(" + wbase(43) + ", p4_8A, r15A)", 0x00008110u);

        auto emit_c0_r60_75_4 = [&]() {
            ss << "        const u32 p8_12A = r8A ^ r12A;\n";
            emit_gf2_rnd4("RND1_4", "SHA1_K3", "(" + wbase(44) + " ^ p8_12A)", 0x00001100u);
            emit_gf2_rnd4("RND1_4", "SHA1_K3", "lop3_xor3(" + wbase(45) + ", p8_12A, lop3_xor3(r4A, r7A, r14A))", 0x00005190u);
            ss << "        const u32 r16A = rotl32(tA, 16u);\n";
            emit_gf2_rnd4("RND1_4", "SHA1_K3", "(" + wbase(46) + " ^ r16A)", 0x00010000u);
            ss << "        const u32 p46812A = p4_6A ^ p8_12A;\n";
            emit_gf2_rnd4("RND1_4", "SHA1_K3", "(" + wbase(47) + " ^ p46812A)", 0x00001150u);
            emit_gf2_rnd4("RND1_4", "SHA1_K3", "(" + wbase(48) + " ^ r8A)", 0x00000100u);
            emit_gf2_rnd4("RND1_4", "SHA1_K3", "lop3_xor3(" + wbase(49) + ", p46812A, r7A ^ rotl32(tA, 17u))", 0x000211D0u);
            emit_gf2_rnd4("RND1_4", "SHA1_K3", wbase(50), 0u);
            emit_gf2_rnd4("RND1_4", "SHA1_K3", "lop3_xor3(" + wbase(51) + ", r14A, r16A)", 0x00014000u);
            ss << "        const u32 r18A = rotl32(tA, 18u);\n";
            emit_gf2_rnd4("RND1_4", "SHA1_K3", "lop3_xor3(" + wbase(52) + ", r8A, r18A)", 0x00040100u);
            emit_gf2_rnd4("RND1_4", "SHA1_K3", "(" + wbase(53) + " ^ lop3_xor3(r11A, r14A, r15A))", 0x0000C800u);
            emit_gf2_rnd4("RND1_4", "SHA1_K3", wbase(54), 0u);
            emit_gf2_rnd4("RND1_4", "SHA1_K3", "lop3_xor3(" + wbase(55) + ", r12A, rotl32(tA, 19u))", 0x00081000u);
            ss << "        const u32 p12_16A = r12A ^ r16A;\n";
            emit_gf2_rnd4("RND1_4", "SHA1_K3", "(" + wbase(56) + " ^ p12_16A)", 0x00011000u);
            emit_gf2_rnd4("RND1_4", "SHA1_K3", "(lop3_xor3(" + wbase(57) + ", p12_16A, r18A) ^ lop3_xor3(r5A, r11A, r13A))", 0x00053820u);
            ss << "        const u32 r20A = rotl32(tA, 20u);\n";
            emit_gf2_rnd4("RND1_4", "SHA1_K3", "(" + wbase(58) + " ^ r20A)", 0x00100000u);
            emit_gf2_rnd4("RND1_4", "SHA1_K3", "lop3_xor3(" + wbase(59) + ", r8A, r16A)", 0x00010100u);
        };
        auto emit_c0_r76_79_4 = [&]() {
            emit_gf2_rnd4("RND1_4", "SHA1_K3", "(" + wbase(60) + " ^ lop3_xor3(r6A, r12A, r14A))", 0x00005040u);
            emit_gf2_rnd4("RND1_4", "SHA1_K3", "lop3_xor3(" + wbase(61) + ", p8_12A, lop3_xor3(r16A, r7A, rotl32(tA, 21u)))", 0x00211180u);
            emit_gf2_rnd4("RND1_4", "SHA1_K3", wbase(62), 0u);
            emit_gf2_rnd4("RND1_4", "SHA1_K3", "(lop3_xor3(" + wbase(63) + ", r7A, r8A) ^ lop3_xor3(r15A, r18A, r20A))", 0x00148180u);
        };

        if (n_extra == 0) {
            emit_c0_r60_75_4();
            if (compiled.can_early_exit_r75 && d.ballot) {
                ss << "        const bool hasA = (q64 >= (u64)align_skip) && (q64 < total64);\n"
                   << "        const bool hasB = (q64 + 1ULL >= (u64)align_skip) && (q64 + 1ULL < total64);\n"
                   << "        const bool hasC = (q64 + 2ULL >= (u64)align_skip) && (q64 + 2ULL < total64);\n"
                   << "        const bool hasD = (q64 + 3ULL < total64);\n"
                   << "        const u32 h4A_e = rotl32(aA, 30) + SHA1_IV4, h4B_e = rotl32(aB, 30) + SHA1_IV4;\n"
                   << "        const u32 h4C_e = rotl32(aC, 30) + SHA1_IV4, h4D_e = rotl32(aD, 30) + SHA1_IV4;\n"
                   << "        const bool passA = hasA && check_h4(h4A_e), passB = hasB && check_h4(h4B_e);\n"
                   << "        const bool passC = hasC && check_h4(h4C_e), passD = hasD && check_h4(h4D_e);\n"
                   << "        if (warp_all(!(passA || passB || passC || passD))) continue;\n";
                emit_c0_r76_79_4();
                ss << "        if (passA && check_full(aA + SHA1_IV0, bA + SHA1_IV1, cA + SHA1_IV2, dA + SHA1_IV3, h4A_e)) record_match(out, (u32)(q64 - (u64)align_skip));\n"
                   << "        if (passB && check_full(aB + SHA1_IV0, bB + SHA1_IV1, cB + SHA1_IV2, dB + SHA1_IV3, h4B_e)) record_match(out, (u32)(q64 + 1ULL - (u64)align_skip));\n"
                   << "        if (passC && check_full(aC + SHA1_IV0, bC + SHA1_IV1, cC + SHA1_IV2, dC + SHA1_IV3, h4C_e)) record_match(out, (u32)(q64 + 2ULL - (u64)align_skip));\n"
                   << "        if (passD && check_full(aD + SHA1_IV0, bD + SHA1_IV1, cD + SHA1_IV2, dD + SHA1_IV3, h4D_e)) record_match(out, (u32)(q64 + 3ULL - (u64)align_skip));\n";
            } else {
                emit_c0_r76_79_4();
                ss << "        const bool hasA = (q64 >= (u64)align_skip) && (q64 < total64);\n"
                   << "        const bool hasB = (q64 + 1ULL >= (u64)align_skip) && (q64 + 1ULL < total64);\n"
                   << "        const bool hasC = (q64 + 2ULL >= (u64)align_skip) && (q64 + 2ULL < total64);\n"
                   << "        const bool hasD = (q64 + 3ULL < total64);\n"
                   << "        if (hasA && check_full(aA + SHA1_IV0, bA + SHA1_IV1, cA + SHA1_IV2, dA + SHA1_IV3, eA + SHA1_IV4)) record_match(out, (u32)(q64 - (u64)align_skip));\n"
                   << "        if (hasB && check_full(aB + SHA1_IV0, bB + SHA1_IV1, cB + SHA1_IV2, dB + SHA1_IV3, eB + SHA1_IV4)) record_match(out, (u32)(q64 + 1ULL - (u64)align_skip));\n"
                   << "        if (hasC && check_full(aC + SHA1_IV0, bC + SHA1_IV1, cC + SHA1_IV2, dC + SHA1_IV3, eC + SHA1_IV4)) record_match(out, (u32)(q64 + 2ULL - (u64)align_skip));\n"
                   << "        if (hasD && check_full(aD + SHA1_IV0, bD + SHA1_IV1, cD + SHA1_IV2, dD + SHA1_IV3, eD + SHA1_IV4)) record_match(out, (u32)(q64 + 3ULL - (u64)align_skip));\n";
            }
        } else {
            emit_c0_r60_75_4();
            emit_c0_r76_79_4();
            auto h4_guard_is_selective = [&]() -> bool {
                if (!compiled.can_early_exit_r75 || compiled.sha256)
                    return false;
                // Sample deterministic random trailing words to verify check_h4 rejects >= 99.9%
                // of hashes (< ~1/1024 pass rate) before using the cold single-lane recompute path.
                // Guards against patterns like "^deadbeef.*0" that have high overall difficulty
                // but a weak h4 guard.
                uint64_t st = 0x9E3779B97F4A7C15ULL;
                int hits = 0;
                for (int i = 0; i < 4096; ++i) {
                    st += 0x9E3779B97F4A7C15ULL;
                    uint64_t z = st;
                    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                    const uint32_t hw = static_cast<uint32_t>(z ^ (z >> 31));
                    if (compiled.matches_last_word_cpu(hw) && ++hits > 4)
                        return false;
                }
                return true;
            };
            if (n_extra == 1 && d.ballot && h4_guard_is_selective()) {
                // Full 4-way ILP Chunk 1: add Chunk 0 IV in-place and retain ONLY h4A..h4D (4 regs
                // instead of 20), unlocking RND*_4 across all 76 rounds of Chunk 1 at 100% occupancy
                // (regs=40, lmem=0, occ_blocks=6 on sm_89) while halving Chunk 1 constant-memory
                // loads and warp_all ballots. Rare check_h4 hits recompute single-lane SHA-1 in-place
                // reading job directly from c[0x0] (zero local-memory spill).
                ss << "        aA += SHA1_IV0; bA += SHA1_IV1; cA += SHA1_IV2; dA += SHA1_IV3; eA += SHA1_IV4;\n"
                   << "        aB += SHA1_IV0; bB += SHA1_IV1; cB += SHA1_IV2; dB += SHA1_IV3; eB += SHA1_IV4;\n"
                   << "        aC += SHA1_IV0; bC += SHA1_IV1; cC += SHA1_IV2; dC += SHA1_IV3; eC += SHA1_IV4;\n"
                   << "        aD += SHA1_IV0; bD += SHA1_IV1; cD += SHA1_IV2; dD += SHA1_IV3; eD += SHA1_IV4;\n"
                   << "        const u32 h4A = eA, h4B = eB, h4C = eC, h4D = eD;\n"
                   << "        {\n"
                   << "            const ExtraChunkArgs &last = " << d.job("extra[0]") << ";\n"
                   << "            #pragma unroll\n"
                   << "            for (int i = 0; i < 20; i++) { u32 wk = " << last_wk("i") << "; RND0_4(wk, wk, wk, wk); }\n"
                   << "            #pragma unroll\n"
                   << "            for (int i = 20; i < 40; i++) { u32 wk = " << last_wk("i") << "; RND1_4(wk, wk, wk, wk); }\n"
                   << "            #pragma unroll\n"
                   << "            for (int i = 40; i < 60; i++) { u32 wk = " << last_wk("i") << "; RND2_4(wk, wk, wk, wk); }\n"
                   << "            #pragma unroll\n"
                   << "            for (int i = 60; i < 76; i++) { u32 wk = " << last_wk("i") << "; RND1_4(wk, wk, wk, wk); }\n"
                   << "            const bool hasA = (q64 >= (u64)align_skip) && (q64 < total64);\n"
                   << "            const bool hasB = (q64 + 1ULL >= (u64)align_skip) && (q64 + 1ULL < total64);\n"
                   << "            const bool hasC = (q64 + 2ULL >= (u64)align_skip) && (q64 + 2ULL < total64);\n"
                   << "            const bool hasD = (q64 + 3ULL < total64);\n"
                   << "            u32 mask = 0u;\n"
                   << "            if (hasA && check_h4(rotl32(aA, 30) + h4A)) mask |= 1u;\n"
                   << "            if (hasB && check_h4(rotl32(aB, 30) + h4B)) mask |= 2u;\n"
                   << "            if (hasC && check_h4(rotl32(aC, 30) + h4C)) mask |= 4u;\n"
                   << "            if (hasD && check_h4(rotl32(aD, 30) + h4D)) mask |= 8u;\n"
                   << "            if (!warp_all(mask == 0u)) {\n"
                   << "                #pragma unroll 1\n"
                   << "                for (u32 k = 0u; k < 4u; ++k) {\n"
                   << "                    if (((mask >> k) & 1u) == 0u) continue;\n"
                   << "                    const u32 ts = base_aligned - (u32)(q64 + (u64)k);\n"
                   << "                    const u32 s_a2 = " << c0f("r1_base") << " + ts;\n"
                   << "                    const u32 s_a3 = rotl32(s_a2, 5u) + " << c0f("r2_base") << ";\n"
                   << "                    const u32 s_a4 = rotl32(s_a3, 5u) + lop3_ch(s_a2, " << c0f("c3") << ", " << c0f("d3") << ") + " << c0f("r3_ek") << ";\n"
                   << "                    const u32 s_c4 = rotl32(s_a2, 30u);\n"
                   << "                    const u32 s_a5 = rotl32(s_a4, 5u) + lop3_ch(s_a3, s_c4, " << c0f("c3") << ") + " << c0f("r4_ek") << ";\n"
                   << "                    const u32 s_c5 = rotl32(s_a3, 30u);\n"
                   << "                    u32 sa = rotl32(s_a5, 5u) + lop3_ch(s_a4, s_c5, s_c4) + " << c0f("r5_ek") << ";\n"
                   << "                    u32 sb = s_a5, sc = rotl32(s_a4, 30u), sd = s_c5, se = s_c4;\n"
                   << "                    #pragma unroll 1\n"
                   << "                    for (int i = 0; i < 10; i++) { RND0_1(sa, sb, sc, sd, se, " << wk6_15("i") << "); }\n"
                   << "                    const u32 sr2 = rotl32(ts, 2u), sr3 = rotl32(ts, 3u), sr4 = rotl32(ts, 4u), sr5 = rotl32(ts, 5u);\n"
                   << "                    const u32 sr6 = rotl32(ts, 6u), sr7 = rotl32(ts, 7u), sr8 = rotl32(ts, 8u), sr10 = rotl32(ts, 10u);\n"
                   << "                    const u32 sr11 = rotl32(ts, 11u), sr12 = rotl32(ts, 12u), sr13 = rotl32(ts, 13u), sr14 = rotl32(ts, 14u);\n"
                   << "                    const u32 sr15 = rotl32(ts, 15u), sr16 = rotl32(ts, 16u), sr18 = rotl32(ts, 18u), sr20 = rotl32(ts, 20u);\n"
                   << "                    const u32 sp4_6 = sr4 ^ sr6, sp4_8 = sr4 ^ sr8, sp8_12 = sr8 ^ sr12, sp46812 = sp4_6 ^ sp8_12, sp12_16 = sr12 ^ sr16;\n"
                   << "                    RND0_1(sa, sb, sc, sd, se, " << wbase(0) << ");\n"
                   << "                    RND0_1(sa, sb, sc, sd, se, (" << wbase(1) << " ^ rotl32(ts, 1u)) + SHA1_K0);\n"
                   << "                    RND0_1(sa, sb, sc, sd, se, " << wbase(2) << ");\n"
                   << "                    RND0_1(sa, sb, sc, sd, se, " << wbase(3) << ");\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, (" << wbase(4) << " ^ sr2) + SHA1_K1);\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, " << wbase(5) << ");\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, " << wbase(6) << ");\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, (" << wbase(7) << " ^ sr3) + SHA1_K1);\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, " << wbase(8) << ");\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, (" << wbase(9) << " ^ sr2) + SHA1_K1);\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, (" << wbase(10) << " ^ sr4) + SHA1_K1);\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, " << wbase(11) << ");\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, " << wbase(12) << ");\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, (" << wbase(13) << " ^ sr5) + SHA1_K1);\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, " << wbase(14) << ");\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, lop3_xor3(" << wbase(15) << ", sr2, sr4) + SHA1_K1);\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, (" << wbase(16) << " ^ sr6) + SHA1_K1);\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, lop3_xor3(" << wbase(17) << ", sr2, sr3) + SHA1_K1);\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, " << wbase(18) << ");\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, (" << wbase(19) << " ^ sr7) + SHA1_K1);\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, (" << wbase(20) << " ^ sr4) + SHA1_K1);\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, (" << wbase(21) << " ^ sp4_6) + SHA1_K1);\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, (" << wbase(22) << " ^ sr8) + SHA1_K1);\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, (" << wbase(23) << " ^ sr4) + SHA1_K1);\n"
                   << "                    RND2_1(sa, sb, sc, sd, se, " << wbase(24) << ");\n"
                   << "                    RND2_1(sa, sb, sc, sd, se, lop3_xor3(" << wbase(25) << ", sr4, rotl32(ts, 9u)) + SHA1_K2);\n"
                   << "                    RND2_1(sa, sb, sc, sd, se, " << wbase(26) << ");\n"
                   << "                    RND2_1(sa, sb, sc, sd, se, lop3_xor3(" << wbase(27) << ", sr6, sr8) + SHA1_K2);\n"
                   << "                    RND2_1(sa, sb, sc, sd, se, (" << wbase(28) << " ^ sr10) + SHA1_K2);\n"
                   << "                    RND2_1(sa, sb, sc, sd, se, (" << wbase(29) << " ^ lop3_xor3(sr3, sr6, sr7)) + SHA1_K2);\n"
                   << "                    RND2_1(sa, sb, sc, sd, se, " << wbase(30) << ");\n"
                   << "                    RND2_1(sa, sb, sc, sd, se, lop3_xor3(" << wbase(31) << ", sr4, sr11) + SHA1_K2);\n"
                   << "                    RND2_1(sa, sb, sc, sd, se, (" << wbase(32) << " ^ sp4_8) + SHA1_K2);\n"
                   << "                    RND2_1(sa, sb, sc, sd, se, lop3_xor3(" << wbase(33) << ", sp4_8, lop3_xor3(sr3, sr5, sr10)) + SHA1_K2);\n"
                   << "                    RND2_1(sa, sb, sc, sd, se, (" << wbase(34) << " ^ sr12) + SHA1_K2);\n"
                   << "                    RND2_1(sa, sb, sc, sd, se, (" << wbase(35) << " ^ sr8) + SHA1_K2);\n"
                   << "                    RND2_1(sa, sb, sc, sd, se, (" << wbase(36) << " ^ sp4_6) + SHA1_K2);\n"
                   << "                    RND2_1(sa, sb, sc, sd, se, lop3_xor3(" << wbase(37) << ", sp4_8, sr13) + SHA1_K2);\n"
                   << "                    RND2_1(sa, sb, sc, sd, se, " << wbase(38) << ");\n"
                   << "                    RND2_1(sa, sb, sc, sd, se, (" << wbase(39) << " ^ lop3_xor3(sr7, sr10, sr12)) + SHA1_K2);\n"
                   << "                    RND2_1(sa, sb, sc, sd, se, (" << wbase(40) << " ^ sr14) + SHA1_K2);\n"
                   << "                    RND2_1(sa, sb, sc, sd, se, lop3_xor3(" << wbase(41) << ", sp4_6, lop3_xor3(sr7, sr10, sr11)) + SHA1_K2);\n"
                   << "                    RND2_1(sa, sb, sc, sd, se, (" << wbase(42) << " ^ sr8) + SHA1_K2);\n"
                   << "                    RND2_1(sa, sb, sc, sd, se, lop3_xor3(" << wbase(43) << ", sp4_8, sr15) + SHA1_K2);\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, (" << wbase(44) << " ^ sp8_12) + SHA1_K3);\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, lop3_xor3(" << wbase(45) << ", sp8_12, lop3_xor3(sr4, sr7, sr14)) + SHA1_K3);\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, (" << wbase(46) << " ^ sr16) + SHA1_K3);\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, (" << wbase(47) << " ^ sp46812) + SHA1_K3);\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, (" << wbase(48) << " ^ sr8) + SHA1_K3);\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, lop3_xor3(" << wbase(49) << ", sp46812, sr7 ^ rotl32(ts, 17u)) + SHA1_K3);\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, " << wbase(50) << ");\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, lop3_xor3(" << wbase(51) << ", sr14, sr16) + SHA1_K3);\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, lop3_xor3(" << wbase(52) << ", sr8, sr18) + SHA1_K3);\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, (" << wbase(53) << " ^ lop3_xor3(sr11, sr14, sr15)) + SHA1_K3);\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, " << wbase(54) << ");\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, lop3_xor3(" << wbase(55) << ", sr12, rotl32(ts, 19u)) + SHA1_K3);\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, (" << wbase(56) << " ^ sp12_16) + SHA1_K3);\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, (lop3_xor3(" << wbase(57) << ", sp12_16, sr18) ^ lop3_xor3(sr5, sr11, sr13)) + SHA1_K3);\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, (" << wbase(58) << " ^ sr20) + SHA1_K3);\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, lop3_xor3(" << wbase(59) << ", sr8, sr16) + SHA1_K3);\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, (" << wbase(60) << " ^ lop3_xor3(sr6, sr12, sr14)) + SHA1_K3);\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, lop3_xor3(" << wbase(61) << ", sp8_12, lop3_xor3(sr16, sr7, rotl32(ts, 21u))) + SHA1_K3);\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, " << wbase(62) << ");\n"
                   << "                    RND1_1(sa, sb, sc, sd, se, (lop3_xor3(" << wbase(63) << ", sr7, sr8) ^ lop3_xor3(sr15, sr18, sr20)) + SHA1_K3);\n"
                   << "                    const u32 sh0 = sa + SHA1_IV0, sh1 = sb + SHA1_IV1, sh2 = sc + SHA1_IV2, sh3 = sd + SHA1_IV3, sh4 = se + SHA1_IV4;\n"
                   << "                    sa = sh0; sb = sh1; sc = sh2; sd = sh3; se = sh4;\n"
                   << "                    #pragma unroll 1\n"
                   << "                    for (int i = 0; i < 20; i++) { RND0_1(sa, sb, sc, sd, se, " << last_wk("i") << "); }\n"
                   << "                    #pragma unroll 1\n"
                   << "                    for (int i = 20; i < 40; i++) { RND1_1(sa, sb, sc, sd, se, " << last_wk("i") << "); }\n"
                   << "                    #pragma unroll 1\n"
                   << "                    for (int i = 40; i < 60; i++) { RND2_1(sa, sb, sc, sd, se, " << last_wk("i") << "); }\n"
                   << "                    #pragma unroll 1\n"
                   << "                    for (int i = 60; i < 80; i++) { RND1_1(sa, sb, sc, sd, se, " << last_wk("i") << "); }\n"
                   << "                    if (check_full(sh0 + sa, sh1 + sb, sh2 + sc, sh3 + sd, sh4 + se))\n"
                   << "                        record_match(out, (u32)(q64 + (u64)k - (u64)align_skip));\n"
                   << "                }\n"
                   << "            }\n"
                   << "        }\n";
                ss << "    }\n}\n";
                return ss.str();
            }
            ss << "        u32 h0A = aA + SHA1_IV0, h1A = bA + SHA1_IV1, h2A = cA + SHA1_IV2, h3A = dA + SHA1_IV3, h4A = eA + SHA1_IV4;\n"
               << "        u32 h0B = aB + SHA1_IV0, h1B = bB + SHA1_IV1, h2B = cB + SHA1_IV2, h3B = dB + SHA1_IV3, h4B = eB + SHA1_IV4;\n"
               << "        u32 h0C = aC + SHA1_IV0, h1C = bC + SHA1_IV1, h2C = cC + SHA1_IV2, h3C = dC + SHA1_IV3, h4C = eC + SHA1_IV4;\n"
               << "        u32 h0D = aD + SHA1_IV0, h1D = bD + SHA1_IV1, h2D = cD + SHA1_IV2, h3D = dD + SHA1_IV3, h4D = eD + SHA1_IV4;\n";

            const std::string last_index = std::to_string(n_extra - 1);
            auto emit_extra_pair = [&](const char *s1, const char *s2, int k1, int k2) {
                ss << "        {\n"
                   << "            u32 ph0A = h0" << s1 << ", ph1A = h1" << s1 << ", ph2A = h2" << s1
                   << ", ph3A = h3" << s1 << ", ph4A = h4" << s1 << ";\n"
                   << "            u32 ph0B = h0" << s2 << ", ph1B = h1" << s2 << ", ph2B = h2" << s2
                   << ", ph3B = h3" << s2 << ", ph4B = h4" << s2 << ";\n";
                if (n_extra > 1) {
#if !GPG_UNROLL_EXTRA_CHUNKS
                    ss << "            #pragma unroll 1\n";
#else
                    ss << "            #pragma unroll\n";
#endif
                    ss << "            for (u32 ch = 0; ch < " << (n_extra - 1) << "u; ch++) {\n"
                       << "                u32 aA = ph0A, bA = ph1A, cA = ph2A, dA = ph3A, eA = ph4A;\n"
                       << "                u32 aB = ph0B, bB = ph1B, cB = ph2B, dB = ph3B, eB = ph4B;\n"
                       << "                #pragma unroll\n"
                       << "                for (int i = 0; i < 20; i++) { u32 wk = " << extra_wk << "; RND0_2(wk, wk); }\n"
                       << "                #pragma unroll\n"
                       << "                for (int i = 20; i < 40; i++) { u32 wk = " << extra_wk << "; RND1_2(wk, wk); }\n"
                       << "                #pragma unroll\n"
                       << "                for (int i = 40; i < 60; i++) { u32 wk = " << extra_wk << "; RND2_2(wk, wk); }\n"
                       << "                #pragma unroll\n"
                       << "                for (int i = 60; i < 80; i++) { u32 wk = " << extra_wk << "; RND1_2(wk, wk); }\n"
                       << "                ph0A += aA; ph1A += bA; ph2A += cA; ph3A += dA; ph4A += eA;\n"
                       << "                ph0B += aB; ph1B += bB; ph2B += cB; ph3B += dB; ph4B += eB;\n"
                       << "            }\n";
                }
                ss << "            const ExtraChunkArgs &last = " << d.job("extra[" + last_index + "]") << ";\n"
                   << "            u32 aA = ph0A, bA = ph1A, cA = ph2A, dA = ph3A, eA = ph4A;\n"
                   << "            u32 aB = ph0B, bB = ph1B, cB = ph2B, dB = ph3B, eB = ph4B;\n"
                   << "            #pragma unroll\n"
                   << "            for (int i = 0; i < 20; i++) { u32 wk = " << last_wk("i") << "; RND0_2(wk, wk); }\n"
                   << "            #pragma unroll\n"
                   << "            for (int i = 20; i < 40; i++) { u32 wk = " << last_wk("i") << "; RND1_2(wk, wk); }\n"
                   << "            #pragma unroll\n"
                   << "            for (int i = 40; i < 60; i++) { u32 wk = " << last_wk("i") << "; RND2_2(wk, wk); }\n";
                if (compiled.can_early_exit_r75 && d.ballot) {
                    ss << "            #pragma unroll\n"
                       << "            for (int i = 60; i < 76; i++) { u32 wk = " << last_wk("i") << "; RND1_2(wk, wk); }\n"
                       << "            const u32 h4A_e = rotl32(aA, 30) + ph4A;\n"
                       << "            const u32 h4B_e = rotl32(aB, 30) + ph4B;\n"
                       << "            const bool has1 = (q64 + " << k1 << "ULL >= (u64)align_skip) && (q64 + " << k1 << "ULL < total64);\n"
                       << "            const bool has2 = (q64 + " << k2 << "ULL >= (u64)align_skip) && (q64 + " << k2 << "ULL < total64);\n"
                       << "            const bool pass1 = has1 && check_h4(h4A_e);\n"
                       << "            const bool pass2 = has2 && check_h4(h4B_e);\n"
                       << "            if (!warp_all(!(pass1 || pass2))) {\n"
                       << "                #pragma unroll\n"
                       << "                for (int i = 76; i < 80; i++) { u32 wk = " << last_wk("i") << "; RND1_2(wk, wk); }\n"
                       << "                if (pass1 && check_full(ph0A + aA, ph1A + bA, ph2A + cA, ph3A + dA, h4A_e))\n"
                       << "                    record_match(out, (u32)(q64 + " << k1 << "ULL - (u64)align_skip));\n"
                       << "                if (pass2 && check_full(ph0B + aB, ph1B + bB, ph2B + cB, ph3B + dB, h4B_e))\n"
                       << "                    record_match(out, (u32)(q64 + " << k2 << "ULL - (u64)align_skip));\n"
                       << "            }\n";
                } else {
                    ss << "            #pragma unroll\n"
                       << "            for (int i = 60; i < 80; i++) { u32 wk = " << last_wk("i") << "; RND1_2(wk, wk); }\n"
                       << "            const bool has1 = (q64 + " << k1 << "ULL >= (u64)align_skip) && (q64 + " << k1 << "ULL < total64);\n"
                       << "            const bool has2 = (q64 + " << k2 << "ULL >= (u64)align_skip) && (q64 + " << k2 << "ULL < total64);\n"
                       << "            if (has1 && check_full(ph0A + aA, ph1A + bA, ph2A + cA, ph3A + dA, ph4A + eA))\n"
                       << "                record_match(out, (u32)(q64 + " << k1 << "ULL - (u64)align_skip));\n"
                       << "            if (has2 && check_full(ph0B + aB, ph1B + bB, ph2B + cB, ph3B + dB, ph4B + eB))\n"
                       << "                record_match(out, (u32)(q64 + " << k2 << "ULL - (u64)align_skip));\n";
                }
                ss << "        }\n";
            };
            emit_extra_pair("A", "B", 0, 1);
            emit_extra_pair("C", "D", 2, 3);
        }
        ss << "    }\n}\n";
        return ss.str();
    }

    if (vulkan) {
        ss << R"GLSL(
    // Align each 2-way ILP pair to an (odd, even) timestamp pair (tA, tB = tA ^ 1u) so
    // Chunk 0's GF(2)-linear message schedule satisfies W_B[i] = W_A[i] ^ D[i] with a
    // compile-time constant D[i], eliminating all Lane-B rotations and multi-XOR trees.
    const u32 align_skip = ((base_time & 1u) == 0u) ? 1u : 0u;
    const u32 base_odd = base_time | 1u;
    const u32 pair_total = (total_offsets > 0xFFFFFFFFu - align_skip)
                               ? 0xFFFFFFFFu
                               : (total_offsets + align_skip);
    u32 pairA = tid * 2u;
    const u32 step = stride * 2u;
    // Round up to a multiple of 64 (32 lanes * 2 ILP) so every subgroup stays converged at the
    // tail. Lanes past pair_total compute a dummy odd/even pair, masked out by hasA/hasB.
    const u32 loop_end = (pair_total > 0xFFFFFFC0u)
                             ? pair_total
                             : ((pair_total + 63u) & ~63u);
    for (; pairA < loop_end; ) {
        const u32 pairB = pairA + 1u;
        const bool hasA = (pairA >= align_skip) && (pairA < pair_total);
        const bool hasB = (pairB < pair_total);
        const u32 offA = hasA ? (pairA - align_skip) : 0u;
        const u32 offB = hasB ? (pairB - align_skip) : 0u;
        const u32 tA = (pairA < pair_total) ? (base_odd - pairA) : base_odd;
)GLSL";
    } else if (metal) {
        // Overflow-safe pure 32-bit loop counter on Apple AGX (eliminates emulated 64-bit counter ops
        // and live u64 registers inside the hot loop while staying exact up to total_offsets=UINT32_MAX).
        ss << "\n    const u32 align_skip = ((base_time & 1u) == 0u) ? 1u : 0u;\n"
           << "    const u32 base_odd   = base_time | 1u;\n"
           << "    const u64 total64    = (u64)total_offsets + (u64)align_skip;\n"
           << "    const u64 loop_end = (total64 + 63UL) & ~63UL;\n"
           << "    const u64 step64     = (u64)stride * 2UL;\n"
           << "    const u64 start64    = (u64)tid * 2UL;\n"
           << "    const u32 n_iters    = (loop_end > start64)\n"
           << "                               ? (u32)(((loop_end - 1UL - start64) / step64) + 1UL) : 0u;\n"
           << "    const u32 valid_a    = (total64 > start64)\n"
           << "                               ? (u32)(((total64 - 1UL - start64) / step64) + 1UL) : 0u;\n"
           << "    const u32 valid_b    = (total64 > start64 + 1UL)\n"
           << "                               ? (u32)(((total64 - 2UL - start64) / step64) + 1UL) : 0u;\n"
           << "    const u32 step       = stride * 2u;\n"
           << "    for (u32 _it = 0u, pairA = tid * 2u; _it < n_iters; ++_it, pairA += step) {\n"
           << "        const bool hasA = (_it < valid_a) && (pairA >= align_skip || _it > 0u);\n"
           << "        const bool hasB = (_it < valid_b);\n"
           << "        const u32 offA = hasA ? (pairA - align_skip) : 0u;\n"
           << "        const u32 offB = hasB ? (pairA + 1u - align_skip) : 0u;\n"
           << "        const u32 tA = (_it < valid_a) ? (base_odd - pairA) : base_odd;\n";
    } else {
        const std::string align = "63";
        ss << "\n    // Align each 2-way ILP pair to an (odd, even) timestamp pair (tA, tB = tA ^ 1u)\n"
           << "    // so Chunk 0's GF(2) message schedule collapses Lane B to W_B[i] = W_A[i] ^ D[i].\n"
           << "    const u32 align_skip = ((base_time & 1u) == 0u) ? 1u : 0u;\n"
           << "    const u32 base_odd   = base_time | 1u;\n"
           << "    const u64 total64    = (u64)total_offsets + (u64)align_skip;\n"
           << "    const u64 loop_end = (total64 + " << align << U << ") & ~" << align << U << ";\n"
           << "    const u64 step       = (u64)stride * 2" << U << ";\n"
           << "    for (u64 pairA64 = (u64)tid * 2" << U << "; pairA64 < loop_end; pairA64 += step) {\n"
           << "        const u64 pairB64 = pairA64 + 1" << U << ";\n"
           << "        const bool hasA = (pairA64 >= (u64)align_skip) && (pairA64 < total64);\n"
           << "        const bool hasB = (pairB64 < total64);\n"
           << "        const u32 offA = hasA ? (u32)(pairA64 - (u64)align_skip) : 0u;\n"
           << "        const u32 offB = hasB ? (u32)(pairB64 - (u64)align_skip) : 0u;\n"
           << "        const u32 tA = (pairA64 < total64) ? (base_odd - (u32)pairA64) : base_odd;\n";
    }

    // Exact GF(2) differential constants D[i] = W(t ^ 1)[i] ^ W(t)[i] for i = 16..79.
    // Because tA is always odd and tB = tA - 1u == tA ^ 1u, every varying Chunk 0 word for Lane B
    // reduces to a single immediate XOR with Lane A's word (zero Lane-B rotations/XOR trees/loads).
    auto emit_gf2_rnd = [&](const char *macro, const char *kconst, const std::string &wA_expr,
                            uint32_t diff_mask) {
        if (diff_mask == 0u) {
            ss << "        " << macro << "(" << wA_expr << ", " << wA_expr << ");\n";
        } else {
            ss << "        { const u32 _wA = " << wA_expr << "; " << macro << "(_wA + " << kconst
               << ", (_wA ^ " << hex32(diff_mask) << ") + " << kconst << "); }\n";
        }
    };

    ss << "\n        // --- Chunk 0 (Rounds 0..5 constant-folded + tB=tA^1 GF(2) differential schedule) ---\n"
       << "        const u32 a2A = " << c0f("r1_base") << " + tA, a2B = a2A - 1u;\n"
       << "        const u32 a3A = rotl32(a2A, 5u) + " << c0f("r2_base") << ";\n"
       << "        const u32 a3B = rotl32(a2B, 5u) + " << c0f("r2_base") << ";\n"
       << "        const u32 a4A = rotl32(a3A, 5u) + lop3_ch(a2A, " << c0f("c3") << ", " << c0f("d3") << ") + " << c0f("r3_ek") << ";\n"
       << "        const u32 a4B = rotl32(a3B, 5u) + lop3_ch(a2B, " << c0f("c3") << ", " << c0f("d3") << ") + " << c0f("r3_ek") << ";\n"
       << "        const u32 c4A = rotl32(a2A, 30u), c4B = rotl32(a2B, 30u);\n"
       << "        const u32 a5A = rotl32(a4A, 5u) + lop3_ch(a3A, c4A, " << c0f("c3") << ") + " << c0f("r4_ek") << ";\n"
       << "        const u32 a5B = rotl32(a4B, 5u) + lop3_ch(a3B, c4B, " << c0f("c3") << ") + " << c0f("r4_ek") << ";\n"
       << "        const u32 c5A = rotl32(a3A, 30u), c5B = rotl32(a3B, 30u);\n"
       << "        u32 aA = rotl32(a5A, 5u) + lop3_ch(a4A, c5A, c4A) + " << c0f("r5_ek") << ";\n"
       << "        u32 aB = rotl32(a5B, 5u) + lop3_ch(a4B, c5B, c4B) + " << c0f("r5_ek") << ";\n"
       << "        u32 bA = a5A, cA = rotl32(a4A, 30u), dA = c5A, eA = c4A;\n"
       << "        u32 bB = a5B, cB = rotl32(a4B, 30u), dB = c5B, eB = c4B;\n"
       << "\n        // Rounds 6..15 (shared pre-added constants)\n";
    if (!emit_vulkan_wk_rounds(0, 10, 8)) {
        ss << "        #pragma unroll\n"
           << "        for (int i = 0; i < 10; i++) {\n"
           << "            u32 wk = " << wk6_15("i") << ";\n"
           << "            RND0_2(wk, wk);\n"
           << "        }\n";
    }
    ss << "\n        // Rounds 16..59 (GF(2) direct schedule for Lane A; immediate XOR diff for Lane B)\n";
    emit_gf2_rnd("RND0_2", "SHA1_K0", wbase(0), 0u);
    emit_gf2_rnd("RND0_2", "SHA1_K0", "(" + wbase(1) + " ^ rotl32(tA, 1u))", 0x00000002u);
    emit_gf2_rnd("RND0_2", "SHA1_K0", wbase(2), 0u);
    emit_gf2_rnd("RND0_2", "SHA1_K0", wbase(3), 0u);
    ss << "        const u32 r2A = rotl32(tA, 2u);\n";
    emit_gf2_rnd("RND1_2", "SHA1_K1", "(" + wbase(4) + " ^ r2A)", 0x00000004u);
    emit_gf2_rnd("RND1_2", "SHA1_K1", wbase(5), 0u);
    emit_gf2_rnd("RND1_2", "SHA1_K1", wbase(6), 0u);
    ss << "        const u32 r3A = rotl32(tA, 3u);\n";
    emit_gf2_rnd("RND1_2", "SHA1_K1", "(" + wbase(7) + " ^ r3A)", 0x00000008u);
    emit_gf2_rnd("RND1_2", "SHA1_K1", wbase(8), 0u);
    emit_gf2_rnd("RND1_2", "SHA1_K1", "(" + wbase(9) + " ^ r2A)", 0x00000004u);
    ss << "        const u32 r4A = rotl32(tA, 4u);\n";
    emit_gf2_rnd("RND1_2", "SHA1_K1", "(" + wbase(10) + " ^ r4A)", 0x00000010u);
    emit_gf2_rnd("RND1_2", "SHA1_K1", wbase(11), 0u);
    emit_gf2_rnd("RND1_2", "SHA1_K1", wbase(12), 0u);
    ss << "        const u32 r5A = rotl32(tA, 5u);\n";
    emit_gf2_rnd("RND1_2", "SHA1_K1", "(" + wbase(13) + " ^ r5A)", 0x00000020u);
    emit_gf2_rnd("RND1_2", "SHA1_K1", wbase(14), 0u);
    emit_gf2_rnd("RND1_2", "SHA1_K1", "lop3_xor3(" + wbase(15) + ", r2A, r4A)", 0x00000014u);
    ss << "        const u32 r6A = rotl32(tA, 6u);\n";
    emit_gf2_rnd("RND1_2", "SHA1_K1", "(" + wbase(16) + " ^ r6A)", 0x00000040u);
    emit_gf2_rnd("RND1_2", "SHA1_K1", "lop3_xor3(" + wbase(17) + ", r2A, r3A)", 0x0000000Cu);
    emit_gf2_rnd("RND1_2", "SHA1_K1", wbase(18), 0u);
    ss << "        const u32 r7A = rotl32(tA, 7u);\n";
    emit_gf2_rnd("RND1_2", "SHA1_K1", "(" + wbase(19) + " ^ r7A)", 0x00000080u);
    emit_gf2_rnd("RND1_2", "SHA1_K1", "(" + wbase(20) + " ^ r4A)", 0x00000010u);
    ss << "        const u32 p4_6A = r4A ^ r6A;\n";
    emit_gf2_rnd("RND1_2", "SHA1_K1", "(" + wbase(21) + " ^ p4_6A)", 0x00000050u);
    ss << "        const u32 r8A = rotl32(tA, 8u);\n";
    emit_gf2_rnd("RND1_2", "SHA1_K1", "(" + wbase(22) + " ^ r8A)", 0x00000100u);
    emit_gf2_rnd("RND1_2", "SHA1_K1", "(" + wbase(23) + " ^ r4A)", 0x00000010u);
    emit_gf2_rnd("RND2_2", "SHA1_K2", wbase(24), 0u);
    emit_gf2_rnd("RND2_2", "SHA1_K2", "lop3_xor3(" + wbase(25) + ", r4A, rotl32(tA, 9u))", 0x00000210u);
    emit_gf2_rnd("RND2_2", "SHA1_K2", wbase(26), 0u);
    emit_gf2_rnd("RND2_2", "SHA1_K2", "lop3_xor3(" + wbase(27) + ", r6A, r8A)", 0x00000140u);
    ss << "        const u32 r10A = rotl32(tA, 10u);\n";
    emit_gf2_rnd("RND2_2", "SHA1_K2", "(" + wbase(28) + " ^ r10A)", 0x00000400u);
    emit_gf2_rnd("RND2_2", "SHA1_K2", "(" + wbase(29) + " ^ lop3_xor3(r3A, r6A, r7A))", 0x000000C8u);
    emit_gf2_rnd("RND2_2", "SHA1_K2", wbase(30), 0u);
    ss << "        const u32 r11A = rotl32(tA, 11u);\n";
    emit_gf2_rnd("RND2_2", "SHA1_K2", "lop3_xor3(" + wbase(31) + ", r4A, r11A)", 0x00000810u);
    ss << "        const u32 p4_8A = r4A ^ r8A;\n";
    emit_gf2_rnd("RND2_2", "SHA1_K2", "(" + wbase(32) + " ^ p4_8A)", 0x00000110u);
    emit_gf2_rnd("RND2_2", "SHA1_K2", "lop3_xor3(" + wbase(33) + ", p4_8A, lop3_xor3(r3A, r5A, r10A))", 0x00000538u);
    ss << "        const u32 r12A = rotl32(tA, 12u);\n";
    emit_gf2_rnd("RND2_2", "SHA1_K2", "(" + wbase(34) + " ^ r12A)", 0x00001000u);
    emit_gf2_rnd("RND2_2", "SHA1_K2", "(" + wbase(35) + " ^ r8A)", 0x00000100u);
    emit_gf2_rnd("RND2_2", "SHA1_K2", "(" + wbase(36) + " ^ p4_6A)", 0x00000050u);
    ss << "        const u32 r13A = rotl32(tA, 13u);\n";
    emit_gf2_rnd("RND2_2", "SHA1_K2", "lop3_xor3(" + wbase(37) + ", p4_8A, r13A)", 0x00002110u);
    emit_gf2_rnd("RND2_2", "SHA1_K2", wbase(38), 0u);
    emit_gf2_rnd("RND2_2", "SHA1_K2", "(" + wbase(39) + " ^ lop3_xor3(r7A, r10A, r12A))", 0x00001480u);
    ss << "        const u32 r14A = rotl32(tA, 14u);\n";
    emit_gf2_rnd("RND2_2", "SHA1_K2", "(" + wbase(40) + " ^ r14A)", 0x00004000u);
    emit_gf2_rnd("RND2_2", "SHA1_K2", "lop3_xor3(" + wbase(41) + ", p4_6A, lop3_xor3(r7A, r10A, r11A))", 0x00000CD0u);
    emit_gf2_rnd("RND2_2", "SHA1_K2", "(" + wbase(42) + " ^ r8A)", 0x00000100u);
    ss << "        const u32 r15A = rotl32(tA, 15u);\n";
    emit_gf2_rnd("RND2_2", "SHA1_K2", "lop3_xor3(" + wbase(43) + ", p4_8A, r15A)", 0x00008110u);

    auto emit_chunk0_r60_75 = [&]() {
        ss << "\n        // Rounds 60..75 (GF(2) direct schedule for Lane A; immediate XOR diff for Lane B)\n"
           << "        const u32 p8_12A = r8A ^ r12A;\n";
        emit_gf2_rnd("RND1_2", "SHA1_K3", "(" + wbase(44) + " ^ p8_12A)", 0x00001100u);
        emit_gf2_rnd("RND1_2", "SHA1_K3", "lop3_xor3(" + wbase(45) + ", p8_12A, lop3_xor3(r4A, r7A, r14A))", 0x00005190u);
        ss << "        const u32 r16A = rotl32(tA, 16u);\n";
        emit_gf2_rnd("RND1_2", "SHA1_K3", "(" + wbase(46) + " ^ r16A)", 0x00010000u);
        ss << "        const u32 p46812A = p4_6A ^ p8_12A;\n";
        emit_gf2_rnd("RND1_2", "SHA1_K3", "(" + wbase(47) + " ^ p46812A)", 0x00001150u);
        emit_gf2_rnd("RND1_2", "SHA1_K3", "(" + wbase(48) + " ^ r8A)", 0x00000100u);
        emit_gf2_rnd("RND1_2", "SHA1_K3", "lop3_xor3(" + wbase(49) + ", p46812A, r7A ^ rotl32(tA, 17u))", 0x000211D0u);
        emit_gf2_rnd("RND1_2", "SHA1_K3", wbase(50), 0u);
        emit_gf2_rnd("RND1_2", "SHA1_K3", "lop3_xor3(" + wbase(51) + ", r14A, r16A)", 0x00014000u);
        ss << "        const u32 r18A = rotl32(tA, 18u);\n";
        emit_gf2_rnd("RND1_2", "SHA1_K3", "lop3_xor3(" + wbase(52) + ", r8A, r18A)", 0x00040100u);
        emit_gf2_rnd("RND1_2", "SHA1_K3", "(" + wbase(53) + " ^ lop3_xor3(r11A, r14A, r15A))", 0x0000C800u);
        emit_gf2_rnd("RND1_2", "SHA1_K3", wbase(54), 0u);
        emit_gf2_rnd("RND1_2", "SHA1_K3", "lop3_xor3(" + wbase(55) + ", r12A, rotl32(tA, 19u))", 0x00081000u);
        ss << "        const u32 p12_16A = r12A ^ r16A;\n";
        emit_gf2_rnd("RND1_2", "SHA1_K3", "(" + wbase(56) + " ^ p12_16A)", 0x00011000u);
        emit_gf2_rnd("RND1_2", "SHA1_K3", "(lop3_xor3(" + wbase(57) + ", p12_16A, r18A) ^ lop3_xor3(r5A, r11A, r13A))", 0x00053820u);
        ss << "        const u32 r20A = rotl32(tA, 20u);\n";
        emit_gf2_rnd("RND1_2", "SHA1_K3", "(" + wbase(58) + " ^ r20A)", 0x00100000u);
        emit_gf2_rnd("RND1_2", "SHA1_K3", "lop3_xor3(" + wbase(59) + ", r8A, r16A)", 0x00010100u);
    };
    auto emit_chunk0_r76_79 = [&]() {
        emit_gf2_rnd("RND1_2", "SHA1_K3", "(" + wbase(60) + " ^ lop3_xor3(r6A, r12A, r14A))", 0x00005040u);
        emit_gf2_rnd("RND1_2", "SHA1_K3", "lop3_xor3(" + wbase(61) + ", p8_12A, lop3_xor3(r16A, r7A, rotl32(tA, 21u)))", 0x00211180u);
        emit_gf2_rnd("RND1_2", "SHA1_K3", wbase(62), 0u);
        emit_gf2_rnd("RND1_2", "SHA1_K3", "(lop3_xor3(" + wbase(63) + ", r7A, r8A) ^ lop3_xor3(r15A, r18A, r20A))", 0x00148180u);
    };

    if (n_extra == 0) {
        // Single-chunk algorithm (Ed25519!): apply Round-75 Early-Exit directly inside Chunk 0!
        emit_chunk0_r60_75();
        if (compiled.can_early_exit_r75 && d.ballot) {
            ss << R"CUDA(
        // Round-75 Early-Exit: h4 is known 4 rounds early!
        const u32 h4A_early = rotl32(aA, 30) + SHA1_IV4;
        const u32 h4B_early = rotl32(aB, 30) + SHA1_IV4;
        const bool passA = hasA && check_h4(h4A_early);
        const bool passB = hasB && check_h4(h4B_early);
)CUDA";
            emit_early_exit_skip(8);
            ss << "        // Only lanes with an h4 candidate finish Rounds 76..79!\n";
            emit_chunk0_r76_79();
            ss << "        if (passA && check_full(aA + SHA1_IV0, bA + SHA1_IV1, cA + SHA1_IV2, "
                  "dA + SHA1_IV3, h4A_early))\n            "
               << match_call("offA") << ";\n"
               << "        if (passB && check_full(aB + SHA1_IV0, bB + SHA1_IV1, cB + SHA1_IV2, "
                  "dB + SHA1_IV3, h4B_early))\n            "
               << match_call("offB") << ";\n";
        } else {
            emit_chunk0_r76_79();
            ss << "        if (hasA && check_full(aA + SHA1_IV0, bA + SHA1_IV1, cA + SHA1_IV2, "
                  "dA + SHA1_IV3, eA + SHA1_IV4))\n            "
               << match_call("offA") << ";\n"
               << "        if (hasB && check_full(aB + SHA1_IV0, bB + SHA1_IV1, cB + SHA1_IV2, "
                  "dB + SHA1_IV3, eB + SHA1_IV4))\n            "
               << match_call("offB") << ";\n";
        }
    } else {
        // Multi-chunk algorithm (Cv25519, NISTP256/384/521, RSA2048/3072/4096)
        emit_chunk0_r60_75();
        emit_chunk0_r76_79();
        ss << R"CUDA(
        u32 h0A = aA + SHA1_IV0, h1A = bA + SHA1_IV1, h2A = cA + SHA1_IV2, h3A = dA + SHA1_IV3, h4A = eA + SHA1_IV4;
        u32 h0B = aB + SHA1_IV0, h1B = bB + SHA1_IV1, h2B = cB + SHA1_IV2, h3B = dB + SHA1_IV3, h4B = eB + SHA1_IV4;
)CUDA";
        // Intermediate extra chunks (0 .. n_extra - 2): zero message schedule ops!
        if (n_extra > 1) {
            if (!flat) {
#if !GPG_UNROLL_EXTRA_CHUNKS
                if (d.kind == GpuBackendKind::Cuda)
                    ss << "        #pragma unroll 1\n";
                else
                    ss << "        #pragma unroll\n";
#else
                ss << "        #pragma unroll\n";
#endif
            }
            ss << "        for (u32 ch = 0; ch < " << (n_extra - 1) << "u; ch++) {\n";
            ss << R"CUDA(
            aA = h0A; bA = h1A; cA = h2A; dA = h3A; eA = h4A;
            aB = h0B; bB = h1B; cB = h2B; dB = h3B; eB = h4B;
)CUDA";
            if (!emit_vulkan_extra_rounds(0, 20, "RND0_2", 12)) {
                ss << "            #pragma unroll\n"
                   << "            for (int i = 0; i < 20; i++) { u32 wk = " << extra_wk
                   << "; RND0_2(wk, wk); }\n";
            }
            if (!emit_vulkan_extra_rounds(20, 40, "RND1_2", 12)) {
                ss << "            #pragma unroll\n"
                   << "            for (int i = 20; i < 40; i++) { u32 wk = " << extra_wk
                   << "; RND1_2(wk, wk); }\n";
            }
            if (!emit_vulkan_extra_rounds(40, 60, "RND2_2", 12)) {
                ss << "            #pragma unroll\n"
                   << "            for (int i = 40; i < 60; i++) { u32 wk = " << extra_wk
                   << "; RND2_2(wk, wk); }\n";
            }
            if (!emit_vulkan_extra_rounds(60, 80, "RND1_2", 12)) {
                ss << "            #pragma unroll\n"
                   << "            for (int i = 60; i < 80; i++) { u32 wk = " << extra_wk
                   << "; RND1_2(wk, wk); }\n";
            }
            ss << R"CUDA(            h0A += aA; h1A += bA; h2A += cA; h3A += dA; h4A += eA;
            h0B += aB; h1B += bB; h2B += cB; h3B += dB; h4B += eB;
        }
)CUDA";
        }
        // Final chunk (extra[n_extra - 1]) with optional Round-75 Early-Exit!
        ss << "        {\n";
        const std::string last_index = std::to_string(n_extra - 1);
        if (!d.inline_last_extra) {
            ss << "            " << (metal ? "const constant ExtraChunkArgs" : "const ExtraChunkArgs")
               << " &last = " << d.job("extra[" + last_index + "]") << ";\n";
        }
        ss << R"CUDA(
            aA = h0A; bA = h1A; cA = h2A; dA = h3A; eA = h4A;
            aB = h0B; bB = h1B; cB = h2B; dB = h3B; eB = h4B;
)CUDA";
        if (!emit_vulkan_last_rounds(0, 20, "RND0_2", 12)) {
            ss << "            #pragma unroll\n"
               << "            for (int i = 0; i < 20; i++) { u32 wk = " << last_wk("i")
               << "; RND0_2(wk, wk); }\n";
        }
        if (!emit_vulkan_last_rounds(20, 40, "RND1_2", 12)) {
            ss << "            #pragma unroll\n"
               << "            for (int i = 20; i < 40; i++) { u32 wk = " << last_wk("i")
               << "; RND1_2(wk, wk); }\n";
        }
        if (!emit_vulkan_last_rounds(40, 60, "RND2_2", 12)) {
            ss << "            #pragma unroll\n"
               << "            for (int i = 40; i < 60; i++) { u32 wk = " << last_wk("i")
               << "; RND2_2(wk, wk); }\n";
        }
        if (compiled.can_early_exit_r75 && d.ballot) {
            ss << "\n";
            if (!emit_vulkan_last_rounds(60, 76, "RND1_2", 12)) {
                ss << "            #pragma unroll\n"
                   << "            for (int i = 60; i < 76; i++) { u32 wk = " << last_wk("i")
                   << "; RND1_2(wk, wk); }\n";
            }
            ss << R"CUDA(
            const u32 h4A_early = rotl32(aA, 30) + h4A;
            const u32 h4B_early = rotl32(aB, 30) + h4B;
            const bool passA = hasA && check_h4(h4A_early);
            const bool passB = hasB && check_h4(h4B_early);
)CUDA";
            emit_early_exit_skip(12);
            ss << R"CUDA(
)CUDA";
            if (!emit_vulkan_last_rounds(76, 80, "RND1_2", 12)) {
                ss << "            #pragma unroll\n"
                   << "            for (int i = 76; i < 80; i++) { u32 wk = " << last_wk("i")
                   << "; RND1_2(wk, wk); }\n";
            }
            ss << "            if (passA && check_full(h0A + aA, h1A + bA, h2A + cA, h3A + dA, "
                  "h4A_early))\n                "
               << match_call("offA") << ";\n"
               << "            if (passB && check_full(h0B + aB, h1B + bB, h2B + cB, h3B + dB, "
                  "h4B_early))\n                "
               << match_call("offB") << ";\n";
        } else {
            ss << "\n";
            if (!emit_vulkan_last_rounds(60, 80, "RND1_2", 12)) {
                ss << "            #pragma unroll\n"
                   << "            for (int i = 60; i < 80; i++) { u32 wk = " << last_wk("i")
                   << "; RND1_2(wk, wk); }\n";
            }
            ss << "            if (hasA && check_full(h0A + aA, h1A + bA, h2A + cA, h3A + dA, "
                  "h4A + eA))\n                "
               << match_call("offA") << ";\n"
               << "            if (hasB && check_full(h0B + aB, h1B + bB, h2B + cB, h3B + dB, "
                  "h4B + eB))\n                "
               << match_call("offB") << ";\n";
        }
        ss << "        }\n";
    }

    if (vulkan) {
        // Close the pure 32-bit grid-stride loop: guard the increment against u32 wraparound.
        ss << "        if (pairA > 0xFFFFFFFFu - step) break;\n        pairA += step;\n";
    }
    ss << "    }\n}\n";
    return metal ? rewrite_metal_unroll(ss.str()) : ss.str();
}

std::string generate_fused_cuda_kernel(uint32_t n_chunk, const CompiledPattern &compiled,
                                       bool prefer_2way_ilp) {
    return generate_fused_kernel(GpuBackendKind::Cuda, n_chunk, compiled, false, prefer_2way_ilp);
}

namespace {

std::string find_slangc_executable() {
    if (const char *env = std::getenv("SLANGC")) {
        if (*env)
            return std::string(env);
    }
    return "slangc";
}

bool write_temp_text_file(const std::string &path, const std::string &text, std::string &log) {
    try {
        const int fd = platform_compat::open_exclusive_0600(path);
        try {
            platform_compat::write_fd(fd, text.data(), text.size());
        } catch (...) {
            platform_compat::close_fd(fd);
            platform_compat::unlink_file(path);
            throw;
        }
        platform_compat::close_fd(fd);
        return true;
    } catch (const std::exception &ex) {
        log = ex.what();
        return false;
    }
}

std::string run_command_capture(const std::string &cmd, int &exit_code) {
    std::string output;
    FILE *pipe = ::popen(cmd.c_str(), "r");
    if (!pipe) {
        exit_code = -1;
        return "popen failed";
    }
    char buf[512];
    while (std::fgets(buf, sizeof(buf), pipe) != nullptr)
        output += buf;
    exit_code = ::pclose(pipe);
    return output;
}

} // namespace

std::vector<uint32_t> compile_slang_to_spirv(const std::string &slang_source, std::string &log,
                                             bool subgroup) {
    log.clear();
    static std::atomic<uint64_t> seq{0};
    const std::string tmp = platform_compat::temp_directory();
    const std::string tag = std::to_string(platform_compat::process_id()) + "_" +
                            std::to_string(seq.fetch_add(1, std::memory_order_relaxed));
    const std::string in_path = platform_compat::join_path(tmp, "gpg_slang_" + tag + ".slang");
    const std::string out_path = platform_compat::join_path(tmp, "gpg_slang_" + tag + ".spv");

    if (!write_temp_text_file(in_path, slang_source, log))
        return {};

    const std::string slangc = find_slangc_executable();
    std::string cmd = platform_compat::shell_quote(slangc) + " " +
                      platform_compat::shell_quote(in_path) +
                      " -target spirv -profile spirv_1_4 -entry main -stage compute -O3";
    if (subgroup)
        cmd += " -capability spirv_1_4+SPV_KHR_shader_subgroup_vote";
    cmd += " -o " + platform_compat::shell_quote(out_path) + " 2>&1";

    int rc = 0;
    const std::string cli_out = run_command_capture(cmd, rc);
    platform_compat::unlink_file(in_path);

    if (rc != 0) {
        platform_compat::unlink_file(out_path);
        log = cli_out.empty() ? ("slangc failed with exit code " + std::to_string(rc)) : cli_out;
        return {};
    }

    std::ifstream fin(out_path, std::ios::binary | std::ios::ate);
    if (!fin.is_open()) {
        platform_compat::unlink_file(out_path);
        log = "slangc succeeded but did not produce SPIR-V output: " + out_path;
        return {};
    }
    const std::streamsize bytes = fin.tellg();
    fin.seekg(0, std::ios::beg);
    if (bytes <= 0 || (bytes % 4) != 0) {
        fin.close();
        platform_compat::unlink_file(out_path);
        log = "invalid SPIR-V output size from slangc";
        return {};
    }
    std::vector<uint32_t> words(static_cast<size_t>(bytes) / 4u);
    fin.read(reinterpret_cast<char *>(words.data()), bytes);
    const bool read_ok = fin.good();
    fin.close();
    platform_compat::unlink_file(out_path);
    if (!read_ok) {
        log = "failed to read SPIR-V output from slangc";
        return {};
    }
    log = cli_out;
    return words;
}

std::string compile_slang_to_ptx(const std::string &slang_source, int sm_arch,
                                 std::string &log) {
    log.clear();
    static std::atomic<uint64_t> seq{0};
    const std::string tmp = platform_compat::temp_directory();
    const std::string tag = std::to_string(platform_compat::process_id()) + "_" +
                            std::to_string(seq.fetch_add(1, std::memory_order_relaxed));
    const std::string in_path = platform_compat::join_path(tmp, "gpg_slang_" + tag + ".slang");
    const std::string out_path = platform_compat::join_path(tmp, "gpg_slang_" + tag + ".ptx");

    if (!write_temp_text_file(in_path, slang_source, log))
        return {};

    const std::string slangc = find_slangc_executable();
    std::string cmd = platform_compat::shell_quote(slangc) + " " +
                      platform_compat::shell_quote(in_path) +
                      " -target ptx -entry main -stage compute -O3 -D__SLANG_CUDA__=1";
    if (sm_arch > 0)
        cmd += " -capability cuda_sm_" + std::to_string(sm_arch / 10) + "_" +
               std::to_string(sm_arch % 10);
    cmd += " -o " + platform_compat::shell_quote(out_path) + " 2>&1";

    int rc = 0;
    const std::string cli_out = run_command_capture(cmd, rc);
    platform_compat::unlink_file(in_path);

    if (rc != 0) {
        platform_compat::unlink_file(out_path);
        log = cli_out.empty() ? ("slangc failed with exit code " + std::to_string(rc)) : cli_out;
        return {};
    }

    std::ifstream fin(out_path, std::ios::binary);
    if (!fin.is_open()) {
        platform_compat::unlink_file(out_path);
        log = "slangc succeeded but did not produce PTX output: " + out_path;
        return {};
    }
    std::ostringstream oss;
    oss << fin.rdbuf();
    fin.close();
    platform_compat::unlink_file(out_path);
    log = cli_out;
    return oss.str();
}
