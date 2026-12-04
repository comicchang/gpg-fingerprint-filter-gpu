#include "pattern_compiler.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>

const char *gpu_backend_name(GpuBackendKind backend) {
    switch (backend) {
    case GpuBackendKind::Metal:
        return "metal";
    case GpuBackendKind::OpenCl:
        return "opencl";
    case GpuBackendKind::Hip:
        return "hip";
    case GpuBackendKind::Vulkan:
        return "vulkan";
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
    if (lo == "opencl" || lo == "cl")
        return GpuBackendKind::OpenCl;
    if (lo == "hip" || lo == "rocm")
        return GpuBackendKind::Hip;
    if (lo == "vulkan" || lo == "vk")
        return GpuBackendKind::Vulkan;
    throw std::runtime_error("unknown GPU backend '" + name +
                             "' (expected cuda, metal, opencl, hip/rocm, or vulkan/vk)");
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

struct ClauseCode {
    std::string h4_pred;   // Necessary condition using ONLY the last word ("true" if unconstrained)
    std::string rest_pred; // Remaining conditions (may use all words; "true" if h4_pred is complete)
};

// Compiles a single PatternClause into optimal SWAR 32-bit bitwise C/CUDA predicates,
// split into a last-word-only fast guard (h4 for SHA-1 Round 75 early-exit) and remaining checks.
static ClauseCode emit_clause_swar(const PatternClause &cl, int n_words) {
    const int guard_w = n_words - 1;
    std::vector<std::string> h4_terms;
    std::vector<std::string> rest_terms;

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
        }
        if (swar_09_m8 != 0) {
            add_term(is_guard, "((" + hw + " & ((" + hw + " << 1) | (" + hw + " << 2)) & " +
                                hex32(swar_09_m8) + ") == 0u)");
        }
        if (swar_af_m8 != 0) {
            add_term(is_guard, "((" + hw + " & ((" + hw + " << 1) | (" + hw + " << 2)) & " +
                                hex32(swar_af_m8) + ") == " + hex32(swar_af_m8) + ")");
        }
        for (const auto &cc : custom_classes) {
            std::ostringstream oss;
            oss << "((" << hex32(cc.second) << " >> " << nibble_expr(cc.first) << ") & 1u)";
            add_term(is_guard, oss.str());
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
                // Each nibble p in start..end-1 satisfies nib(p)+1 == nib(p+1) and nib(start) <= 16-run_len
                // Also ensure no intermediate nibble is 15 (guaranteed if nib(start) <= 16-run_len AND chain holds!)
                // Check: nib(start) <= 16 - run_len AND ((((hw >> 4) & step_mask) + ones_mask) ^ hw) & step_mask == 0
                // Note: if nib(p) == 15 for some p > start, it couldn't equal nib(start) + (p - start) <= 15 unless p == end,
                // which is not in (hw >> 4) & step_mask! Wait: we must also ensure no borrow/carry between nibbles
                // when adding ones_mask: if any nibble in ((hw >> 4) & step_mask) is 0xF, adding 1 would carry into the
                // next higher nibble and produce 0x0 in that slot, which could only match if hw has 0x0 and next higher
                // nibble matches carry. To be 100% immune to carry aliasing, forbid 0xF in nibbles start..end-1:
                // ((hw >> 4) & step_mask) has no 0xF nibble, OR even simpler: check nib(start) <= 16 - run_len AND
                // exact SWAR check using no-carry addition: since nibbles are 4 bits, checking
                // (((hw >> 4) & step_mask) + ones_mask) == (hw & step_mask) works whenever no nibble in (hw>>4)&step_mask is 0xF,
                // Wait: what if nibbles are (0, F, 0)? (0, F) + (1, 1) = (2, 0) != (F, 0)! Can carry EVER falsely match?
                // Let's prove: if nibble k is F, (F+1)=0x10 puts 0 in slot k and +1 carry into slot k-1.
                // Then slot k requires nib(k+1) == 0, AND slot k-1 requires nib(k) == nib(k-1) + 2 (so nib(k-1) = 13).
                // Wait: then (13, 15, 0) -> (hw>>4) = (?, 13, 15), + (0,1,1) = (?, 15, 0) == hw's (15, 0)! YES! (D, F, 0) WOULD FALSELY MATCH!
                // What a great catch! Checking `((hw & prev_mask) == prev_mask)` or simply comparing nibble-by-nibble?
                // Even better: prevent carry by splitting odd/even nibbles (0x0F0F0F0F and 0xF0F0F0F0)!
                // In 0x0F0F0F0F, every active nibble has a 4-bit zero gap above it so carry NEVER touches another active nibble!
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

    return {join_and(h4_terms), join_and(rest_terms)};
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

} // namespace

bool CompiledPattern::matches_cpu(const uint32_t *h) const {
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

Sha256SearchJob build_sha256_search_block(const std::vector<uint8_t> &packet) {
    // Accepted preimages are `tag || 4-octet length || public key packet body`:
    //   RFC 9580 v6 : 47 bytes (0x9B + 42), one SHA-256 block after padding.
    //   LibrePGP v5 : 78/81 bytes for Ed448/X448 (0x9A + 73/76), two blocks after padding.
    // Future PQC subkeys are larger; 48 blocks covers the ML-DSA-87 case (~42 blocks).
    // A message of n bytes needs n + 1 (0x80) + 8 (bit length) <= n_blocks * 64 bytes.
    static constexpr size_t kMinPreimage = 10;
    static constexpr size_t kMaxPreimage = kMaxSha256Blocks * 64 - 9; // 3063
    if (packet.size() < kMinPreimage || packet.size() > kMaxPreimage)
        throw std::runtime_error(
            "SHA-256 fingerprint preimage must be " + std::to_string(kMinPreimage) + ".." +
            std::to_string(kMaxPreimage) +
            " bytes (RFC 9580 v6: 47, LibrePGP v5 Ed448/X448: 78/81, PQC up to 3063), got " +
            std::to_string(packet.size()));

    const size_t n = packet.size();
    const uint32_t n_blocks = static_cast<uint32_t>((n + 9 + 63) / 64);

    std::array<uint8_t, kMaxSha256Blocks * 64> msg{};
    std::copy(packet.begin(), packet.end(), msg.begin());

    // Zero only the 4-octet creation-time field at preimage offsets 6..9 (both v5 and v6 put
    // the key version at offset 5). The kernel ORs each candidate timestamp into message
    // words 1 and 2 (W1 |= ts >> 16, W2 |= ts << 16).
    msg[6] = msg[7] = msg[8] = msg[9] = 0;

    // SHA-256 padding: 0x80 right after the message, zeros, then the 64-bit big-endian
    // bit length in the last 8 bytes of the final block (offset 56 for a single block).
    msg[n] = 0x80;
    const uint64_t bit_len = static_cast<uint64_t>(n) * 8ull;
    const size_t len_off = static_cast<size_t>(n_blocks) * 64 - 8;
    for (size_t i = 0; i < 8; i++)
        msg[len_off + i] = static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xFFu);

    Sha256SearchJob job{};
    job.n_blocks = n_blocks;
    for (uint32_t b = 0; b < n_blocks; b++) {
        for (size_t i = 0; i < 16; i++) {
            const size_t o = static_cast<size_t>(b) * 64 + i * 4;
            job.w[b][i] = (static_cast<uint32_t>(msg[o + 0]) << 24) |
                          (static_cast<uint32_t>(msg[o + 1]) << 16) |
                          (static_cast<uint32_t>(msg[o + 2]) << 8) |
                          (static_cast<uint32_t>(msg[o + 3]));
        }
    }
    return job;
}

// True when every clause carries a non-trivial last-word guard, enabling the SHA-1
// Round-75 Early-Exit (warp __all_sync / MSL simd_all pruning).
static bool all_clauses_have_h4_guard(const std::vector<ClauseCode> &codes) {
    if (codes.empty())
        return false;
    for (const auto &cc : codes) {
        if (cc.h4_pred == "true")
            return false;
    }
    return true;
}

// Per-dialect table. Everything that differs between the five kernel languages lives here: the
// helper-function qualifier, the 64-bit literal suffix, the job/last-chunk/output access prefixes
// and the handful of structural switches. The emitters below are written once and reach fields
// through these prefixes, so there is no post-hoc source rewriting (the old opencl_deref_job
// pass is gone).
struct KernelDialect {
    GpuBackendKind kind;
    const char *name;
    const char *device_qual; // qualifier for emitted helper functions ("" for GLSL 4.50)
    const char *u64_suffix;  // 64-bit literal suffix; empty in dialects without a u64 type
    const char *job_prefix;  // CUDA/MSL/GLSL "job.", OpenCL C "job->"
    const char *last_prefix; // "last.", "last->", or the direct SSBO path for GLSL
    const char *out_prefix;  // "out->" (CUDA/MSL/OpenCL) or "out_buf." (GLSL SSBO)
    bool metal;
    bool opencl;
    bool hip;
    bool vulkan;
    bool has_u64;           // 64-bit grid-stride counters (Vulkan is pure 32-bit)
    bool ballot;            // warp/SIMD-group-wide all() for the Round-75 early exit
    bool flat_sha256_words; // SSBO lays the padded blocks out as a flat u32 w[768]
    bool inline_last_extra; // GLSL addresses the final extra chunk through the SSBO directly
    bool cuda_ptx;          // inline PTX LOP3 / funnel shifts (CUDA dialect only)

    std::string job(const std::string &member) const { return std::string(job_prefix) + member; }
    std::string last(const std::string &member) const { return std::string(last_prefix) + member; }
    std::string out(const std::string &member) const { return std::string(out_prefix) + member; }
    std::string u64lit(const std::string &n) const { return n + u64_suffix; }
};

// Explicit field assignment (no positional aggregate): 16 flags/strings are too easy to miscount.
KernelDialect make_dialect(GpuBackendKind kind) {
    KernelDialect d{};
    d.kind = kind;
    d.name = gpu_backend_name(kind);
    d.device_qual = "static inline";
    d.u64_suffix = "UL";       // MSL/OpenCL have no `unsigned long long`
    d.job_prefix = "job.";
    d.last_prefix = "last.";
    d.out_prefix = "out->";
    d.metal = d.opencl = d.hip = d.vulkan = false;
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
    case GpuBackendKind::Hip:
        d.hip = true;
        d.device_qual = "__device__ __forceinline__";
        d.u64_suffix = "ULL";
        d.ballot = true;
        break;
    case GpuBackendKind::Metal:
        d.metal = true;
        d.ballot = true;
        break;
    case GpuBackendKind::OpenCl:
        d.opencl = true;
        d.job_prefix = "job->";
        d.last_prefix = "last->";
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
    }
    return d;
}

const KernelDialect &dialect_of(GpuBackendKind backend) {
    static const KernelDialect cuda = make_dialect(GpuBackendKind::Cuda);
    static const KernelDialect hip = make_dialect(GpuBackendKind::Hip);
    static const KernelDialect metal = make_dialect(GpuBackendKind::Metal);
    static const KernelDialect opencl = make_dialect(GpuBackendKind::OpenCl);
    static const KernelDialect vulkan = make_dialect(GpuBackendKind::Vulkan);
    switch (backend) {
    case GpuBackendKind::Hip:
        return hip;
    case GpuBackendKind::Metal:
        return metal;
    case GpuBackendKind::OpenCl:
        return opencl;
    case GpuBackendKind::Vulkan:
        return vulkan;
    case GpuBackendKind::Cuda:
        break;
    }
    return cuda;
}

// Dual-lane (2-way ILP) SHA-1 round macros. `do_tail` is `while(0)` in the C-family dialects and
// `while(false)` in GLSL, which rejects an integer loop condition.
static std::string sha1_round_macros(const char *do_tail) {
    std::ostringstream m;
    m << "\n#define RND0_1(a,b,c,d,e,wk) do { u32 _t = rotl32(a, 5) + lop3_ch(b, c, d) + e + (wk); "
         "e = d; d = c; c = rotl32(b, 30); b = a; a = _t; } " << do_tail << "\n"
         "#define RND1_1(a,b,c,d,e,wk) do { u32 _t = rotl32(a, 5) + lop3_xor3(b, c, d) + e + (wk); "
         "e = d; d = c; c = rotl32(b, 30); b = a; a = _t; } " << do_tail << "\n"
         "#define RND2_1(a,b,c,d,e,wk) do { u32 _t = rotl32(a, 5) + lop3_maj(b, c, d) + e + (wk); "
         "e = d; d = c; c = rotl32(b, 30); b = a; a = _t; } " << do_tail << "\n\n"
         "#define RND0_2(wkA, wkB) do { \\\n"
         "    u32 _tA = rotl32(aA, 5) + lop3_ch(bA, cA, dA) + eA + (wkA); \\\n"
         "    u32 _tB = rotl32(aB, 5) + lop3_ch(bB, cB, dB) + eB + (wkB); \\\n"
         "    eA = dA; dA = cA; cA = rotl32(bA, 30); bA = aA; aA = _tA; \\\n"
         "    eB = dB; dB = cB; cB = rotl32(bB, 30); bB = aB; aB = _tB; \\\n"
         "} " << do_tail << "\n\n"
         "#define RND1_2(wkA, wkB) do { \\\n"
         "    u32 _tA = rotl32(aA, 5) + lop3_xor3(bA, cA, dA) + eA + (wkA); \\\n"
         "    u32 _tB = rotl32(aB, 5) + lop3_xor3(bB, cB, dB) + eB + (wkB); \\\n"
         "    eA = dA; dA = cA; cA = rotl32(bA, 30); bA = aA; aA = _tA; \\\n"
         "    eB = dB; dB = cB; cB = rotl32(bB, 30); bB = aB; aB = _tB; \\\n"
         "} " << do_tail << "\n\n"
         "#define RND2_2(wkA, wkB) do { \\\n"
         "    u32 _tA = rotl32(aA, 5) + lop3_maj(bA, cA, dA) + eA + (wkA); \\\n"
         "    u32 _tB = rotl32(aB, 5) + lop3_maj(bB, cB, dB) + eB + (wkB); \\\n"
         "    eA = dA; dA = cA; cA = rotl32(bA, 30); bA = aA; aA = _tA; \\\n"
         "    eB = dB; dB = cB; cB = rotl32(bB, 30); bB = aB; aB = _tB; \\\n"
         "} " << do_tail << "\n\n"
         "#define EXPAND_W(w, i) (w[(i)&15] = rotl32(lop3_xor3(w[((i)-3)&15], w[((i)-8)&15], "
         "w[((i)-14)&15] ^ w[(i)&15]), 1))\n";
    return m.str();
}

// Emits check_h4/check_full in the requested dialect from the shared SWAR clause predicates.
static std::string emit_match_functions(const std::vector<ClauseCode> &clause_codes, bool sha256,
                                        const KernelDialect &d) {
    const std::string qual = d.device_qual;
    // GLSL has neither (void) casts nor unused-parameter warnings; the cast list is C-family only.
    const char *const unused_h4 = d.vulkan ? "" : "    (void)h4;\n";
    const char *const unused_full_v4 = d.vulkan ? "" : "    (void)h0; (void)h1; (void)h2; (void)h3; (void)h4;\n";
    const char *const unused_full_v8 =
        d.vulkan ? "" : "    (void)h0; (void)h1; (void)h2; (void)h3; (void)h4; (void)h5; (void)h6; (void)h7;\n";
    std::ostringstream ss;
    if (sha256) {
        // v6 SHA-256: emit one 8-word predicate. SHA-256 has no SHA-1 Round-75 shortcut,
        // so every clause is evaluated after all 64 rounds.
        ss << qual << " bool check_full(u32 h0, u32 h1, u32 h2, u32 h3, u32 h4, u32 h5, u32 h6, u32 h7) {\n";
        ss << unused_full_v8;
        for (const auto &cc : clause_codes)
            ss << "    if ((" << cc.h4_pred << ") && (" << cc.rest_pred << ")) return true;\n";
        ss << "    return false;\n";
        ss << "}\n";
        return ss.str();
    }

    // v4 SHA-1: emit check_h4(u32 h4) and check_full(u32 h0, u32 h1, u32 h2, u32 h3, u32 h4).
    // Grouping by identical last-word guard automatically factors common guards
    // (e.g. multiple patterns ending in y{4}).
    std::vector<std::string> h4_order;
    std::map<std::string, std::vector<std::string>> grouped_by_h4;
    const bool all_have_h4 = all_clauses_have_h4_guard(clause_codes);

    for (const auto &cc : clause_codes) {
        if (grouped_by_h4.find(cc.h4_pred) == grouped_by_h4.end())
            h4_order.push_back(cc.h4_pred);
        grouped_by_h4[cc.h4_pred].push_back(cc.rest_pred);
    }

    ss << qual << " bool check_h4(u32 h4) {\n";
    if (!all_have_h4) {
        ss << unused_h4 << "    return true;\n";
    } else {
        // Check if multiple distinct h4_preds share a common cheap suffix sub-guard
        // (such as last 4 nibbles equal: ((h4 ^ (h4 >> 4)) & 0x00000FFFu) == 0u).
        for (const auto &h4p : h4_order) {
            ss << "    if (" << h4p << ") return true;\n";
        }
        ss << "    return false;\n";
    }
    ss << "}\n\n";

    ss << qual << " bool check_full(u32 h0, u32 h1, u32 h2, u32 h3, u32 h4) {\n";
    ss << unused_full_v4;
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
    const int n_words = compiled.sha256 ? 8 : 5;
    std::vector<ClauseCode> clause_codes;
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
    result.sha256 = opts.sha256;
    const int n_nibbles = opts.sha256 ? 64 : 40;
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
    std::vector<ClauseCode> clause_codes;
    clause_codes.reserve(result.clauses.size());
    for (const auto &cl : result.clauses)
        clause_codes.push_back(emit_clause_swar(cl, n_words));

    result.cuda_match_functions =
        emit_match_functions(clause_codes, opts.sha256, dialect_of(GpuBackendKind::Cuda));
#if GPG_EARLY_EXIT_MODE == 2
    const bool allow_r75 = false;
#elif GPG_EARLY_EXIT_MODE == 1 || GPG_EARLY_EXIT_MODE == 3
    const bool allow_r75 = true;
#else
    const bool allow_r75 = opts.early_exit_r75;
#endif
    result.can_early_exit_r75 =
        allow_r75 && !opts.sha256 && all_clauses_have_h4_guard(clause_codes);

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
    if (p_est > 1e-4 && result.clauses.size() > 1) {
        // Quick Monte Carlo refinement for overlapping easy patterns.
        // The v4 branch keeps the original three-draw sequence; v6 draws four 64-bit words.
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
    result.estimated_difficulty_bits = (p_est > 0.0) ? -std::log2(p_est) : (opts.sha256 ? 256.0 : 160.0);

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

// Generates the SHA-256 fused kernel source for RFC 9580 v6 (one 64-byte block) and
// LibrePGP v5 (two blocks) fingerprint preimages. KernelJobArgs carries the padded message
// blocks; `n_blocks` selects how many are compressed at run time, so the emitted source is
// the same for n_chunk 1 and 2. Creation-time bytes 6..9 are zero in W1/W2 of block 0 and
// each candidate creation time is ORed in (W1 |= ts >> 16, W2 |= ts << 16).
//
// Every dialect shares the exact round/schedule body; only the primitives (rotate vs
// __funnelshift/ptx), address-space qualifiers, atomics and grid-stride counters differ. The
// 1-way structure matches the proven CUDA SHA-256 kernel (temporal-hash workloads do not
// benefit from 2-way ILP here), and tests/test_all.cpp executes every dialect against
// libgcrypt ground truth. OpenCL kernels receive the job through a `__global const` pointer
// (safer across quirky OpenCL drivers than `__constant`, whose size limit is not guaranteed);
// Vulkan receives it through an std430 storage buffer with a flat `u32 w[768]` layout.
static std::string generate_sha256_fused_kernel(const KernelDialect &d,
                                                const CompiledPattern &compiled,
                                                uint32_t n_chunk) {
    const bool metal = d.metal;
    const bool opencl = d.opencl;
    const bool vulkan = d.vulkan;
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

// Must stay layout-identical to Sha256SearchJob in pattern_compiler.hpp.
struct KernelJobArgs {
    u32 n_blocks;   // 1..48 padded blocks (v6=1, v5=2; PQC up to ~42)
    u32 w[48][16];   // big-endian words of up to 48 padded 64-byte message blocks
};

// Host-side DispatchParams: base_time + window size (buffer 1).
struct DispatchParams {
    u32 base_time;
    u32 total_offsets;
};
)MSL";
        ss << R"MSL(
static inline u32 sha256_ch(u32 x, u32 y, u32 z) {
    return z ^ (x & (y ^ z));
}

static inline u32 sha256_maj(u32 x, u32 y, u32 z) {
    return (x & y) | (z & (x | y));
}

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
    } else if (opencl) {
        ss << R"CL(
typedef uint u32;
typedef ulong u64;

// OpenCL C is C99: named struct tags need `struct` unless typedef'd up front.
typedef struct MatchBuffer MatchBuffer;
typedef struct KernelJobArgs KernelJobArgs;

#define MAX_MATCHES 64u

#define SHA256_IV0 0x6A09E667u
#define SHA256_IV1 0xBB67AE85u
#define SHA256_IV2 0x3C6EF372u
#define SHA256_IV3 0xA54FF53Au
#define SHA256_IV4 0x510E527Fu
#define SHA256_IV5 0x9B05688Cu
#define SHA256_IV6 0x1F83D9ABu
#define SHA256_IV7 0x5BE0CD19u

struct MatchBuffer {
    u32 count;
    u32 offsets[MAX_MATCHES];
};

// Must stay layout-identical to Sha256SearchJob in pattern_compiler.hpp.
struct KernelJobArgs {
    u32 n_blocks;   // 1..48 padded blocks (v6=1, v5=2; PQC up to ~42)
    u32 w[48][16];   // big-endian words of up to 48 padded 64-byte message blocks
};

static inline u32 rotr32(u32 x, u32 n) {
    return rotate(x, 32u - n);
}

static inline u32 sha256_ch(u32 x, u32 y, u32 z) {
    return z ^ (x & (y ^ z));
}

static inline u32 sha256_maj(u32 x, u32 y, u32 z) {
    return (x & y) | (x & z) | (y & z);
}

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
)CL";
    } else if (vulkan) {
        ss << R"GLSL(
#version 450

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

// std430 SSBO layout. Must stay layout-identical to Sha256SearchJob: `w[48][16]` is flattened
// so the shader needs no nested-array indexing (block b = w[b*16 .. b*16+15]).
struct KernelJobArgs {
    u32 n_blocks;   // 1..48 padded blocks (v6=1, v5=2; PQC up to ~42)
    u32 w[768];     // big-endian words of up to 48 padded 64-byte message blocks
};

// 8-byte push constant: base_time + window size.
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
    return rotr32(x, 2) ^ rotr32(x, 13) ^ rotr32(x, 22);
}

u32 sha256_big_sigma1(u32 x) {
    return rotr32(x, 6) ^ rotr32(x, 11) ^ rotr32(x, 25);
}

u32 sha256_small_sigma0(u32 x) {
    return rotr32(x, 7) ^ rotr32(x, 18) ^ (x >> 3);
}

u32 sha256_small_sigma1(u32 x) {
    return rotr32(x, 17) ^ rotr32(x, 19) ^ (x >> 10);
}
)GLSL";
    } else {
        // CUDA and HIP share this SHA-256 prologue: the path uses no PTX (rotate is a shift pair,
        // CH/MAJ are plain bitwise logic), so hiprtc compiles it unchanged.
        ss << R"CUDA(
typedef unsigned int u32;
typedef unsigned long long u64;

__device__ __forceinline__ u32 rotr32(u32 x, u32 n) {
    return (x >> n) | (x << (32u - n));
}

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

// Must stay layout-identical to Sha256SearchJob in pattern_compiler.hpp.
struct KernelJobArgs {
    u32 n_blocks;   // 1..48 padded blocks (v6=1, v5=2; PQC up to ~42)
    u32 w[48][16];   // big-endian words of up to 48 padded 64-byte message blocks
};

__device__ __forceinline__ u32 sha256_ch(u32 x, u32 y, u32 z) {
    return z ^ (x & (y ^ z));
}

__device__ __forceinline__ u32 sha256_maj(u32 x, u32 y, u32 z) {
    return (x & y) | (z & (x | y));
}

__device__ __forceinline__ u32 sha256_big_sigma0(u32 x) {
    return rotr32(x, 2) ^ rotr32(x, 13) ^ rotr32(x, 22);
}

__device__ __forceinline__ u32 sha256_big_sigma1(u32 x) {
    return rotr32(x, 6) ^ rotr32(x, 11) ^ rotr32(x, 25);
}

__device__ __forceinline__ u32 sha256_small_sigma0(u32 x) {
    return rotr32(x, 7) ^ rotr32(x, 18) ^ (x >> 3);
}

__device__ __forceinline__ u32 sha256_small_sigma1(u32 x) {
    return rotr32(x, 17) ^ rotr32(x, 19) ^ (x >> 10);
}
)CUDA";
    }

    ss << R"K(
// Compresses one 64-byte block (w[0..15], destroyed by the schedule expansion) into the
// chaining state st[0..7]: st += working, exactly as SHA-256's feed-forward prescribes, so
// consecutive calls chain across blocks.
)K";
    if (opencl) {
        // OpenCL C is C99: no references and no C++ `constexpr`.
        ss << "static inline void sha256_compress(u32 *st, u32 *w) {\n";
        ss << "    const u32 SHA256_K[64] = {\n";
    } else if (vulkan) {
        // GLSL 4.50: inout array parameters and array constructors instead of brace init.
        ss << "void sha256_compress(inout u32 st[8], inout u32 w[16]) {\n";
        ss << "    const u32 SHA256_K[64] = u32[64](\n";
    } else {
        ss << d.device_qual << " void sha256_compress(u32 (&st)[8], u32 (&w)[16]) {\n";
        ss << "    constexpr u32 SHA256_K[64] = {\n";
    }
    ss << R"K(
        0x428A2F98u, 0x71374491u, 0xB5C0FBCFu, 0xE9B5DBA5u,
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
    ss << (vulkan ? "\n    );\n" : "\n    };\n");
    ss << R"K(
    u32 a = st[0], b = st[1], c = st[2], d = st[3];
    u32 e = st[4], f = st[5], g = st[6], h = st[7];

    )K";
    if (vulkan) {
        for (int i = 0; i < 16; ++i) {
            ss << "    {\n"
               << "        const u32 t1 = h + sha256_big_sigma1(e) + sha256_ch(e, f, g) + "
                  "SHA256_K["
               << i << "] + w[" << i << "];\n"
               << "        const u32 t2 = sha256_big_sigma0(a) + sha256_maj(a, b, c);\n"
               << "        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;\n"
               << "    }\n";
        }
        for (int i = 16; i < 64; ++i) {
            const int j0 = i & 15, j2 = (i - 2) & 15, j7 = (i - 7) & 15, j15 = (i - 15) & 15;
            ss << "    {\n"
               << "        const u32 wi = w[" << j0 << "] + sha256_small_sigma1(w[" << j2
               << "]) +\n"
               << "                       w[" << j7 << "] + sha256_small_sigma0(w[" << j15
               << "]);\n"
               << "        w[" << j0 << "] = wi;\n"
               << "        const u32 t1 = h + sha256_big_sigma1(e) + sha256_ch(e, f, g) + "
                  "SHA256_K["
               << i << "] + wi;\n"
               << "        const u32 t2 = sha256_big_sigma0(a) + sha256_maj(a, b, c);\n"
               << "        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;\n"
               << "    }\n";
        }
    } else {
        ss << R"K(
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        const u32 t1 = h + sha256_big_sigma1(e) + sha256_ch(e, f, g) + SHA256_K[i] + w[i];
        const u32 t2 = sha256_big_sigma0(a) + sha256_maj(a, b, c);
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    #pragma unroll
    for (int i = 16; i < 64; i++) {
        const u32 wi = w[i & 15] + sha256_small_sigma1(w[(i - 2) & 15]) +
                       w[(i - 7) & 15] + sha256_small_sigma0(w[(i - 15) & 15]);
        w[i & 15] = wi;
        const u32 t1 = h + sha256_big_sigma1(e) + sha256_ch(e, f, g) + SHA256_K[i] + wi;
        const u32 t2 = sha256_big_sigma0(a) + sha256_maj(a, b, c);
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
)K";
    }
    ss << R"K(

    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}
)K";

    if (metal) {
        ss << R"MSL(
static inline void record_match(device MatchBuffer *out, u32 offset) {
    uint slot = atomic_fetch_add_explicit(&out->count, 1u, memory_order_relaxed);
    if (slot < MAX_MATCHES) {
        out->offsets[slot] = offset;
    }
}
)MSL";
    } else if (opencl) {
        ss << R"CL(
static inline void record_match(__global MatchBuffer *out, u32 offset) {
    // OpenCL 1.2 atomics are enough: the ring buffer needs no 2.0 atomics/fences.
    u32 slot = atomic_inc(&out->count);
    if (slot < MAX_MATCHES) {
        out->offsets[slot] = offset;
    }
}
)CL";
    } else if (vulkan) {
        ss << R"GLSL(
void record_match(u32 offset) {
    // std430 SSBO atomic: atomicAdd returns the pre-increment count, exactly like atomicAdd().
    u32 slot = atomicAdd(out_buf.count, 1u);
    if (slot < MAX_MATCHES) {
        out_buf.offsets[slot] = offset;
    }
}
)GLSL";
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

    // SWAR pattern predicates in the requested dialect.
    ss << generate_match_functions(d.kind, compiled) << "\n";

    if (metal) {
        ss << R"MSL(
kernel void sha256_vanity_fused(constant const KernelJobArgs &job [[buffer(0)]],
                                constant const DispatchParams &params [[buffer(1)]],
                                device MatchBuffer *out [[buffer(2)]],
                                uint gid [[thread_position_in_grid]],
                                uint gstride [[threads_per_grid]]) {
    const u32 base_time = params.base_time;
    const u32 total_offsets = params.total_offsets;
    const u64 tid = (u64)gid;
    const u64 stride = (u64)gstride;
)MSL";
    } else if (opencl) {
        ss << R"CL(
__kernel void sha256_vanity_fused(__global const KernelJobArgs *job,
                                  u32 base_time,
                                  u32 total_offsets,
                                  __global MatchBuffer *out) {
    const u64 tid = (u64)get_global_id(0);
    const u64 stride = (u64)get_global_size(0);
)CL";
    } else if (vulkan) {
        ss << R"GLSL(
void main() {
    // Pure 32-bit grid-stride loop: no int64 extension, offsets stay < total_offsets <= 2^32-1.
    const u32 base_time = params.base_time;
    const u32 total_offsets = params.total_offsets;
    const u32 tid = gl_GlobalInvocationID.x;
    const u32 stride = gl_WorkGroupSize.x * gl_NumWorkGroups.x;
)GLSL";
    } else {
        ss << R"CUDA(
extern "C" __global__
void sha256_vanity_fused(const KernelJobArgs job, u32 base_time, u32 total_offsets, MatchBuffer *out) {
    // 64-bit thread index / grid stride so a huge grid (up to UINT32_MAX blocks) cannot
    // overflow the addressable offset range or the final offset.
    const u64 tid = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    const u64 stride = (u64)gridDim.x * (u64)blockDim.x;
)CUDA";
    }

    if (vulkan) {
        ss << R"GLSL(
    for (u32 off = tid; off < total_offsets; off += stride) {
        const u32 ts = base_time - off;

        u32 st[8] = u32[8](SHA256_IV0, SHA256_IV1, SHA256_IV2, SHA256_IV3,
                           SHA256_IV4, SHA256_IV5, SHA256_IV6, SHA256_IV7);
        u32 w[16];

        // Block 0: preimage words with the candidate creation time ORed into W1/W2.
        #pragma unroll
        for (int i = 0; i < 16; i++) w[i] = job.w[i];
        w[1] |= (ts >> 16);
        w[2] |= (ts << 16);
        sha256_compress(st, w);

        // Block 1 (LibrePGP v5 preimages, e.g. Ed448/X448): the chaining state carries over.
        if (job.n_blocks > 1u) {
            #pragma unroll
            for (int i = 0; i < 16; i++) w[i] = job.w[16 + i];
            sha256_compress(st, w);
        }

        )GLSL";
        if (n_chunk > 2) {
            ss << R"GLSL(
        // Blocks 2..n_blocks (future PQC subkeys): only this copy loop is dynamic; the
        // 64-round schedule inside sha256_compress stays constant-indexed.
        for (u32 b = 2u; b < job.n_blocks; ++b) {
            #pragma unroll
            for (int i = 0; i < 16; i++) w[i] = job.w[b * 16u + i];
            sha256_compress(st, w);
        }
)GLSL";
        }
        ss << R"GLSL(
        // No digest is written: compare the final 8 words directly in registers.
        if (check_full(st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7])) {
            record_match(off);
        }

        // 32-bit grid-stride wraparound guard (spec: no int64 extension dependency).
        if (off > 0xFFFFFFFFu - stride) break;
    }
}
)GLSL";
        return ss.str();
    }

    ss << R"K(
    const u64 total64 = (u64)total_offsets;

    for (u64 off64 = tid; off64 < total64; off64 += stride) {
        const u32 off = (u32)off64;
        const u32 ts = base_time - off;

        u32 st[8] = {SHA256_IV0, SHA256_IV1, SHA256_IV2, SHA256_IV3,
                     SHA256_IV4, SHA256_IV5, SHA256_IV6, SHA256_IV7};
        u32 w[16];

        // Block 0: preimage words with the candidate creation time ORed into W1/W2.
        #pragma unroll
)K";
    ss << "        for (int i = 0; i < 16; i++) w[i] = " << d.job("w[0][i]") << ";\n";
    ss << R"K(        w[1] |= (ts >> 16);
        w[2] |= (ts << 16);
        sha256_compress(st, w);

        // Block 1 (LibrePGP v5 preimages, e.g. Ed448/X448): the chaining state carries over.
        if ()K";
    ss << d.job("n_blocks");
    ss << R"K( > 1u) {
            #pragma unroll
)K";
    ss << "            for (int i = 0; i < 16; i++) w[i] = " << d.job("w[1][i]") << ";\n";
    ss << R"K(            sha256_compress(st, w);
        }
)K";
    if (n_chunk > 2) {
        ss << R"K(
        // Blocks 2..n_blocks (future PQC subkeys): only this copy loop is dynamic; the
        // 64-round schedule inside sha256_compress stays constant-indexed.
)K";
        ss << "        for (u32 b = 2u; b < " << d.job("n_blocks") << "; ++b) {\n";
        ss << R"K(            #pragma unroll
)K";
        ss << "            for (int i = 0; i < 16; i++) w[i] = " << d.job("w[b][i]") << ";\n";
        ss << R"K(            sha256_compress(st, w);
        }
)K";
    }
    ss << R"K(
        // No digest is written: compare the final 8 words directly in registers.
        if (check_full(st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7])) {
            record_match(out, off);
        }
    }
}
)K";

    return ss.str();
}

// Metal's clang front end does not honor CUDA's `#pragma unroll` spelling. Without full
// unrolling, the rolling wA/wB arrays stay in thread-local memory and the schedule becomes a
// dynamic-index loop, which measured ~4.7x slower than OpenCL on M4 Pro.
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
                                  const CompiledPattern &compiled, bool vulkan_subgroup) {
    if (compiled.sha256) {
        // The SHA-256 kernel compresses `job.n_blocks` (1..48) blocks at run time, so the
        // emitted source is identical for every n_chunk: any valid value is a safe cache key.
        if (n_chunk < 1 || n_chunk > kMaxSha256Blocks)
            throw std::runtime_error("SHA-256 (v6/v5/PQC) patterns require n_chunk 1..48");
        std::string source = generate_sha256_fused_kernel(dialect_of(backend), compiled, n_chunk);
        return backend == GpuBackendKind::Metal ? rewrite_metal_unroll(std::move(source))
                                               : std::move(source);
    }

    if (n_chunk < 1 || n_chunk > 11)
        throw std::runtime_error("invalid n_chunk for fused kernel generation");

    KernelDialect d = dialect_of(backend);
    const bool metal = d.metal;
    const bool opencl = d.opencl;
    const bool hip = d.hip;
    const bool vulkan = d.vulkan;
    // Vulkan only has a subgroup ballot when the device advertises BASIC subgroup ops and the
    // caller explicitly enables it; otherwise keep the portable full-80-round kernel.
    if (vulkan && vulkan_subgroup)
        d.ballot = true;
    // 64-bit literal suffix: MSL has no `unsigned long long` (`ulong` is the 64-bit type);
    // OpenCL C has no `unsigned long long` either (only `long`/`ulong`); GLSL has no 64-bit
    // arithmetic at all, hence the pure 32-bit loop.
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
    u32 a1, b1, c1, d1, e1;
    u32 wk_2_15[14];
    u32 wbase_16_40[25];
};

struct ExtraChunkArgs {
    u32 wk[80];
};

// Must stay layout-identical to the `c0 + extra[]` prefix of Sha1KeyPrecomp.
struct KernelJobArgs {
    Chunk0Args c0;
)MSL";
    } else if (opencl) {
        ss << R"CL(
typedef uint u32;
typedef ulong u64;

// OpenCL C is C99: named struct tags need `struct` unless typedef'd up front.
typedef struct MatchBuffer MatchBuffer;
typedef struct Chunk0Args Chunk0Args;
typedef struct ExtraChunkArgs ExtraChunkArgs;
typedef struct KernelJobArgs KernelJobArgs;

static inline u32 rotl32(u32 x, u32 n) {
    return rotate(x, n);
}

// OpenCL C has no LOP3 intrinsic; these boolean forms fold to the same 3-input logic.
static inline u32 lop3_ch(u32 b, u32 c, u32 d) {
    return d ^ (b & (c ^ d));
}

static inline u32 lop3_xor3(u32 a, u32 b, u32 c) {
    return a ^ b ^ c;
}

static inline u32 lop3_maj(u32 b, u32 c, u32 d) {
    return (b & c) | (b & d) | (c & d);
}

#define SHA1_K0 0x5A827999u
#define SHA1_K1 0x6ED9EBA1u
#define SHA1_K2 0x8F1BBCDCu
#define SHA1_K3 0xCA62C1D6u
#define SHA1_IV0 0x67452301u
#define SHA1_IV1 0xEFCDAB89u
#define SHA1_IV2 0x98BADCFEu
#define SHA1_IV3 0x10325476u
#define SHA1_IV4 0xC3D2E1F0u
#define MAX_MATCHES 64u

struct MatchBuffer {
    u32 count;
    u32 offsets[MAX_MATCHES];
};

struct Chunk0Args {
    u32 a1, b1, c1, d1, e1;
    u32 wk_2_15[14];
    u32 wbase_16_40[25];
};

struct ExtraChunkArgs {
    u32 wk[80];
};

// Must stay layout-identical to the `c0 + extra[]` prefix of Sha1KeyPrecomp.
struct KernelJobArgs {
    Chunk0Args c0;
)CL";
    } else if (hip) {
        // HIP/ROCm dialect: same kernel structure as CUDA, but no NVIDIA PTX. Clang lowers the
        // plain shifts to v_lshlrev_b32/v_alignbit_b32 and the bitwise forms to v_lop3_32 on
        // GCN/RDNA, so __funnelshift_l / lop3.b32 are unnecessary (and would not assemble).
        ss << R"HIP(
typedef unsigned int u32;
typedef unsigned long long u64;

__device__ __forceinline__ u32 rotl32(u32 x, u32 n) {
    return (x << n) | (x >> (32u - n));
}

__device__ __forceinline__ u32 lop3_ch(u32 b, u32 c, u32 d) {
    return (b & c) ^ (~b & d);
}

__device__ __forceinline__ u32 lop3_xor3(u32 a, u32 b, u32 c) {
    return a ^ b ^ c;
}

__device__ __forceinline__ u32 lop3_maj(u32 b, u32 c, u32 d) {
    return (b & c) | (b & d) | (c & d);
}

// HIP __all() is the portable wave-wide ballot: wave32 (RDNA) and wave64 (CDNA/GCN) alike.
__device__ __forceinline__ bool warp_all(bool cond) {
    return __all(cond);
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
    u32 a1, b1, c1, d1, e1;
    u32 wk_2_15[14];
    u32 wbase_16_40[25];
};

struct ExtraChunkArgs {
    u32 wk[80];
};

// Must stay layout-identical to the `c0 + extra[]` prefix of Sha1KeyPrecomp.
struct KernelJobArgs {
    Chunk0Args c0;
)HIP";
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
    u32 a1, b1, c1, d1, e1;
    u32 wk_2_15[14];
    u32 wbase_16_40[25];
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
// Inline PTX LOP3.B32: 1-cycle arbitrary 3-input bitwise logic on Volta/Turing/Ampere/Ada/Blackwell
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
    u32 a1, b1, c1, d1, e1;
    u32 wk_2_15[14];
    u32 wbase_16_40[25];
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
        // Host-side DispatchParams: base_time + window size (buffer 1).
        ss << "struct DispatchParams {\n    u32 base_time;\n    u32 total_offsets;\n};\n\n";
    }

    // Emit SWAR pattern matching functions in the requested dialect
    ss << generate_match_functions(d.kind, compiled) << "\n";

    // Helper macros for dual-lane (2-way ILP) SHA-1 rounds. The `do { ... } while(...)` tail is
    // dialect-specific: GLSL requires a boolean condition, C-family accepts `while(0)`.
    ss << sha1_round_macros(vulkan ? "while(false)" : "while(0)");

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
    } else if (opencl) {
        ss << R"CL(
static inline void record_match(__global MatchBuffer *out, u32 offset) {
    u32 slot = atomic_inc(&out->count);
    if (slot < MAX_MATCHES) {
        out->offsets[slot] = offset;
    }
}

// No Round-75 early exit: OpenCL 1.2 has no portable warp ballot (cl_khr_subgroups is
// optional), so every work-item runs the full 80 rounds without divergence hazards.
__kernel void sha1_vanity_fused(__global const KernelJobArgs *job,
                                u32 base_time,
                                u32 total_offsets,
                                __global MatchBuffer *out) {
    const u32 tid = get_global_id(0);
    const u32 stride = get_global_size(0);
)CL";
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
    // own prefix (CUDA/MSL/GLSL "job.", OpenCL C "job->"), so the body below is emitted once.
    auto c0f = [&](const std::string &field) { return d.job("c0." + field); };
    auto wbase = [&](int idx) { return d.job("c0.wbase_16_40[" + std::to_string(idx) + "]"); };
    auto wk2_15 = [&](const char *i) { return d.job("c0.wk_2_15[") + i + "]"; };
    const std::string extra_wk = d.job("extra[ch].wk[i]");
    const std::string last_wk_prefix =
        d.inline_last_extra ? d.job("extra[" + std::to_string(n_extra - 1) + "].wk[")
                            : d.last("wk[");
    auto last_wk = [&](const char *i) { return last_wk_prefix + i + "]"; };
    auto match_call = [&](const char *off) {
        return d.vulkan ? std::string("record_match(") + off + ")"
                        : std::string("record_match(out, ") + off + ")";
    };
    // Explicit round emission for Vulkan. shaderc/glslang ignores `#pragma unroll` here, so
    // keeping the dynamic `i` loop leaves wA[(i)&15] in thread-local memory (~5x slower on
    // MoltenVK). Emit constant indices instead; the other dialects keep their pragma loop.
    auto emit_vulkan_expand_rounds = [&](int start, int end, const char *macro, const char *k,
                                         int indent, bool last) {
        if (!vulkan)
            return false;
        const std::string pad(static_cast<size_t>(indent), ' ');
        for (int i = start; i < end; ++i) {
            std::string wa, wb;
            if (last) {
                wa = wb = last_wk_prefix + std::to_string(i) + "]";
            } else {
                wa = "EXPAND_W(wA, " + std::to_string(i) + ")";
                wb = "EXPAND_W(wB, " + std::to_string(i) + ")";
            }
            ss << pad << macro << "(" << wa << " + " << k << ", " << wb << " + " << k
               << ");\n";
        }
        return true;
    };
    auto emit_vulkan_wk_rounds = [&](int start, int end, int indent) {
        if (!vulkan)
            return false;
        const std::string pad(static_cast<size_t>(indent), ' ');
        for (int i = start; i < end; ++i) {
            const std::string wk = wk2_15(std::to_string(i).c_str());
            ss << pad << "RND0_2(" << wk << ", " << wk << ");\n";
        }
        return true;
    };
    auto emit_vulkan_extra_rounds = [&](int start, int end, const char *macro, int indent) {
        if (!vulkan)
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
               << pad << "    if (offA > 0xFFFFFFFFu - step) break;\n"
               << pad << "    offA += step;\n"
               << pad << "    continue;\n"
               << pad << "}\n";
        } else {
            ss << pad << "if (!(passA || passB)) continue;\n";
        }
#else
        if (vulkan) {
            // Vulkan keeps the increment in the loop body, so `continue` must advance offA here;
            // otherwise the subgroup loops forever on the skip path.
            ss << pad << "if (warp_all(!(passA || passB))) {\n"
               << pad << "    if (offA > 0xFFFFFFFFu - step) break;\n"
               << pad << "    offA += step;\n"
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
    } else if (opencl) {
        ss << "    // Round loop_end up to a multiple of 64 (2 lanes * 32 work-items) so every work-item\n"
              "    // takes the same number of iterations; no warp ballot/convergence primitive needed.\n";
    } else if (hip) {
        ss << "    // Round loop_end up to a multiple of 128 (2 offsets * 64-lane wavefront) so every lane\n"
              "    // of a wave64 (CDNA/GCN) and of two wave32 (RDNA) stays converged for __all().\n";
    } else {
        ss << "    // Round loop_end up to a multiple of 64 (32 lanes * 2 ILP) so all 32 lanes of every\n"
              "    // warp/SIMD group stay converged on the final iteration (required for warp-wide\n"
              "    // __all_sync / simd_all).\n";
    }
    if (vulkan) {
        ss << R"GLSL(
    u32 offA = tid * 2u;
    const u32 step = stride * 2u;
    // Round up to a multiple of 64 (32 lanes * 2 ILP) so every subgroup stays converged at the
    // tail. Lanes past total_offsets compute a garbage candidate, but hasA/hasB mask all records.
    const u32 loop_end = (total_offsets > 0xFFFFFFC0u)
                             ? total_offsets
                             : ((total_offsets + 63u) & ~63u);
    for (; offA < loop_end; ) {
        const u32 offB = offA + 1u;
        const bool hasA = (offA < total_offsets);
        const bool hasB = (offB < total_offsets);
        const u32 tA = base_time - offA;
        const u32 tB = hasB ? (base_time - offB) : tA;
)GLSL";
    } else {
        const std::string align = hip ? "127" : "63";
        ss << "\n    const u64 total64  = (u64)total_offsets;\n"
           << "    const u64 loop_end = (total64 + " << align << U << ") & ~" << align << U << ";\n"
           << "    const u64 step     = (u64)stride * 2" << U << ";\n"
           << "    for (u64 offA64 = (u64)tid * 2" << U << "; offA64 < loop_end; offA64 += step) {\n"
           << "        const u64 offB64 = offA64 + 1" << U << ";\n"
           << "        const bool hasA = (offA64 < total64);\n"
           << "        const bool hasB = (offB64 < total64);\n"
           << "        const u32 offA = (u32)offA64;\n"
           << "        const u32 offB = (u32)offB64;\n"
           << "        const u32 tA = hasA ? (base_time - offA) : base_time;\n"
           << "        const u32 tB = hasB ? (base_time - offB) : tA;\n";
    }

    ss << "\n        // --- Chunk 0 (GF(2) linear schedule + precomputed Round 0) ---\n"
       << "        u32 aA = " << c0f("a1") << ", bA = " << c0f("b1") << ", cA = " << c0f("c1")
       << ", dA = " << c0f("d1") << ", eA = " << c0f("e1") << ";\n"
       << "        u32 aB = aA,        bB = bA,        cB = cA,        dB = dA,        eB = eA;\n"
       << R"K(
        const u32 r1A = rotl32(tA, 1), r1B = rotl32(tB, 1);
        const u32 r2A = rotl32(tA, 2), r2B = rotl32(tB, 2);
        const u32 r3A = rotl32(tA, 3), r3B = rotl32(tB, 3);
        const u32 r4A = rotl32(tA, 4), r4B = rotl32(tB, 4);
        const u32 r5A = rotl32(tA, 5), r5B = rotl32(tB, 5);
        const u32 r6A = rotl32(tA, 6), r6B = rotl32(tB, 6);
        const u32 r7A = rotl32(tA, 7), r7B = rotl32(tB, 7);
        const u32 r8A = rotl32(tA, 8), r8B = rotl32(tB, 8);

        // Round 1
        RND0_2(tA + SHA1_K0, tB + SHA1_K0);
        // Rounds 2..15 (shared pre-added constants)
)K";
    if (!emit_vulkan_wk_rounds(0, 14, 8)) {
        ss << "        #pragma unroll\n"
           << "        for (int i = 0; i < 14; i++) {\n"
           << "            u32 wk = " << wk2_15("i") << ";\n"
           << "            RND0_2(wk, wk);\n"
           << "        }\n";
    }
    ss << R"K(
        // Rounds 16..24 (GF(2) sparse delta)
)K";
    ss << "        RND0_2(" << wbase(0) << ", " << wbase(0) << ");\n"
       << "        RND0_2((" << wbase(1) << " ^ r1A) + SHA1_K0, (" << wbase(1)
       << " ^ r1B) + SHA1_K0);\n"
       << "        RND0_2(" << wbase(2) << ", " << wbase(2) << ");\n"
       << "        RND0_2(" << wbase(3) << ", " << wbase(3) << ");\n"
       << "        RND1_2((" << wbase(4) << " ^ r2A) + SHA1_K1, (" << wbase(4)
       << " ^ r2B) + SHA1_K1);\n"
       << "        RND1_2(" << wbase(5) << ", " << wbase(5) << ");\n"
       << "        RND1_2(" << wbase(6) << ", " << wbase(6) << ");\n"
       << "        RND1_2((" << wbase(7) << " ^ r3A) + SHA1_K1, (" << wbase(7)
       << " ^ r3B) + SHA1_K1);\n"
       << "        RND1_2(" << wbase(8) << ", " << wbase(8) << ");\n";

    // Rounds 25..40: GF(2) direct schedule + seed 16-word rolling window. The emission order is
    // the round order (25..40), which the RND macros depend on.
    ss << "\n        // Rounds 25..40: GF(2) direct schedule + seed 16-word rolling window\n"
       << "        u32 wA[16], wB[16];\n";
    ss << "        wA[9]  = " << wbase(9) << "  ^ r2A; wB[9]  = " << wbase(9)
       << "  ^ r2B; RND1_2(wA[9]  + SHA1_K1, wB[9]  + SHA1_K1);\n";
    ss << "        wA[10] = " << wbase(10) << " ^ r4A; wB[10] = " << wbase(10)
       << " ^ r4B; RND1_2(wA[10] + SHA1_K1, wB[10] + SHA1_K1);\n";
    ss << "        wA[11] = " << wbase(11) << ";       wB[11] = " << wbase(11)
       << ";       RND1_2(wA[11] + SHA1_K1, wB[11] + SHA1_K1);\n";
    ss << "        wA[12] = " << wbase(12) << ";       wB[12] = " << wbase(12)
       << ";       RND1_2(wA[12] + SHA1_K1, wB[12] + SHA1_K1);\n";
    ss << "        wA[13] = " << wbase(13) << " ^ r5A; wB[13] = " << wbase(13)
       << " ^ r5B; RND1_2(wA[13] + SHA1_K1, wB[13] + SHA1_K1);\n";
    ss << "        wA[14] = " << wbase(14) << ";       wB[14] = " << wbase(14)
       << ";       RND1_2(wA[14] + SHA1_K1, wB[14] + SHA1_K1);\n";
    ss << "        wA[15] = lop3_xor3(" << wbase(15) << ", r2A, r4A);\n"
       << "        wB[15] = lop3_xor3(" << wbase(15) << ", r2B, r4B); RND1_2(wA[15] + SHA1_K1, "
          "wB[15] + SHA1_K1);\n";
    ss << "        wA[0]  = " << wbase(16) << " ^ r6A; wB[0]  = " << wbase(16)
       << " ^ r6B; RND1_2(wA[0]  + SHA1_K1, wB[0]  + SHA1_K1);\n";
    ss << "        wA[1]  = lop3_xor3(" << wbase(17) << ", r2A, r3A);\n"
       << "        wB[1]  = lop3_xor3(" << wbase(17) << ", r2B, r3B); RND1_2(wA[1]  + SHA1_K1, "
          "wB[1]  + SHA1_K1);\n";
    ss << "        wA[2]  = " << wbase(18) << ";       wB[2]  = " << wbase(18)
       << ";       RND1_2(wA[2]  + SHA1_K1, wB[2]  + SHA1_K1);\n";
    ss << "        wA[3]  = " << wbase(19) << " ^ r7A; wB[3]  = " << wbase(19)
       << " ^ r7B; RND1_2(wA[3]  + SHA1_K1, wB[3]  + SHA1_K1);\n";
    ss << "        wA[4]  = " << wbase(20) << " ^ r4A; wB[4]  = " << wbase(20)
       << " ^ r4B; RND1_2(wA[4]  + SHA1_K1, wB[4]  + SHA1_K1);\n";
    ss << "        wA[5]  = lop3_xor3(" << wbase(21) << ", r4A, r6A);\n"
       << "        wB[5]  = lop3_xor3(" << wbase(21) << ", r4B, r6B); RND1_2(wA[5]  + SHA1_K1, "
          "wB[5]  + SHA1_K1);\n";
    ss << "        wA[6]  = " << wbase(22) << " ^ r8A; wB[6]  = " << wbase(22)
       << " ^ r8B; RND1_2(wA[6]  + SHA1_K1, wB[6]  + SHA1_K1);\n";
    ss << "        wA[7]  = " << wbase(23) << " ^ r4A; wB[7]  = " << wbase(23)
       << " ^ r4B; RND1_2(wA[7]  + SHA1_K1, wB[7]  + SHA1_K1);\n";
    ss << "        wA[8]  = " << wbase(24) << ";       wB[8]  = " << wbase(24)
       << ";       RND2_2(wA[8]  + SHA1_K2, wB[8]  + SHA1_K2);\n";
    ss << "\n        // Rounds 41..59\n";
    if (!emit_vulkan_expand_rounds(41, 60, "RND2_2", "SHA1_K2", 8, false)) {
        ss << "        #pragma unroll\n"
           << "        for (int i = 41; i < 60; i++) {\n"
           << "            u32 wiA = EXPAND_W(wA, i);\n"
           << "            u32 wiB = EXPAND_W(wB, i);\n"
           << "            RND2_2(wiA + SHA1_K2, wiB + SHA1_K2);\n"
           << "        }\n";
    }

    if (n_extra == 0) {
        // Single-chunk algorithm (Ed25519!): apply Round-75 Early-Exit directly inside Chunk 0!
        if (compiled.can_early_exit_r75 && d.ballot) {
            ss << "        // Rounds 60..75 (after Round 75, e_80 = rotl32(a_76, 30) is already finalized!)\n";
            if (!emit_vulkan_expand_rounds(60, 76, "RND1_2", "SHA1_K3", 8, false)) {
                ss << "        #pragma unroll\n"
                   << "        for (int i = 60; i < 76; i++) {\n"
                   << "            u32 wiA = EXPAND_W(wA, i);\n"
                   << "            u32 wiB = EXPAND_W(wB, i);\n"
                   << "            RND1_2(wiA + SHA1_K3, wiB + SHA1_K3);\n"
                   << "        }\n";
            }
            ss << R"CUDA(
        // Round-75 Early-Exit: h4 is known 4 rounds early!
        const u32 h4A_early = rotl32(aA, 30) + SHA1_IV4;
        const u32 h4B_early = rotl32(aB, 30) + SHA1_IV4;
        const bool passA = hasA && check_h4(h4A_early);
        const bool passB = hasB && check_h4(h4B_early);
)CUDA";
            emit_early_exit_skip(8);
            ss << "        // Only lanes with an h4 candidate finish Rounds 76..79!\n";
            if (!emit_vulkan_expand_rounds(76, 80, "RND1_2", "SHA1_K3", 8, false)) {
                ss << "        #pragma unroll\n"
                   << "        for (int i = 76; i < 80; i++) {\n"
                   << "            u32 wiA = EXPAND_W(wA, i);\n"
                   << "            u32 wiB = EXPAND_W(wB, i);\n"
                   << "            RND1_2(wiA + SHA1_K3, wiB + SHA1_K3);\n"
                   << "        }\n";
            }
            ss << "        if (passA && check_full(aA + SHA1_IV0, bA + SHA1_IV1, cA + SHA1_IV2, "
                  "dA + SHA1_IV3, h4A_early))\n            "
               << match_call("offA") << ";\n"
               << "        if (passB && check_full(aB + SHA1_IV0, bB + SHA1_IV1, cB + SHA1_IV2, "
                  "dB + SHA1_IV3, h4B_early))\n            "
               << match_call("offB") << ";\n";
        } else {
            ss << "        // Rounds 60..79 (no early exit)\n";
            if (!emit_vulkan_expand_rounds(60, 80, "RND1_2", "SHA1_K3", 8, false)) {
                ss << "        #pragma unroll\n"
                   << "        for (int i = 60; i < 80; i++) {\n"
                   << "            u32 wiA = EXPAND_W(wA, i);\n"
                   << "            u32 wiB = EXPAND_W(wB, i);\n"
                   << "            RND1_2(wiA + SHA1_K3, wiB + SHA1_K3);\n"
                   << "        }\n";
            }
            ss << "        if (hasA && check_full(aA + SHA1_IV0, bA + SHA1_IV1, cA + SHA1_IV2, "
                  "dA + SHA1_IV3, eA + SHA1_IV4))\n            "
               << match_call("offA") << ";\n"
               << "        if (hasB && check_full(aB + SHA1_IV0, bB + SHA1_IV1, cB + SHA1_IV2, "
                  "dB + SHA1_IV3, eB + SHA1_IV4))\n            "
               << match_call("offB") << ";\n";
        }
    } else {
        // Multi-chunk algorithm (Cv25519, NISTP256/384/521, RSA2048/3072/4096)
        ss << "\n        // Rounds 60..79 of Chunk 0\n";
        if (!emit_vulkan_expand_rounds(60, 80, "RND1_2", "SHA1_K3", 8, false)) {
            ss << "        #pragma unroll\n"
               << "        for (int i = 60; i < 80; i++) {\n"
               << "            u32 wiA = EXPAND_W(wA, i);\n"
               << "            u32 wiB = EXPAND_W(wB, i);\n"
               << "            RND1_2(wiA + SHA1_K3, wiB + SHA1_K3);\n"
               << "        }\n";
        }
        ss << R"CUDA(
        u32 h0A = aA + SHA1_IV0, h1A = bA + SHA1_IV1, h2A = cA + SHA1_IV2, h3A = dA + SHA1_IV3, h4A = eA + SHA1_IV4;
        u32 h0B = aB + SHA1_IV0, h1B = bB + SHA1_IV1, h2B = cB + SHA1_IV2, h3B = dB + SHA1_IV3, h4B = eB + SHA1_IV4;
)CUDA";
        // Intermediate extra chunks (0 .. n_extra - 2): zero message schedule ops!
        if (n_extra > 1) {
#if !GPG_UNROLL_EXTRA_CHUNKS
            if (d.kind == GpuBackendKind::Cuda || d.kind == GpuBackendKind::Hip)
                ss << "        #pragma unroll 1\n";
            else
                ss << "        #pragma unroll\n";
#else
            ss << "        #pragma unroll\n";
#endif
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
        if (opencl) {
            // C99 has no references: an address-space-qualified pointer is the only alias.
            ss << "            __global const ExtraChunkArgs *last = &" << d.job("extra[")
               << last_index << "];\n";
        } else if (!d.inline_last_extra) {
            ss << "            " << (metal ? "const constant ExtraChunkArgs" : "const ExtraChunkArgs")
               << " &last = " << d.job("extra[" + last_index + "]") << ";\n";
        }
        ss << R"CUDA(
            aA = h0A; bA = h1A; cA = h2A; dA = h3A; eA = h4A;
            aB = h0B; bB = h1B; cB = h2B; dB = h3B; eB = h4B;
)CUDA";
        if (!emit_vulkan_expand_rounds(0, 20, "RND0_2", "0", 12, true)) {
            ss << "            #pragma unroll\n"
               << "            for (int i = 0; i < 20; i++) { u32 wk = " << last_wk("i")
               << "; RND0_2(wk, wk); }\n";
        }
        if (!emit_vulkan_expand_rounds(20, 40, "RND1_2", "0", 12, true)) {
            ss << "            #pragma unroll\n"
               << "            for (int i = 20; i < 40; i++) { u32 wk = " << last_wk("i")
               << "; RND1_2(wk, wk); }\n";
        }
        if (!emit_vulkan_expand_rounds(40, 60, "RND2_2", "0", 12, true)) {
            ss << "            #pragma unroll\n"
               << "            for (int i = 40; i < 60; i++) { u32 wk = " << last_wk("i")
               << "; RND2_2(wk, wk); }\n";
        }
        if (compiled.can_early_exit_r75 && d.ballot) {
            ss << "\n";
            if (!emit_vulkan_expand_rounds(60, 76, "RND1_2", "0", 12, true)) {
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
            if (!emit_vulkan_expand_rounds(76, 80, "RND1_2", "0", 12, true)) {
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
            if (!emit_vulkan_expand_rounds(60, 80, "RND1_2", "0", 12, true)) {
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
        ss << "        if (offA > 0xFFFFFFFFu - step) break;\n        offA += step;\n";
    }
    ss << "    }\n}\n";
    return metal ? rewrite_metal_unroll(ss.str()) : ss.str();
}

std::string generate_fused_cuda_kernel(uint32_t n_chunk, const CompiledPattern &compiled) {
    return generate_fused_kernel(GpuBackendKind::Cuda, n_chunk, compiled);
}
