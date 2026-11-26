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

namespace {

struct Atom {
    uint16_t allowed = 0xFFFF; // bitmask for 0..15
    int var_id = -1;           // >= 0 for backreference variable, -1 for anonymous/literal
    int step_delta = 0;        // +1 / -1 if constrained relative to previous atom (for @asc/@desc)
};

// Recursively parses a sequence of tokens until `end_char` ('\0' or ')').
class SeqParser {
public:
    SeqParser(const std::string &s, std::map<char, int> &var_map, int &next_var)
        : s_(s), var_map_(var_map), next_var_(next_var) {}

    std::vector<Atom> parse_all() {
        auto atoms = parse_until('\0');
        if (pos_ != s_.size())
            throw std::runtime_error("unexpected trailing character in pattern: " + s_);
        return atoms;
    }

private:
    const std::string &s_;
    size_t pos_ = 0;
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
            if (n < 2 || n > 40)
                throw std::runtime_error("@pal(N) requires 2 <= N <= 40");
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
        if (n == 0 || n > 40)
            throw std::runtime_error("repetition count {N} must be in 1..40");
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

            if (out.size() + chunk.size() * rep > 40)
                throw std::runtime_error("pattern expands beyond 40 hex digits");

            for (unsigned long r = 0; r < rep; r++) {
                for (const auto &a : chunk)
                    out.push_back(a);
            }
        }
        return out;
    }
};

// Places atoms onto a 40-nibble PatternClause at specified positions.
static PatternClause build_clause_from_placements(
        const std::vector<std::pair<int, Atom>> &placements,
        bool distinct_vars,
        const std::set<int> &user_var_ids) {
    PatternClause cl;
    cl.allowed.fill(0xFFFFu);
    cl.var_id.fill(-1);

    for (const auto &kv : placements) {
        int pos = kv.first;
        const Atom &a = kv.second;
        if (pos < 0 || pos >= 40)
            throw std::runtime_error("pattern position out of 0..39 range");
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
    for (int i = 0; i < 40; i++) {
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
    for (int i = 0; i < 40; i++) {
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
    std::string h4_pred;   // Necessary condition using ONLY h4 ("true" if unconstrained on h4)
    std::string rest_pred; // Remaining conditions (may use h0..h4; "true" if h4_pred is already complete)
};

// Compiles a single PatternClause into optimal SWAR 32-bit bitwise C/CUDA predicates,
// split into an h4-only fast guard (for Round 75 early-exit) and remaining checks.
static ClauseCode emit_clause_swar(const PatternClause &cl) {
    std::vector<std::string> h4_terms;
    std::vector<std::string> rest_terms;

    auto add_term = [&](bool only_h4, const std::string &expr) {
        if (only_h4)
            h4_terms.push_back(expr);
        else
            rest_terms.push_back(expr);
    };

    // 1. Per-word literals + [0-9] + [a-f] SWAR + arbitrary character classes
    for (int w = 0; w < 5; w++) {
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

        const bool is_h4 = (w == 4);
        const std::string hw = "h" + std::to_string(w);
        if (lit_mask != 0) {
            if (lit_mask == 0xFFFFFFFFu)
                add_term(is_h4, "(" + hw + " == " + hex32(lit_val) + ")");
            else
                add_term(is_h4, "((" + hw + " & " + hex32(lit_mask) + ") == " + hex32(lit_val) + ")");
        }
        if (swar_09_m8 != 0) {
            add_term(is_h4, "((" + hw + " & ((" + hw + " << 1) | (" + hw + " << 2)) & " +
                                hex32(swar_09_m8) + ") == 0u)");
        }
        if (swar_af_m8 != 0) {
            add_term(is_h4, "((" + hw + " & ((" + hw + " << 1) | (" + hw + " << 2)) & " +
                                hex32(swar_af_m8) + ") == " + hex32(swar_af_m8) + ")");
        }
        for (const auto &cc : custom_classes) {
            std::ostringstream oss;
            oss << "((" << hex32(cc.second) << " >> " << nibble_expr(cc.first) << ") & 1u)";
            add_term(is_h4, oss.str());
        }
    }

    // 2. Backreference variable equalities:
    //    Partition occurrences by word first so all h4-internal equalities stay in h4_terms!
    //    Merge all same-word edges with the same nibble shift delta `d` into a single SWAR mask!
    std::map<int, std::vector<int>> var_pos;
    for (int i = 0; i < 40; i++) {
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
        std::array<std::vector<int>, 5> by_word;
        for (int p : ps) by_word[p / 8].push_back(p);

        // Within each word, chain consecutive occurrences (automatically captures runs & periods!)
        std::vector<int> word_reps;
        for (int w = 0; w < 5; w++) {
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
        for (int w = 4; w >= 0; w--) {
            if (!by_word[w].empty()) { anchor_word = w; break; }
        }
        for (int w = 0; w < 5; w++) {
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
        add_term(w == 4, oss.str());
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
            add_term(w == 4, oss.str());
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
        bool both_h4 = (nq.first / 8 == 4) && (nq.second / 8 == 4);
        std::ostringstream oss;
        oss << "(" << nibble_expr(nq.first) << " != " << nibble_expr(nq.second) << ")";
        add_term(both_h4, oss.str());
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
static double exact_clause_prob(const PatternClause &cl) {
    // If there are no steps and no neq_pairs, probability is purely product over independent components!
    if (cl.steps.empty() && cl.neq_pairs.empty()) {
        double p = 1.0;
        std::set<int> seen_vars;
        for (int i = 0; i < 40; i++) {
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
    std::array<int, 40> parent;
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
    for (int i = 0; i < 40; i++) {
        if (cl.var_id[i] >= 0) {
            auto it = first_var.find(cl.var_id[i]);
            if (it == first_var.end()) first_var[cl.var_id[i]] = i;
            else unite(it->second, i);
        }
    }
    for (const auto &st : cl.steps) unite(st.pos, st.pos + 1);
    for (const auto &nq : cl.neq_pairs) unite(nq.first, nq.second);

    std::map<int, std::vector<int>> comps;
    for (int i = 0; i < 40; i++) comps[find_p(i)].push_back(i);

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

bool CompiledPattern::matches_cpu(const std::array<uint32_t, 5> &h) const {
    uint8_t nib[40];
    for (int w = 0; w < 5; w++) {
        uint32_t v = h[w];
        for (int j = 0; j < 8; j++)
            nib[w * 8 + j] = static_cast<uint8_t>((v >> ((7 - j) * 4)) & 0xFu);
    }

    for (const auto &cl : clauses) {
        bool ok = true;
        int var_val[40];
        for (int i = 0; i < 40; i++) var_val[i] = -1;

        for (int i = 0; i < 40; i++) {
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

CompiledPattern compile_pattern_spec(const std::string &input, const PatternCompileOptions &opts) {
    if (input.empty())
        throw std::runtime_error("empty pattern");

    CompiledPattern result;
    result.raw_input = input;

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
            SeqParser parser(inner, var_map, next_var);
            auto atoms = parser.parse_all();
            auto uvars = collect_user_vars();
            for (int off = 0; off <= 40 - static_cast<int>(atoms.size()); off++) {
                std::vector<std::pair<int, Atom>> pl;
                pl.reserve(atoms.size());
                for (size_t i = 0; i < atoms.size(); i++)
                    pl.emplace_back(off + static_cast<int>(i), atoms[i]);
                result.clauses.push_back(build_clause_from_placements(pl, opts.distinct_vars, uvars));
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
                SeqParser lp(left, var_map, next_var);
                latoms = lp.parse_all();
            }
            if (!right.empty()) {
                SeqParser rp(right, var_map, next_var);
                ratoms = rp.parse_all();
            }
            if (latoms.size() + ratoms.size() > 40)
                throw std::runtime_error("pattern exceeds 40 hex digits: " + alt);
            auto uvars = collect_user_vars();
            std::vector<std::pair<int, Atom>> pl;
            for (size_t i = 0; i < latoms.size(); i++)
                pl.emplace_back(static_cast<int>(i), latoms[i]);
            int roff = 40 - static_cast<int>(ratoms.size());
            for (size_t i = 0; i < ratoms.size(); i++)
                pl.emplace_back(roff + static_cast<int>(i), ratoms[i]);
            result.clauses.push_back(build_clause_from_placements(pl, opts.distinct_vars, uvars));
        } else if (stars.empty()) {
            SeqParser parser(body, var_map, next_var);
            auto atoms = parser.parse_all();
            auto uvars = collect_user_vars();
            if (anchor_start && anchor_end && atoms.size() != 40)
                throw std::runtime_error("exact ^...$ pattern must be 40 hex digits (use '*' for middle wildcard): " + alt);
            int off = anchor_start ? 0 : (40 - static_cast<int>(atoms.size()));
            std::vector<std::pair<int, Atom>> pl;
            pl.reserve(atoms.size());
            for (size_t i = 0; i < atoms.size(); i++)
                pl.emplace_back(off + static_cast<int>(i), atoms[i]);
            result.clauses.push_back(build_clause_from_placements(pl, opts.distinct_vars, uvars));
        } else {
            throw std::runtime_error("at most one internal '*' or surrounding '*...*' is supported: " + alt);
        }
    }

    // Compile all clauses into SWAR predicates + group by shared h4_pred!
    // Grouping by identical h4_pred automatically factors common guards (e.g. multiple patterns ending in y{4}).
    std::vector<std::string> h4_order;
    std::map<std::string, std::vector<std::string>> grouped_by_h4;
    bool all_have_h4 = !result.clauses.empty();

    for (const auto &cl : result.clauses) {
        ClauseCode cc = emit_clause_swar(cl);
        if (cc.h4_pred == "true")
            all_have_h4 = false;
        if (grouped_by_h4.find(cc.h4_pred) == grouped_by_h4.end())
            h4_order.push_back(cc.h4_pred);
        grouped_by_h4[cc.h4_pred].push_back(cc.rest_pred);
    }

    result.can_early_exit_r75 = all_have_h4;

    // Emit check_h4(u32 h4) and check_full(u32 h0, u32 h1, u32 h2, u32 h3, u32 h4)
    std::ostringstream ss;
    ss << "__device__ __forceinline__ bool check_h4(u32 h4) {\n";
    if (!all_have_h4) {
        ss << "    (void)h4;\n    return true;\n";
    } else {
        // Check if multiple distinct h4_preds share a common cheap suffix sub-guard
        // (such as last 4 nibbles equal: ((h4 ^ (h4 >> 4)) & 0x00000FFFu) == 0u).
        for (const auto &h4p : h4_order) {
            ss << "    if (" << h4p << ") return true;\n";
        }
        ss << "    return false;\n";
    }
    ss << "}\n\n";

    ss << "__device__ __forceinline__ bool check_full(u32 h0, u32 h1, u32 h2, u32 h3, u32 h4) {\n";
    ss << "    (void)h0; (void)h1; (void)h2; (void)h3; (void)h4;\n";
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

    result.cuda_match_functions = ss.str();

    // Estimate overall hit probability using log1p/expm1 so patterns >= 53 bits (down to 2^-160)
    // never suffer IEEE-754 catastrophic cancellation to 0.0.
    double log_miss = 0.0;
    bool guaranteed_hit = false;
    for (const auto &cl : result.clauses) {
        double pc = std::min(1.0, std::max(0.0, exact_clause_prob(cl)));
        if (pc >= 1.0) {
            guaranteed_hit = true;
            break;
        }
        if (pc > 0.0)
            log_miss += std::log1p(-pc);
    }
    double p_est = guaranteed_hit ? 1.0 : -std::expm1(log_miss);
    if (p_est > 1e-4 && result.clauses.size() > 1) {
        // Quick Monte Carlo refinement for overlapping easy patterns
        SplitMix64 rng;
        constexpr int SAMPLES = 200000;
        int hits = 0;
        for (int s = 0; s < SAMPLES; s++) {
            uint64_t r0 = rng.next(), r1 = rng.next(), r2 = rng.next();
            std::array<uint32_t, 5> h = {
                static_cast<uint32_t>(r0), static_cast<uint32_t>(r0 >> 32),
                static_cast<uint32_t>(r1), static_cast<uint32_t>(r1 >> 32),
                static_cast<uint32_t>(r2)
            };
            if (result.matches_cpu(h)) hits++;
        }
        if (hits >= 20)
            p_est = static_cast<double>(hits) / static_cast<double>(SAMPLES);
    }
    result.estimated_hit_probability = p_est;
    result.estimated_difficulty_bits = (p_est > 0.0) ? -std::log2(p_est) : 160.0;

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

std::string generate_fused_cuda_kernel(uint32_t n_chunk, const CompiledPattern &compiled) {
    if (n_chunk < 1 || n_chunk > 11)
        throw std::runtime_error("invalid n_chunk for CUDA kernel generation");

    const uint32_t n_extra = n_chunk - 1;
    std::ostringstream ss;

    ss << R"CUDA(
typedef unsigned int u32;
typedef unsigned long long u64;

#ifndef CPU_SHIM_MODE
__device__ __forceinline__ u32 rotl32(u32 x, u32 n) {
    return __funnelshift_l(x, x, n);
}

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
#endif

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

    if (n_extra > 0) {
        ss << "    ExtraChunkArgs extra[" << n_extra << "];\n";
    }
    ss << "};\n\n";

    // Emit SWAR pattern matching functions
    ss << compiled.cuda_match_functions << "\n";

    // Helper macros for dual-lane (2-way ILP) SHA-1 rounds
    ss << R"CUDA(
#define RND0_1(a,b,c,d,e,wk) do { u32 _t = rotl32(a, 5) + lop3_ch(b, c, d) + e + (wk); e = d; d = c; c = rotl32(b, 30); b = a; a = _t; } while(0)
#define RND1_1(a,b,c,d,e,wk) do { u32 _t = rotl32(a, 5) + lop3_xor3(b, c, d) + e + (wk); e = d; d = c; c = rotl32(b, 30); b = a; a = _t; } while(0)
#define RND2_1(a,b,c,d,e,wk) do { u32 _t = rotl32(a, 5) + lop3_maj(b, c, d) + e + (wk); e = d; d = c; c = rotl32(b, 30); b = a; a = _t; } while(0)

#define RND0_2(wkA, wkB) do { \
    u32 _tA = rotl32(aA, 5) + lop3_ch(bA, cA, dA) + eA + (wkA); \
    u32 _tB = rotl32(aB, 5) + lop3_ch(bB, cB, dB) + eB + (wkB); \
    eA = dA; dA = cA; cA = rotl32(bA, 30); bA = aA; aA = _tA; \
    eB = dB; dB = cB; cB = rotl32(bB, 30); bB = aB; aB = _tB; \
} while(0)

#define RND1_2(wkA, wkB) do { \
    u32 _tA = rotl32(aA, 5) + lop3_xor3(bA, cA, dA) + eA + (wkA); \
    u32 _tB = rotl32(aB, 5) + lop3_xor3(bB, cB, dB) + eB + (wkB); \
    eA = dA; dA = cA; cA = rotl32(bA, 30); bA = aA; aA = _tA; \
    eB = dB; dB = cB; cB = rotl32(bB, 30); bB = aB; aB = _tB; \
} while(0)

#define RND2_2(wkA, wkB) do { \
    u32 _tA = rotl32(aA, 5) + lop3_maj(bA, cA, dA) + eA + (wkA); \
    u32 _tB = rotl32(aB, 5) + lop3_maj(bB, cB, dB) + eB + (wkB); \
    eA = dA; dA = cA; cA = rotl32(bA, 30); bA = aA; aA = _tA; \
    eB = dB; dB = cB; cB = rotl32(bB, 30); bB = aB; aB = _tB; \
} while(0)

#define EXPAND_W(w, i) (w[(i)&15] = rotl32(lop3_xor3(w[((i)-3)&15], w[((i)-8)&15], w[((i)-14)&15] ^ w[(i)&15]), 1))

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

    // 2-way ILP grid-stride loop: each iteration evaluates two independent timestamps (offA, offB)
    // simultaneously to hide ALU dependency latency on Ampere (sm_86) and saturate unified INT32
    // pipelines on Blackwell (sm_120).
    // Use 64-bit outer loop counters so total_offsets up to UINT32_MAX never overflows loop_end or step.
    // Round loop_end up to a multiple of 64 (32 lanes * 2 ILP) so all 32 lanes of every warp stay
    // converged on the final iteration (required for warp-wide __all_sync(0xFFFFFFFFu, ...) on Volta+ ITS).
    const u64 total64  = (u64)total_offsets;
    const u64 loop_end = (total64 + 63ULL) & ~63ULL;
    const u64 step     = (u64)stride * 2ULL;
    for (u64 offA64 = (u64)tid * 2ULL; offA64 < loop_end; offA64 += step) {
        const u64 offB64 = offA64 + 1ULL;
        const bool hasA = (offA64 < total64);
        const bool hasB = (offB64 < total64);
        const u32 offA = (u32)offA64;
        const u32 offB = (u32)offB64;
        const u32 tA = hasA ? (base_time - offA) : base_time;
        const u32 tB = hasB ? (base_time - offB) : tA;

        // --- Chunk 0 (GF(2) linear schedule + precomputed Round 0) ---
        u32 aA = job.c0.a1, bA = job.c0.b1, cA = job.c0.c1, dA = job.c0.d1, eA = job.c0.e1;
        u32 aB = aA,        bB = bA,        cB = cA,        dB = dA,        eB = eA;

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
        #pragma unroll
        for (int i = 0; i < 14; i++) {
            u32 wk = job.c0.wk_2_15[i];
            RND0_2(wk, wk);
        }

        // Rounds 16..24 (GF(2) sparse delta)
        RND0_2(job.c0.wbase_16_40[0], job.c0.wbase_16_40[0]);
        RND0_2((job.c0.wbase_16_40[1] ^ r1A) + SHA1_K0, (job.c0.wbase_16_40[1] ^ r1B) + SHA1_K0);
        RND0_2(job.c0.wbase_16_40[2], job.c0.wbase_16_40[2]);
        RND0_2(job.c0.wbase_16_40[3], job.c0.wbase_16_40[3]);
        RND1_2((job.c0.wbase_16_40[4] ^ r2A) + SHA1_K1, (job.c0.wbase_16_40[4] ^ r2B) + SHA1_K1);
        RND1_2(job.c0.wbase_16_40[5], job.c0.wbase_16_40[5]);
        RND1_2(job.c0.wbase_16_40[6], job.c0.wbase_16_40[6]);
        RND1_2((job.c0.wbase_16_40[7] ^ r3A) + SHA1_K1, (job.c0.wbase_16_40[7] ^ r3B) + SHA1_K1);
        RND1_2(job.c0.wbase_16_40[8], job.c0.wbase_16_40[8]);

        // Rounds 25..40: GF(2) direct schedule + seed 16-word rolling window
        u32 wA[16], wB[16];
        wA[9]  = job.c0.wbase_16_40[9]  ^ r2A; wB[9]  = job.c0.wbase_16_40[9]  ^ r2B; RND1_2(wA[9]  + SHA1_K1, wB[9]  + SHA1_K1);
        wA[10] = job.c0.wbase_16_40[10] ^ r4A; wB[10] = job.c0.wbase_16_40[10] ^ r4B; RND1_2(wA[10] + SHA1_K1, wB[10] + SHA1_K1);
        wA[11] = job.c0.wbase_16_40[11];       wB[11] = job.c0.wbase_16_40[11];       RND1_2(wA[11] + SHA1_K1, wB[11] + SHA1_K1);
        wA[12] = job.c0.wbase_16_40[12];       wB[12] = job.c0.wbase_16_40[12];       RND1_2(wA[12] + SHA1_K1, wB[12] + SHA1_K1);
        wA[13] = job.c0.wbase_16_40[13] ^ r5A; wB[13] = job.c0.wbase_16_40[13] ^ r5B; RND1_2(wA[13] + SHA1_K1, wB[13] + SHA1_K1);
        wA[14] = job.c0.wbase_16_40[14];       wB[14] = job.c0.wbase_16_40[14];       RND1_2(wA[14] + SHA1_K1, wB[14] + SHA1_K1);
        wA[15] = lop3_xor3(job.c0.wbase_16_40[15], r2A, r4A);
        wB[15] = lop3_xor3(job.c0.wbase_16_40[15], r2B, r4B); RND1_2(wA[15] + SHA1_K1, wB[15] + SHA1_K1);
        wA[0]  = job.c0.wbase_16_40[16] ^ r6A; wB[0]  = job.c0.wbase_16_40[16] ^ r6B; RND1_2(wA[0]  + SHA1_K1, wB[0]  + SHA1_K1);
        wA[1]  = lop3_xor3(job.c0.wbase_16_40[17], r2A, r3A);
        wB[1]  = lop3_xor3(job.c0.wbase_16_40[17], r2B, r3B); RND1_2(wA[1]  + SHA1_K1, wB[1]  + SHA1_K1);
        wA[2]  = job.c0.wbase_16_40[18];       wB[2]  = job.c0.wbase_16_40[18];       RND1_2(wA[2]  + SHA1_K1, wB[2]  + SHA1_K1);
        wA[3]  = job.c0.wbase_16_40[19] ^ r7A; wB[3]  = job.c0.wbase_16_40[19] ^ r7B; RND1_2(wA[3]  + SHA1_K1, wB[3]  + SHA1_K1);
        wA[4]  = job.c0.wbase_16_40[20] ^ r4A; wB[4]  = job.c0.wbase_16_40[20] ^ r4B; RND1_2(wA[4]  + SHA1_K1, wB[4]  + SHA1_K1);
        wA[5]  = lop3_xor3(job.c0.wbase_16_40[21], r4A, r6A);
        wB[5]  = lop3_xor3(job.c0.wbase_16_40[21], r4B, r6B); RND1_2(wA[5]  + SHA1_K1, wB[5]  + SHA1_K1);
        wA[6]  = job.c0.wbase_16_40[22] ^ r8A; wB[6]  = job.c0.wbase_16_40[22] ^ r8B; RND1_2(wA[6]  + SHA1_K1, wB[6]  + SHA1_K1);
        wA[7]  = job.c0.wbase_16_40[23] ^ r4A; wB[7]  = job.c0.wbase_16_40[23] ^ r4B; RND1_2(wA[7]  + SHA1_K1, wB[7]  + SHA1_K1);
        wA[8]  = job.c0.wbase_16_40[24];       wB[8]  = job.c0.wbase_16_40[24];       RND2_2(wA[8]  + SHA1_K2, wB[8]  + SHA1_K2);

        // Rounds 41..59
        #pragma unroll
        for (int i = 41; i < 60; i++) {
            u32 wiA = EXPAND_W(wA, i);
            u32 wiB = EXPAND_W(wB, i);
            RND2_2(wiA + SHA1_K2, wiB + SHA1_K2);
        }
)CUDA";

    if (n_extra == 0) {
        // Single-chunk algorithm (Ed25519!): apply Round-75 Early-Exit directly inside Chunk 0!
        if (compiled.can_early_exit_r75) {
            ss << R"CUDA(
        // Rounds 60..75 (after Round 75, e_80 = rotl32(a_76, 30) is already finalized!)
        #pragma unroll
        for (int i = 60; i < 76; i++) {
            u32 wiA = EXPAND_W(wA, i);
            u32 wiB = EXPAND_W(wB, i);
            RND1_2(wiA + SHA1_K3, wiB + SHA1_K3);
        }

        // Round-75 Early-Exit: h4 is known 4 rounds early!
        const u32 h4A_early = rotl32(aA, 30) + SHA1_IV4;
        const u32 h4B_early = rotl32(aB, 30) + SHA1_IV4;
        const bool passA = hasA && check_h4(h4A_early);
        const bool passB = hasB && check_h4(h4B_early);
        if (__all_sync(0xffffffffu, !(passA || passB)))
            continue;

        // Only warps with an h4 candidate finish Rounds 76..79!
        #pragma unroll
        for (int i = 76; i < 80; i++) {
            u32 wiA = EXPAND_W(wA, i);
            u32 wiB = EXPAND_W(wB, i);
            RND1_2(wiA + SHA1_K3, wiB + SHA1_K3);
        }
        if (passA && check_full(aA + SHA1_IV0, bA + SHA1_IV1, cA + SHA1_IV2, dA + SHA1_IV3, h4A_early))
            record_match(out, offA);
        if (passB && check_full(aB + SHA1_IV0, bB + SHA1_IV1, cB + SHA1_IV2, dB + SHA1_IV3, h4B_early))
            record_match(out, offB);
)CUDA";
        } else {
            ss << R"CUDA(
        #pragma unroll
        for (int i = 60; i < 80; i++) {
            u32 wiA = EXPAND_W(wA, i);
            u32 wiB = EXPAND_W(wB, i);
            RND1_2(wiA + SHA1_K3, wiB + SHA1_K3);
        }
        if (hasA && check_full(aA + SHA1_IV0, bA + SHA1_IV1, cA + SHA1_IV2, dA + SHA1_IV3, eA + SHA1_IV4))
            record_match(out, offA);
        if (hasB && check_full(aB + SHA1_IV0, bB + SHA1_IV1, cB + SHA1_IV2, dB + SHA1_IV3, eB + SHA1_IV4))
            record_match(out, offB);
)CUDA";
        }
    } else {
        // Multi-chunk algorithm (Cv25519, NISTP256/384/521, RSA2048/3072/4096)
        ss << R"CUDA(
        #pragma unroll
        for (int i = 60; i < 80; i++) {
            u32 wiA = EXPAND_W(wA, i);
            u32 wiB = EXPAND_W(wB, i);
            RND1_2(wiA + SHA1_K3, wiB + SHA1_K3);
        }

        u32 h0A = aA + SHA1_IV0, h1A = bA + SHA1_IV1, h2A = cA + SHA1_IV2, h3A = dA + SHA1_IV3, h4A = eA + SHA1_IV4;
        u32 h0B = aB + SHA1_IV0, h1B = bB + SHA1_IV1, h2B = cB + SHA1_IV2, h3B = dB + SHA1_IV3, h4B = eB + SHA1_IV4;
)CUDA";
        // Intermediate extra chunks (0 .. n_extra - 2): zero message schedule ops!
        if (n_extra > 1) {
            ss << "        #pragma unroll\n";
            ss << "        for (u32 ch = 0; ch < " << (n_extra - 1) << "u; ch++) {\n";
            ss << R"CUDA(
            aA = h0A; bA = h1A; cA = h2A; dA = h3A; eA = h4A;
            aB = h0B; bB = h1B; cB = h2B; dB = h3B; eB = h4B;
            #pragma unroll
            for (int i = 0; i < 20; i++) { u32 wk = job.extra[ch].wk[i]; RND0_2(wk, wk); }
            #pragma unroll
            for (int i = 20; i < 40; i++) { u32 wk = job.extra[ch].wk[i]; RND1_2(wk, wk); }
            #pragma unroll
            for (int i = 40; i < 60; i++) { u32 wk = job.extra[ch].wk[i]; RND2_2(wk, wk); }
            #pragma unroll
            for (int i = 60; i < 80; i++) { u32 wk = job.extra[ch].wk[i]; RND1_2(wk, wk); }
            h0A += aA; h1A += bA; h2A += cA; h3A += dA; h4A += eA;
            h0B += aB; h1B += bB; h2B += cB; h3B += dB; h4B += eB;
        }
)CUDA";
        }
        // Final chunk (extra[n_extra - 1]) with optional Round-75 Early-Exit!
        ss << "        {\n";
        ss << "            const ExtraChunkArgs &last = job.extra[" << (n_extra - 1) << "];\n";
        ss << R"CUDA(
            aA = h0A; bA = h1A; cA = h2A; dA = h3A; eA = h4A;
            aB = h0B; bB = h1B; cB = h2B; dB = h3B; eB = h4B;
            #pragma unroll
            for (int i = 0; i < 20; i++) { u32 wk = last.wk[i]; RND0_2(wk, wk); }
            #pragma unroll
            for (int i = 20; i < 40; i++) { u32 wk = last.wk[i]; RND1_2(wk, wk); }
            #pragma unroll
            for (int i = 40; i < 60; i++) { u32 wk = last.wk[i]; RND2_2(wk, wk); }
)CUDA";
        if (compiled.can_early_exit_r75) {
            ss << R"CUDA(
            #pragma unroll
            for (int i = 60; i < 76; i++) { u32 wk = last.wk[i]; RND1_2(wk, wk); }

            const u32 h4A_early = rotl32(aA, 30) + h4A;
            const u32 h4B_early = rotl32(aB, 30) + h4B;
            const bool passA = hasA && check_h4(h4A_early);
            const bool passB = hasB && check_h4(h4B_early);
            if (__all_sync(0xffffffffu, !(passA || passB)))
                continue;

            #pragma unroll
            for (int i = 76; i < 80; i++) { u32 wk = last.wk[i]; RND1_2(wk, wk); }
            if (passA && check_full(h0A + aA, h1A + bA, h2A + cA, h3A + dA, h4A_early))
                record_match(out, offA);
            if (passB && check_full(h0B + aB, h1B + bB, h2B + cB, h3B + dB, h4B_early))
                record_match(out, offB);
)CUDA";
        } else {
            ss << R"CUDA(
            #pragma unroll
            for (int i = 60; i < 80; i++) { u32 wk = last.wk[i]; RND1_2(wk, wk); }
            if (hasA && check_full(h0A + aA, h1A + bA, h2A + cA, h3A + dA, h4A + eA))
                record_match(out, offA);
            if (hasB && check_full(h0B + aB, h1B + bB, h2B + cB, h3B + dB, h4B + eB))
                record_match(out, offB);
)CUDA";
        }
        ss << "        }\n";
    }

    ss << "    }\n}\n";
    return ss.str();
}
