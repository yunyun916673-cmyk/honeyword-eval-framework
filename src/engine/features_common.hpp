#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace hw {

using u32 = uint32_t;
using u64 = uint64_t;

constexpr u32 VOCAB = 96; // 0=BOS, 1=EOS, 2..95 = ASCII 33..126
constexpr size_t M_FEATURES = 9;

inline const std::array<std::string, M_FEATURES> FEATURE_NAMES = {
    "f_dict",
    "f_nn_lev",
    "f_nn_kbd",
    "f_grp_lev",
    "f_markov",
    "f_pcfg",
    "f_entropy",
    "f_charclass",
    "f_length"
};

// ---------------------------------------------------------------------------
// Minimal zero-dependency JSON parser for strict JSONL input
// ---------------------------------------------------------------------------
struct JsonVal {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;
};

class JsonParser {
    const std::string& s_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n'))
            pos_++;
    }

    std::string parse_str() {
        if (pos_ >= s_.size() || s_[pos_] != '"') throw std::runtime_error("Expected '\"'");
        pos_++;
        std::string out;
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos_ >= s_.size()) throw std::runtime_error("Unterminated escape");
                char e = s_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > s_.size()) throw std::runtime_error("Bad unicode escape");
                        unsigned int code = std::stoul(s_.substr(pos_, 4), nullptr, 16);
                        pos_ += 4;
                        if (code < 128) out.push_back(static_cast<char>(code));
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated string");
    }

    JsonVal parse_val() {
        skip_ws();
        if (pos_ >= s_.size()) throw std::runtime_error("Unexpected EOF");
        char c = s_[pos_];
        JsonVal v;
        if (c == '"') {
            v.type = JsonVal::STR;
            v.str = parse_str();
            return v;
        }
        if (c == '{') {
            v.type = JsonVal::OBJ;
            pos_++;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == '}') { pos_++; return v; }
            while (true) {
                skip_ws();
                std::string k = parse_str();
                skip_ws();
                if (pos_ >= s_.size() || s_[pos_] != ':') throw std::runtime_error("Expected ':'");
                pos_++;
                v.obj[k] = parse_val();
                skip_ws();
                if (pos_ < s_.size() && s_[pos_] == ',') { pos_++; continue; }
                if (pos_ < s_.size() && s_[pos_] == '}') { pos_++; break; }
                throw std::runtime_error("Expected ',' or '}'");
            }
            return v;
        }
        if (c == '[') {
            v.type = JsonVal::ARR;
            pos_++;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ']') { pos_++; return v; }
            while (true) {
                v.arr.push_back(parse_val());
                skip_ws();
                if (pos_ < s_.size() && s_[pos_] == ',') { pos_++; continue; }
                if (pos_ < s_.size() && s_[pos_] == ']') { pos_++; break; }
                throw std::runtime_error("Expected ',' or ']'");
            }
            return v;
        }
        if (s_.compare(pos_, 4, "true") == 0) { v.type = JsonVal::BOOL; v.b = true; pos_ += 4; return v; }
        if (s_.compare(pos_, 5, "false") == 0) { v.type = JsonVal::BOOL; v.b = false; pos_ += 5; return v; }
        if (s_.compare(pos_, 4, "null") == 0) { v.type = JsonVal::NUL; pos_ += 4; return v; }
        size_t endp = pos_;
        while (endp < s_.size() && (std::isdigit(static_cast<unsigned char>(s_[endp])) ||
               s_[endp] == '-' || s_[endp] == '+' || s_[endp] == '.' || s_[endp] == 'e' || s_[endp] == 'E')) {
            endp++;
        }
        v.type = JsonVal::NUM;
        v.num = std::stod(s_.substr(pos_, endp - pos_));
        pos_ = endp;
        return v;
    }

public:
    explicit JsonParser(const std::string& s) : s_(s) {}
    JsonVal parse() { return parse_val(); }
};

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out.push_back(c);
    }
    return out;
}

struct AccountRecord {
    std::string account_id;
    std::string stratum;
    std::string status;
    std::string real_password;
    int real_index = -1;
    std::vector<std::string> sweetwords;
};

inline std::vector<AccountRecord> load_sweetwords_jsonl(const std::string& path) {
    std::ifstream fin(path);
    if (!fin) throw std::runtime_error("Cannot open JSONL: " + path);
    std::vector<AccountRecord> rows;
    std::string line;
    while (std::getline(fin, line)) {
        if (line.empty()) continue;
        JsonVal j = JsonParser(line).parse();
        AccountRecord rec;
        if (j.obj.count("account_id")) rec.account_id = j.obj["account_id"].str;
        if (j.obj.count("stratum") && j.obj["stratum"].type == JsonVal::STR) rec.stratum = j.obj["stratum"].str;
        if (j.obj.count("status")) rec.status = j.obj["status"].str;
        if (j.obj.count("real_password")) rec.real_password = j.obj["real_password"].str;
        if (j.obj.count("real_index") && j.obj["real_index"].type == JsonVal::NUM)
            rec.real_index = static_cast<int>(j.obj["real_index"].num);
        if (j.obj.count("sweetwords") && j.obj["sweetwords"].type == JsonVal::ARR) {
            rec.sweetwords.reserve(j.obj["sweetwords"].arr.size());
            for (const auto& item : j.obj["sweetwords"].arr) {
                rec.sweetwords.push_back(item.str);
            }
        }
        rows.push_back(std::move(rec));
    }
    return rows;
}

// ---------------------------------------------------------------------------
// Fast Levenshtein & QWERTY 2D Keyboard Grid DP Distance
// ---------------------------------------------------------------------------
inline int levenshtein_dist(const std::string& a, const std::string& b) {
    const size_t n = a.size(), m = b.size();
    if (n == 0) return static_cast<int>(m);
    if (m == 0) return static_cast<int>(n);
    std::vector<int> prev(m + 1), cur(m + 1);
    for (size_t j = 0; j <= m; j++) prev[j] = static_cast<int>(j);
    for (size_t i = 1; i <= n; i++) {
        cur[0] = static_cast<int>(i);
        for (size_t j = 1; j <= m; j++) {
            int cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
            cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost});
        }
        std::swap(prev, cur);
    }
    return prev[m];
}

struct KeyPos {
    double x = -1.0;
    double y = -1.0;
    bool shift = false;
    bool valid = false;
};

inline const std::array<KeyPos, 128>& qwerty_table() {
    static const std::array<KeyPos, 128> tbl = []() {
        std::array<KeyPos, 128> t{};
        const char* rows_lo[4] = {
            "`1234567890-=",
            "qwertyuiop[]\\",
            "asdfghjkl;'",
            "zxcvbnm,./"
        };
        const char* rows_hi[4] = {
            "~!@#$%^&*()_+",
            "QWERTYUIOP{}|",
            "ASDFGHJKL:\"",
            "ZXCVBNM<>?"
        };
        const double x_off[4] = {0.0, 0.5, 0.75, 1.25};
        for (int r = 0; r < 4; r++) {
            for (int c = 0; rows_lo[r][c] != '\0'; c++) {
                unsigned char lo = static_cast<unsigned char>(rows_lo[r][c]);
                unsigned char hi = static_cast<unsigned char>(rows_hi[r][c]);
                t[lo] = {x_off[r] + c, static_cast<double>(r), false, true};
                t[hi] = {x_off[r] + c, static_cast<double>(r), true, true};
            }
        }
        return t;
    }();
    return tbl;
}

inline double keyboard_dist(const std::string& a, const std::string& b, double c_shift) {
    const auto& tbl = qwerty_table();
    const size_t n = a.size(), m = b.size();
    constexpr double INS_DEL = 1.5;
    std::vector<double> prev(m + 1), cur(m + 1);
    for (size_t j = 0; j <= m; j++) prev[j] = INS_DEL * static_cast<double>(j);
    for (size_t i = 1; i <= n; i++) {
        cur[0] = INS_DEL * static_cast<double>(i);
        unsigned char ca = static_cast<unsigned char>(a[i - 1]);
        const KeyPos& pa = (ca < 128) ? tbl[ca] : tbl[0];
        for (size_t j = 1; j <= m; j++) {
            unsigned char cb = static_cast<unsigned char>(b[j - 1]);
            double sub = 0.0;
            if (ca != cb) {
                const KeyPos& pb = (cb < 128) ? tbl[cb] : tbl[0];
                if (pa.valid && pb.valid) {
                    double dx = pa.x - pb.x;
                    double dy = pa.y - pb.y;
                    sub = std::sqrt(dx * dx + dy * dy) + ((pa.shift != pb.shift) ? c_shift : 0.0);
                } else {
                    sub = 2.0;
                }
            }
            cur[j] = std::min({prev[j] + INS_DEL, cur[j - 1] + INS_DEL, prev[j - 1] + sub});
        }
        std::swap(prev, cur);
    }
    return prev[m];
}

// ---------------------------------------------------------------------------
// Split-C Frozen Model Assets (Dict, Markov o2/o3/o4, PCFG)
// ---------------------------------------------------------------------------
struct ModelConfig {
    int k_target = 20;
    std::string nn_mode = "nn1"; // nn1 | nn2 | median
    double c_shift = 1.0;
    int markov_order = 3;        // 2 | 3 | 4
    double alpha_smooth = 1e-3;
    double eps_pcfg = 1e-9;
};

struct SplitCAssets {
    std::unordered_map<std::string, u32> dict_rank;
    u32 dict_size = 500000;

    // Markov tables (loaded on demand for chosen order)
    int loaded_order = 0;
    std::vector<u64> m2;
    std::vector<u64> m2_ctx;
    std::vector<u64> m3;
    std::vector<u64> m3_ctx;
    std::vector<u64> m4_ctx;
    std::vector<u32> m4_keys;
    std::vector<u64> m4_vals;

    // PCFG tables
    std::unordered_map<std::string, double> pcfg_struct;
    std::unordered_map<std::string, double> pcfg_term;

    void load_dict(const std::string& dict_path) {
        std::ifstream fin(dict_path);
        if (!fin) throw std::runtime_error("Cannot open dict: " + dict_path);
        dict_rank.clear();
        dict_rank.reserve(600000);
        std::string line;
        u32 max_r = 0;
        while (std::getline(fin, line)) {
            auto t1 = line.find('\t');
            if (t1 == std::string::npos) continue;
            auto t2 = line.find('\t', t1 + 1);
            if (t2 == std::string::npos) continue;
            u32 rank = static_cast<u32>(std::stoul(line.substr(0, t1)));
            std::string pw = line.substr(t2 + 1);
            dict_rank[pw] = rank;
            if (rank > max_r) max_r = rank;
        }
        dict_size = (max_r > 0) ? max_r : 500000;
    }

    void load_split_c(const std::string& dir, int markov_order) {
        loaded_order = markov_order;
        if (markov_order == 2) {
            std::ifstream f(dir + "/markov_o2.bin", std::ios::binary);
            if (!f) throw std::runtime_error("Cannot open markov_o2.bin");
            m2.assign(VOCAB * VOCAB, 0);
            f.read(reinterpret_cast<char*>(m2.data()), static_cast<std::streamsize>(m2.size() * sizeof(u64)));
            m2_ctx.assign(VOCAB, 0);
            for (u32 c = 0; c < VOCAB; c++) {
                u64 s = 0;
                for (u32 v = 0; v < VOCAB; v++) s += m2[c * VOCAB + v];
                m2_ctx[c] = s;
            }
        } else if (markov_order == 3) {
            std::ifstream f(dir + "/markov_o3.bin", std::ios::binary);
            if (!f) throw std::runtime_error("Cannot open markov_o3.bin");
            m3.assign(VOCAB * VOCAB * VOCAB, 0);
            f.read(reinterpret_cast<char*>(m3.data()), static_cast<std::streamsize>(m3.size() * sizeof(u64)));
            m3_ctx.assign(VOCAB * VOCAB, 0);
            for (u32 c = 0; c < VOCAB * VOCAB; c++) {
                u64 s = 0;
                for (u32 v = 0; v < VOCAB; v++) s += m3[c * VOCAB + v];
                m3_ctx[c] = s;
            }
        } else if (markov_order == 4) {
            std::ifstream f(dir + "/markov_o4.bin", std::ios::binary);
            if (!f) throw std::runtime_error("Cannot open markov_o4.bin");
            m4_ctx.assign(VOCAB * VOCAB * VOCAB, 0);
            f.read(reinterpret_cast<char*>(m4_ctx.data()), static_cast<std::streamsize>(m4_ctx.size() * sizeof(u64)));
            u64 n_entries = 0;
            f.read(reinterpret_cast<char*>(&n_entries), sizeof(u64));
            m4_keys.resize(n_entries);
            m4_vals.resize(n_entries);
            for (u64 i = 0; i < n_entries; i++) {
                f.read(reinterpret_cast<char*>(&m4_keys[i]), sizeof(u32));
                f.read(reinterpret_cast<char*>(&m4_vals[i]), sizeof(u64));
            }
        } else {
            throw std::runtime_error("Unsupported markov_order");
        }

        // Load PCFG
        {
            std::ifstream f(dir + "/pcfg_struct.tsv");
            if (!f) throw std::runtime_error("Cannot open pcfg_struct.tsv");
            pcfg_struct.clear();
            pcfg_struct.reserve(30000);
            std::string line;
            while (std::getline(f, line)) {
                auto t = line.find('\t');
                if (t == std::string::npos) continue;
                pcfg_struct[line.substr(0, t)] = std::stod(line.substr(t + 1));
            }
        }
        {
            std::ifstream f(dir + "/pcfg_term.tsv");
            if (!f) throw std::runtime_error("Cannot open pcfg_term.tsv");
            pcfg_term.clear();
            pcfg_term.reserve(1000000);
            std::string line;
            while (std::getline(f, line)) {
                auto t1 = line.find('\t');
                if (t1 == std::string::npos) continue;
                auto t2 = line.find('\t', t1 + 1);
                if (t2 == std::string::npos) continue;
                pcfg_term[line.substr(0, t2)] = std::stod(line.substr(t2 + 1));
            }
        }
    }

    inline double score_dict(const std::string& pw) const {
        auto it = dict_rank.find(pw);
        if (it == dict_rank.end()) return -static_cast<double>(dict_size + 1);
        return -static_cast<double>(it->second);
    }

    inline double score_markov(const std::string& pw, double alpha) const {
        auto cid = [](unsigned char c) -> u32 {
            if (c < 33 || c > 126) return 1;
            return static_cast<u32>(c - 33 + 2);
        };
        double logp = 0.0;
        u32 p3 = 0, p2 = 0, p1 = 0;
        const size_t steps = pw.size() + 1;
        for (size_t idx = 0; idx < steps; idx++) {
            u32 cur = (idx < pw.size()) ? cid(static_cast<unsigned char>(pw[idx])) : 1;
            u64 num = 0, den = 0;
            if (loaded_order == 2) {
                num = m2[p1 * VOCAB + cur];
                den = m2_ctx[p1];
            } else if (loaded_order == 3) {
                u32 ctx = p2 * VOCAB + p1;
                num = m3[ctx * VOCAB + cur];
                den = m3_ctx[ctx];
            } else {
                u32 ctx3 = (p3 * VOCAB + p2) * VOCAB + p1;
                den = m4_ctx[ctx3];
                u32 key = ctx3 * VOCAB + cur;
                auto it = std::lower_bound(m4_keys.begin(), m4_keys.end(), key);
                if (it != m4_keys.end() && *it == key) {
                    num = m4_vals[static_cast<size_t>(it - m4_keys.begin())];
                }
            }
            double prob = (static_cast<double>(num) + alpha) /
                          (static_cast<double>(den) + alpha * static_cast<double>(VOCAB));
            logp += std::log(prob);
            p3 = p2;
            p2 = p1;
            p1 = cur;
        }
        return logp / static_cast<double>(steps);
    }

    inline double score_pcfg(const std::string& pw, double eps) const {
        auto tag_of = [](unsigned char c) -> char {
            if (std::isalpha(c)) return 'L';
            if (std::isdigit(c)) return 'D';
            return 'S';
        };
        std::string st;
        double logp = 0.0;
        size_t i = 0, n = pw.size();
        while (i < n) {
            char cls = tag_of(static_cast<unsigned char>(pw[i]));
            size_t j = i;
            std::string tok;
            while (j < n && tag_of(static_cast<unsigned char>(pw[j])) == cls) {
                unsigned char c = static_cast<unsigned char>(pw[j]);
                tok.push_back(cls == 'L' ? static_cast<char>(std::tolower(c)) : static_cast<char>(c));
                j++;
            }
            std::string tag = std::string(1, cls) + std::to_string(j - i);
            st += tag;
            auto it = pcfg_term.find(tag + "\t" + tok);
            double pt = (it != pcfg_term.end()) ? std::max(it->second, eps) : eps;
            logp += std::log(pt);
            i = j;
        }
        auto sit = pcfg_struct.find(st);
        double ps = (sit != pcfg_struct.end()) ? std::max(sit->second, eps) : eps;
        logp += std::log(ps);
        return logp;
    }
};

inline double score_entropy(const std::string& pw) {
    if (pw.empty()) return 0.0;
    std::array<int, 128> cnt{};
    for (unsigned char c : pw) {
        if (c < 128) cnt[c]++;
    }
    double n = static_cast<double>(pw.size());
    double ent = 0.0;
    for (int v : cnt) {
        if (v > 0) {
            double p = static_cast<double>(v) / n;
            ent -= p * std::log2(p);
        }
    }
    return ent;
}

inline double score_charclass(const std::string& pw) {
    // Permutation-symmetric distance from empirical Split-C charclass centroid [0.68, 0.04, 0.27, 0.01]
    // Guarantees exact tie (D_KS = 0) if all sweetwords preserve identical charclass proportions.
    if (pw.empty()) return 0.0;
    int lo = 0, up = 0, dg = 0, sy = 0;
    for (unsigned char c : pw) {
        if (std::islower(c)) lo++;
        else if (std::isupper(c)) up++;
        else if (std::isdigit(c)) dg++;
        else sy++;
    }
    double n = static_cast<double>(pw.size());
    double d0 = (lo / n) - 0.68;
    double d1 = (up / n) - 0.04;
    double d2 = (dg / n) - 0.27;
    double d3 = (sy / n) - 0.01;
    return std::sqrt(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3);
}

// Compute M = 9 features for every sweetword in W (size k)
inline std::vector<std::array<double, M_FEATURES>> compute_set_features(
    const std::vector<std::string>& W,
    const SplitCAssets& assets,
    const ModelConfig& cfg
) {
    const size_t k = W.size();
    std::vector<std::array<double, M_FEATURES>> feats(k);

    // Pairwise Levenshtein and Keyboard distance matrices
    std::vector<std::vector<int>> lev_mat(k, std::vector<int>(k, 0));
    std::vector<std::vector<double>> kbd_mat(k, std::vector<double>(k, 0.0));
    for (size_t i = 0; i < k; i++) {
        for (size_t j = i + 1; j < k; j++) {
            int ld = levenshtein_dist(W[i], W[j]);
            double kd = keyboard_dist(W[i], W[j], cfg.c_shift);
            lev_mat[i][j] = lev_mat[j][i] = ld;
            kbd_mat[i][j] = kbd_mat[j][i] = kd;
        }
    }

    auto agg_nn = [&](std::vector<double>& vals) -> double {
        if (vals.empty()) return 0.0;
        std::sort(vals.begin(), vals.end());
        if (cfg.nn_mode == "nn1") return vals[0];
        if (cfg.nn_mode == "nn2") return vals.size() >= 2 ? vals[1] : vals[0];
        // median
        size_t m = vals.size();
        return (m % 2 == 1) ? vals[m / 2] : 0.5 * (vals[m / 2 - 1] + vals[m / 2]);
    };

    std::vector<double> tmp_lev, tmp_kbd;
    tmp_lev.reserve(k);
    tmp_kbd.reserve(k);

    for (size_t i = 0; i < k; i++) {
        tmp_lev.clear();
        tmp_kbd.clear();
        double sum_lev = 0.0;
        for (size_t j = 0; j < k; j++) {
            if (i == j) continue;
            tmp_lev.push_back(static_cast<double>(lev_mat[i][j]));
            tmp_kbd.push_back(kbd_mat[i][j]);
            sum_lev += static_cast<double>(lev_mat[i][j]);
        }

        feats[i][0] = assets.score_dict(W[i]);
        feats[i][1] = agg_nn(tmp_lev);
        feats[i][2] = agg_nn(tmp_kbd);
        feats[i][3] = (k > 1) ? (sum_lev / static_cast<double>(k - 1)) : 0.0;
        feats[i][4] = assets.score_markov(W[i], cfg.alpha_smooth);
        feats[i][5] = assets.score_pcfg(W[i], cfg.eps_pcfg);
        feats[i][6] = score_entropy(W[i]);
        feats[i][7] = score_charclass(W[i]);
        feats[i][8] = static_cast<double>(W[i].size());
    }
    return feats;
}

// ---------------------------------------------------------------------------
// Attacker-side Taiwan Rules Scorer (strictly uses tw_attack_lexicon.json ONLY)
// ---------------------------------------------------------------------------
struct TwRuleScorer {
    std::unordered_set<std::string> surnames;
    std::unordered_set<std::string> places;
    std::unordered_set<std::string> zhuyin;
    std::unordered_set<std::string> slang;

    void load(const std::string& path) {
        std::ifstream fin(path);
        if (!fin) throw std::runtime_error("Cannot open tw_attack_lexicon: " + path);
        std::stringstream ss;
        ss << fin.rdbuf();
        JsonVal root = JsonParser(ss.str()).parse();
        const auto& r = root.obj.at("roots").obj;
        auto fill = [&](const std::string& key, std::unordered_set<std::string>& dst) {
            dst.clear();
            if (!r.count(key)) return;
            for (const auto& item : r.at(key).arr) dst.insert(item.str);
        };
        fill("surnames", surnames);
        fill("places_pinyin", places);
        fill("zhuyin_tokens", zhuyin);
        fill("slang_trends", slang);
    }

    static bool is_tw_mobile(const std::string& pw) {
        if (pw.size() != 10 || pw[0] != '0' || pw[1] != '9') return false;
        for (char c : pw) if (!std::isdigit(static_cast<unsigned char>(c))) return false;
        return true;
    }

    static bool has_zhuyin_key_pattern(const std::string& low) {
        // Zhuyin keyboard keys use punctuation ; , . / - mixed with lowercase + tone digits 3,4,6,7
        int punct_zh = 0, tone_after_alpha = 0, alpha_cnt = 0;
        for (size_t i = 0; i < low.size(); i++) {
            char c = low[i];
            if (c == ';' || c == ',' || c == '.' || c == '/' || c == '-') punct_zh++;
            if (std::isalpha(static_cast<unsigned char>(c))) alpha_cnt++;
            if (i > 0 && (c == '3' || c == '4' || c == '6' || c == '7')) {
                char prev = low[i - 1];
                if (std::isalpha(static_cast<unsigned char>(prev)) || prev == ';' || prev == ',' || prev == '.' || prev == '/') {
                    tone_after_alpha++;
                }
            }
        }
        return (punct_zh >= 1 && alpha_cnt >= 2 && tone_after_alpha >= 1) ||
               (alpha_cnt >= 3 && tone_after_alpha >= 2 && low.size() <= 14);
    }

    static bool is_pinyin_like(const std::string& stem) {
        // General Mandarin Romanization (Wade-Giles / Hanyu Pinyin) structural check
        static const std::vector<std::string> markers = {
            "hs", "ts", "ch", "sh", "zh", "ng", "ia", "iu", "uo", "ai", "ei", "ao", "ou", "ui", "an", "en"
        };
        if (stem.size() < 4 || stem.size() > 12) return false;
        int hits = 0;
        for (const auto& m : markers) {
            if (stem.find(m) != std::string::npos) hits++;
        }
        // Ends with typical Mandarin vowel or n/g
        char last = stem.back();
        bool valid_end = (last == 'a' || last == 'e' || last == 'i' || last == 'o' || last == 'u' || last == 'n' || last == 'g');
        return valid_end && hits >= 2;
    }

    double score(const std::string& pw) const {
        double sc = 0.0;
        std::string low = pw;
        for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

        // 1. Mobile 09xxxxxxxx (general structure + attack odd-op bonus)
        if (is_tw_mobile(low)) {
            sc += 4.5;
            if (low[2] == '1' || low[2] == '3' || low[2] == '5' || low[2] == '7' || low[2] == '9') sc += 0.5;
            return sc;
        }

        // 2. Leading alpha stem vs attack lexicon (disjoint from synth-only roots)
        size_t pos = 0;
        while (pos < low.size() && std::isalpha(static_cast<unsigned char>(low[pos]))) pos++;
        std::string stem = low.substr(0, pos);
        std::string tail = low.substr(pos);

        bool matched_lex = false;
        if (stem.size() >= 2) {
            if (surnames.count(stem)) { sc += 4.0; matched_lex = true; }
            else if (places.count(stem)) { sc += 3.5; matched_lex = true; }
            else if (slang.count(stem)) { sc += 2.2; matched_lex = true; }
        }

        // 3. Zhuyin attack lexicon prefix match
        for (size_t L = std::min<size_t>(low.size(), 12); L >= 4; L--) {
            if (zhuyin.count(low.substr(0, L))) {
                sc += 4.2;
                matched_lex = true;
                break;
            }
        }

        // 4. General Taiwan structural cues (lexicon-free generalization)
        if (!matched_lex && is_pinyin_like(stem) && !tail.empty()) {
            sc += 1.6;
        }
        if (has_zhuyin_key_pattern(low)) {
            sc += 2.6;
        }

        // 5. Taiwan cultural / ROC & Western date suffixes
        std::string digits;
        for (char c : tail) if (std::isdigit(static_cast<unsigned char>(c))) digits.push_back(c);
        if (!digits.empty()) {
            if (digits == "520" || digits == "1314" || digits == "1314520" || digits == "888" || digits == "666") {
                sc += 1.8;
            } else if (digits.size() == 4) {
                int v = std::stoi(digits);
                if (v >= 1950 && v <= 2029) sc += 1.5; // Western year
                else if (v >= 101 && v <= 1231 && (v % 100) >= 1 && (v % 100) <= 31) sc += 1.2; // MMDD
            } else if (digits.size() == 6 || digits.size() == 7) {
                // ROC YYMMDD or YYYMMDD (e.g., 850314, 1020512)
                int mm = std::stoi(digits.substr(digits.size() - 4, 2));
                int dd = std::stoi(digits.substr(digits.size() - 2, 2));
                if (mm >= 1 && mm <= 12 && dd >= 1 && dd <= 31) sc += 2.0;
            } else if (digits.size() == 8) {
                int yr = std::stoi(digits.substr(0, 4));
                int mm = std::stoi(digits.substr(4, 2));
                int dd = std::stoi(digits.substr(6, 2));
                if (yr >= 1950 && yr <= 2029 && mm >= 1 && mm <= 12 && dd >= 1 && dd <= 31) sc += 1.8;
            }
        }
        return sc;
    }
};

} // namespace hw
