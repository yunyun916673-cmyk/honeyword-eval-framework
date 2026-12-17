#include "features_common.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace std;
using namespace hw;

namespace {

using u8 = uint8_t;
constexpr u32 VA = 96; // 0=BOS, 1=EOS, 2..95 = ASCII 33..126

inline u32 char_to_id_a(unsigned char ch) {
    if (ch < 33 || ch > 126) return 1;
    return static_cast<u32>(ch - 33 + 2);
}

inline char tag_lds_a(unsigned char ch) {
    if (isalpha(ch)) return 'L';
    if (isdigit(ch)) return 'D';
    return 'S';
}

inline char tag_luds_a(unsigned char ch) {
    if (islower(ch)) return 'l';
    if (isupper(ch)) return 'u';
    if (isdigit(ch)) return 'd';
    return 's';
}

inline u64 fnv1a_64(const string& s) {
    u64 h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= static_cast<u64>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

struct WeightedStrings {
    vector<string> toks;
    vector<u64> cum;
    u64 total = 0;

    const string& sample(mt19937_64& rng) const {
        u64 r = uniform_int_distribution<u64>(1, total)(rng);
        auto it = lower_bound(cum.begin(), cum.end(), r);
        size_t idx = static_cast<size_t>(it - cum.begin());
        if (idx >= toks.size()) idx = toks.size() - 1;
        return toks[idx];
    }
};

struct MarkovRow {
    vector<u8> cids;
    vector<u64> cum;
    u64 total = 0;
};

struct SplitAAssets {
    // Pool
    string pool_bytes;
    vector<u64> pool_offsets;
    vector<u64> pool_cumw;
    u64 pool_n = 0;
    u64 pool_total_w = 0;

    // Split-A frequency rank proxy (top 500K strictly from Split A)
    unordered_map<string, double> dict_proxy;

    // Markov 2-gram + 1-gram backoff (strictly from Split A)
    vector<u64> m2_raw;
    vector<u64> m1_raw;
    vector<u64> m2_row_sum;
    vector<u64> m1_row_sum;
    vector<MarkovRow> m2_sampler;
    array<array<u64, 94>, VA> m1_smooth_cdf{};
    array<u64, VA> m1_smooth_tot{};

    // PCFG (strictly from Split A)
    unordered_map<string, double> pcfg_struct_logp;
    unordered_map<string, unordered_map<string, double>> pcfg_term_logp;

    // Rethinking fragments (strictly from Split A)
    unordered_map<string, WeightedStrings> frags;
    unordered_map<char, vector<int>> frag_lens;

    void load(const string& dir) {
        // 1. Pool
        {
            ifstream fb(dir + "/pool_bytes.bin", ios::binary | ios::ate);
            if (!fb) throw runtime_error("Cannot open pool_bytes.bin");
            auto sz = fb.tellg();
            fb.seekg(0);
            pool_bytes.resize(static_cast<size_t>(sz));
            fb.read(pool_bytes.data(), sz);
        }
        {
            ifstream fo(dir + "/pool_offsets.bin", ios::binary | ios::ate);
            if (!fo) throw runtime_error("Cannot open pool_offsets.bin");
            auto sz = fo.tellg();
            fo.seekg(0);
            pool_offsets.resize(static_cast<size_t>(sz) / sizeof(u64));
            fo.read(reinterpret_cast<char*>(pool_offsets.data()), sz);
            pool_n = pool_offsets.size() - 1;
        }
        {
            ifstream fw(dir + "/pool_cumweights.bin", ios::binary | ios::ate);
            if (!fw) throw runtime_error("Cannot open pool_cumweights.bin");
            auto sz = fw.tellg();
            fw.seekg(0);
            pool_cumw.resize(static_cast<size_t>(sz) / sizeof(u64));
            fw.read(reinterpret_cast<char*>(pool_cumw.data()), sz);
            pool_total_w = pool_cumw.back();
        }

        // Build Split-A top-500K dict proxy (rank-normalized log score, higher = more common)
        {
            vector<pair<u64, u32>> top_items;
            top_items.reserve(600000);
            u64 prev = 0;
            for (u64 i = 0; i < pool_n; i++) {
                u64 w = pool_cumw[i] - prev;
                prev = pool_cumw[i];
                if (w >= 2) top_items.push_back({w, static_cast<u32>(i)});
            }
            if (top_items.size() > 500000) {
                nth_element(top_items.begin(), top_items.begin() + 500000, top_items.end(),
                            [](const auto& a, const auto& b) { return a.first > b.first; });
                top_items.resize(500000);
            }
            sort(top_items.begin(), top_items.end(),
                 [](const auto& a, const auto& b) { return a.first > b.first; });
            dict_proxy.reserve(top_items.size() * 2);
            const double log_denom = log1p(500000.0);
            for (size_t r = 0; r < top_items.size(); r++) {
                u32 idx = top_items[r].second;
                string pw = get_pool(idx);
                double score = 1.0 - log1p(static_cast<double>(r)) / log_denom;
                dict_proxy.emplace(std::move(pw), score);
            }
        }

        // 2. Markov O2
        {
            ifstream fm(dir + "/markov_a_o2.bin", ios::binary);
            if (!fm) throw runtime_error("Cannot open markov_a_o2.bin");
            const size_t n2 = VA * VA * VA;
            const size_t n1 = VA * VA;
            m2_raw.resize(n2);
            m1_raw.resize(n1);
            fm.read(reinterpret_cast<char*>(m2_raw.data()), static_cast<streamsize>(n2 * sizeof(u64)));
            fm.read(reinterpret_cast<char*>(m1_raw.data()), static_cast<streamsize>(n1 * sizeof(u64)));

            m2_row_sum.assign(VA * VA, 0);
            m2_sampler.resize(VA * VA);
            for (u32 p2 = 0; p2 < VA; p2++) {
                for (u32 p1 = 0; p1 < VA; p1++) {
                    size_t base = (p2 * VA + p1) * VA;
                    u64 sum_all = 0;
                    u64 sum_ch = 0;
                    auto& row = m2_sampler[p2 * VA + p1];
                    for (u32 c = 0; c < VA; c++) {
                        u64 w = m2_raw[base + c];
                        sum_all += w;
                        if (c >= 2 && w > 0) {
                            sum_ch += w;
                            row.cids.push_back(static_cast<u8>(c));
                            row.cum.push_back(sum_ch);
                        }
                    }
                    m2_row_sum[p2 * VA + p1] = sum_all;
                    row.total = sum_ch;
                }
            }

            m1_row_sum.assign(VA, 0);
            for (u32 p1 = 0; p1 < VA; p1++) {
                u64 sum_all = 0;
                u64 acc = 0;
                for (u32 c = 0; c < VA; c++) {
                    u64 w = m1_raw[p1 * VA + c];
                    sum_all += w;
                    if (c >= 2) {
                        acc += (w + 1);
                        m1_smooth_cdf[p1][c - 2] = acc;
                    }
                }
                m1_row_sum[p1] = sum_all;
                m1_smooth_tot[p1] = acc;
            }
        }

        // 3. PCFG (Split A)
        {
            ifstream fs(dir + "/pcfg_a_struct.tsv");
            if (!fs) throw runtime_error("Cannot open pcfg_a_struct.tsv");
            vector<pair<string, u64>> items;
            u64 tot = 0;
            string line;
            while (getline(fs, line)) {
                auto tab = line.find('\t');
                if (tab == string::npos) continue;
                u64 w = stoull(line.substr(tab + 1));
                tot += w;
                items.push_back({line.substr(0, tab), w});
            }
            pcfg_struct_logp.reserve(items.size() * 2);
            double log_tot = log(static_cast<double>(max<u64>(tot, 1)));
            for (const auto& kv : items) {
                pcfg_struct_logp.emplace(kv.first, log(static_cast<double>(kv.second)) - log_tot);
            }
        }
        {
            ifstream ft(dir + "/pcfg_a_term.tsv");
            if (!ft) throw runtime_error("Cannot open pcfg_a_term.tsv");
            unordered_map<string, u64> tag_tot;
            vector<tuple<string, string, u64>> rows;
            string line;
            while (getline(ft, line)) {
                auto t1 = line.find('\t');
                if (t1 == string::npos) continue;
                auto t2 = line.find('\t', t1 + 1);
                if (t2 == string::npos) continue;
                string tag = line.substr(0, t1);
                string tok = line.substr(t1 + 1, t2 - t1 - 1);
                u64 w = stoull(line.substr(t2 + 1));
                tag_tot[tag] += w;
                rows.emplace_back(std::move(tag), std::move(tok), w);
            }
            for (auto& r : rows) {
                const string& tag = get<0>(r);
                double lt = log(static_cast<double>(max<u64>(tag_tot[tag], 1)));
                pcfg_term_logp[tag].emplace(std::move(get<1>(r)), log(static_cast<double>(get<2>(r))) - lt);
            }
        }

        // 4. Rethinking fragments (Split A)
        {
            ifstream ff(dir + "/rethinking_frags.tsv");
            if (!ff) throw runtime_error("Cannot open rethinking_frags.tsv");
            string line;
            while (getline(ff, line)) {
                auto t1 = line.find('\t');
                if (t1 == string::npos) continue;
                auto t2 = line.find('\t', t1 + 1);
                if (t2 == string::npos) continue;
                string tag = line.substr(0, t1);
                string tok = line.substr(t1 + 1, t2 - t1 - 1);
                u64 w = stoull(line.substr(t2 + 1));
                if (w == 0) continue;
                auto& ws = frags[tag];
                ws.total += w;
                ws.toks.push_back(std::move(tok));
                ws.cum.push_back(ws.total);
            }
            for (const auto& kv : frags) {
                if (kv.first.size() >= 2) {
                    frag_lens[kv.first[0]].push_back(stoi(kv.first.substr(1)));
                }
            }
            for (auto& kv : frag_lens) {
                sort(kv.second.rbegin(), kv.second.rend());
            }
        }
    }

    string get_pool(u64 idx) const {
        u64 s = pool_offsets[idx];
        u64 e = pool_offsets[idx + 1];
        return pool_bytes.substr(s, e - s);
    }

    string sample_uniform(mt19937_64& rng) const {
        u64 idx = uniform_int_distribution<u64>(0, pool_n - 1)(rng);
        return get_pool(idx);
    }

    string sample_weighted(mt19937_64& rng) const {
        u64 r = uniform_int_distribution<u64>(1, pool_total_w)(rng);
        auto it = lower_bound(pool_cumw.begin(), pool_cumw.end(), r);
        u64 idx = static_cast<u64>(it - pool_cumw.begin());
        if (idx >= pool_n) idx = pool_n - 1;
        return get_pool(idx);
    }

    string sample_markov(size_t length, mt19937_64& rng) const {
        string out;
        out.reserve(length);
        u32 p2 = 0, p1 = 0;
        for (size_t i = 0; i < length; i++) {
            const auto& row = m2_sampler[p2 * VA + p1];
            u32 cid = 2;
            if (row.total > 0) {
                u64 r = uniform_int_distribution<u64>(1, row.total)(rng);
                auto it = lower_bound(row.cum.begin(), row.cum.end(), r);
                size_t idx = static_cast<size_t>(it - row.cum.begin());
                if (idx >= row.cids.size()) idx = row.cids.size() - 1;
                cid = row.cids[idx];
            } else {
                u64 r = uniform_int_distribution<u64>(1, m1_smooth_tot[p1])(rng);
                const auto& cdf = m1_smooth_cdf[p1];
                auto it = lower_bound(cdf.begin(), cdf.end(), r);
                cid = static_cast<u32>(it - cdf.begin()) + 2;
            }
            out.push_back(static_cast<char>(cid - 2 + 33));
            p2 = p1;
            p1 = cid;
        }
        return out;
    }

    string sample_rethinking(const string& real_pw, mt19937_64& rng) const {
        static const string L_CH = "abcdefghijklmnopqrstuvwxyz";
        static const string U_CH = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
        static const string D_CH = "0123456789";
        static const string S_CH = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";

        auto rand_cls = [&](char cls, int len) -> string {
            const string& pool = (cls == 'l') ? L_CH : (cls == 'u') ? U_CH : (cls == 'd') ? D_CH : S_CH;
            string s;
            s.reserve(static_cast<size_t>(len));
            uniform_int_distribution<size_t> dist(0, pool.size() - 1);
            for (int t = 0; t < len; t++) s.push_back(pool[dist(rng)]);
            return s;
        };

        string out;
        out.reserve(real_pw.size());
        size_t i = 0, n = real_pw.size();
        while (i < n) {
            char cls = tag_luds_a(static_cast<unsigned char>(real_pw[i]));
            size_t j = i + 1;
            while (j < n && tag_luds_a(static_cast<unsigned char>(real_pw[j])) == cls) j++;
            int seg_len = static_cast<int>(j - i);
            string tag = string(1, cls) + to_string(seg_len);
            auto it = frags.find(tag);
            if (it != frags.end()) {
                out += it->second.sample(rng);
            } else {
                int rem = seg_len;
                auto lit = frag_lens.find(cls);
                while (rem > 0) {
                    bool ok = false;
                    if (lit != frag_lens.end()) {
                        for (int al : lit->second) {
                            if (al <= rem) {
                                auto sit = frags.find(string(1, cls) + to_string(al));
                                if (sit != frags.end()) {
                                    out += sit->second.sample(rng);
                                    rem -= al;
                                    ok = true;
                                    break;
                                }
                            }
                        }
                    }
                    if (!ok) {
                        out += rand_cls(cls, rem);
                        rem = 0;
                    }
                }
            }
            i = j;
        }
        return out;
    }

    // Surrogate scalar features (Split-A only!)
    double score_dict_a(const string& pw) const {
        auto it = dict_proxy.find(pw);
        return (it != dict_proxy.end()) ? it->second : 0.0;
    }

    double score_markov_a(const string& pw) const {
        const double alpha = 1e-3;
        u32 p2 = 0, p1 = 0;
        double lp = 0.0;
        for (unsigned char ch : pw) {
            u32 cur = char_to_id_a(ch);
            u64 tot2 = m2_row_sum[p2 * VA + p1];
            double prob;
            if (tot2 > 0) {
                u64 cnt2 = m2_raw[(p2 * VA + p1) * VA + cur];
                prob = (static_cast<double>(cnt2) + alpha) / (static_cast<double>(tot2) + alpha * VA);
            } else {
                u64 tot1 = m1_row_sum[p1];
                u64 cnt1 = m1_raw[p1 * VA + cur];
                prob = (static_cast<double>(cnt1) + alpha) / (static_cast<double>(tot1) + alpha * VA);
            }
            lp += log(prob);
            p2 = p1;
            p1 = cur;
        }
        u32 cur = 1; // EOS
        u64 tot2 = m2_row_sum[p2 * VA + p1];
        double prob = (tot2 > 0)
            ? (static_cast<double>(m2_raw[(p2 * VA + p1) * VA + cur]) + alpha) / (static_cast<double>(tot2) + alpha * VA)
            : (static_cast<double>(m1_raw[p1 * VA + cur]) + alpha) / (static_cast<double>(m1_row_sum[p1]) + alpha * VA);
        lp += log(prob);
        return lp / static_cast<double>(pw.size() + 1);
    }

    double score_pcfg_a(const string& pw) const {
        const double eps_log = log(1e-9);
        string st;
        double lp = 0.0;
        size_t i = 0, n = pw.size();
        while (i < n) {
            char cls = tag_lds_a(static_cast<unsigned char>(pw[i]));
            size_t j = i + 1;
            while (j < n && tag_lds_a(static_cast<unsigned char>(pw[j])) == cls) j++;
            string tag = string(1, cls) + to_string(j - i);
            st += tag;
            string tok = pw.substr(i, j - i);
            auto tit = pcfg_term_logp.find(tag);
            if (tit != pcfg_term_logp.end()) {
                auto wit = tit->second.find(tok);
                lp += (wit != tit->second.end()) ? wit->second : eps_log;
            } else {
                lp += eps_log;
            }
            i = j;
        }
        auto sit = pcfg_struct_logp.find(st);
        lp += (sit != pcfg_struct_logp.end()) ? sit->second : eps_log;
        return lp;
    }
};

struct InputAccount {
    string account_id;
    string password;
    string stratum;
};

unordered_map<string, string> parse_top_level_strings(const string& s) {
    unordered_map<string, string> res;
    size_t i = 0, n = s.size();
    auto skip_ws = [&]() {
        while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) i++;
    };
    auto parse_str = [&]() -> string {
        if (i >= n || s[i] != '"') throw runtime_error("Expected quote in JSON");
        i++;
        string out;
        while (i < n && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < n) {
                char e = s[++i];
                if (e == '"' || e == '\\' || e == '/') out.push_back(e);
                else if (e == 'b') out.push_back('\b');
                else if (e == 'f') out.push_back('\f');
                else if (e == 'n') out.push_back('\n');
                else if (e == 'r') out.push_back('\r');
                else if (e == 't') out.push_back('\t');
                else if (e == 'u' && i + 4 < n) {
                    unsigned int cp = stoul(s.substr(i + 1, 4), nullptr, 16);
                    if (cp < 128) out.push_back(static_cast<char>(cp));
                    i += 4;
                }
                i++;
            } else {
                out.push_back(s[i++]);
            }
        }
        if (i < n && s[i] == '"') i++;
        return out;
    };
    auto skip_val = [&]() {
        skip_ws();
        if (i >= n) return;
        if (s[i] == '"') { parse_str(); return; }
        if (s[i] == '{' || s[i] == '[') {
            int depth = 0;
            while (i < n) {
                if (s[i] == '"') { parse_str(); continue; }
                if (s[i] == '{' || s[i] == '[') depth++;
                else if (s[i] == '}' || s[i] == ']') {
                    depth--;
                    i++;
                    if (depth == 0) break;
                    continue;
                }
                i++;
            }
            return;
        }
        while (i < n && s[i] != ',' && s[i] != '}' && s[i] != ']') i++;
    };

    skip_ws();
    if (i >= n || s[i] != '{') return res;
    i++;
    while (i < n) {
        skip_ws();
        if (i >= n || s[i] == '}') break;
        string key = parse_str();
        skip_ws();
        if (i < n && s[i] == ':') i++;
        skip_ws();
        if (i < n && s[i] == '"') {
            res[key] = parse_str();
        } else {
            skip_val();
        }
        skip_ws();
        if (i < n && s[i] == ',') i++;
    }
    return res;
}

vector<InputAccount> load_input_accounts(const string& path) {
    ifstream fin(path);
    if (!fin) throw runtime_error("Cannot open input accounts: " + path);
    vector<InputAccount> out;
    string line;
    while (getline(fin, line)) {
        if (line.empty()) continue;
        auto fields = parse_top_level_strings(line);
        InputAccount a;
        a.account_id = fields.at("account_id");
        a.password = fields.at("password");
        if (fields.count("stratum")) a.stratum = fields.at("stratum");
        out.push_back(std::move(a));
    }
    return out;
}

struct Bee {
    vector<int> idx; // size k-1, indices in [1..C]
    double loss = 1e9;
};

// Optimize 19 decoys against Split-A M=9 surrogate marginal rank targets via Bees Algorithm
vector<string> run_bees_for_account(
    const SplitAAssets& A,
    const InputAccount& acct,
    u64 seed,
    int k_target,
    int pop_size,
    int n_iters
) {
    mt19937_64 rng(fnv1a_64(to_string(seed) + ":adv_bees_opt:" + acct.account_id));
    const string& real_pw = acct.password;

    // 1. Build diverse Split-A candidate pool of size C=80 (strictly valid printable ASCII 6..32)
    constexpr int C_POOL = 80;
    vector<string> cands;
    cands.reserve(C_POOL + 1);
    cands.push_back(real_pw); // index 0 = real password
    unordered_set<string> used;
    used.insert(real_pw);

    auto try_add = [&](const string& s) {
        if (static_cast<int>(cands.size()) > C_POOL) return;
        if (s.size() < 6 || s.size() > 32) return;
        for (unsigned char ch : s) {
            if (ch < 33 || ch > 126) return;
        }
        if (used.insert(s).second) cands.push_back(s);
    };

    // 24 uniform Split-A
    for (int t = 0; t < 40 && static_cast<int>(cands.size()) <= 24; t++) try_add(A.sample_uniform(rng));
    // 20 frequency-weighted Split-A
    for (int t = 0; t < 40 && static_cast<int>(cands.size()) <= 44; t++) try_add(A.sample_weighted(rng));
    // 18 Split-A Rethinking syntax-matched
    for (int t = 0; t < 50 && static_cast<int>(cands.size()) <= 62; t++) try_add(A.sample_rethinking(real_pw, rng));
    // 10 Split-A 2-gram Markov (same length)
    for (int t = 0; t < 30 && static_cast<int>(cands.size()) <= 72; t++) try_add(A.sample_markov(real_pw.size(), rng));
    // 8 moderate distance tweaks (2-4 chars, avoiding ED<=1) for geometric rank controllability
    for (int t = 0; t < 40 && static_cast<int>(cands.size()) <= C_POOL; t++) {
        string s = real_pw;
        int n = static_cast<int>(s.size());
        int n_mut = min(n, static_cast<int>(uniform_int_distribution<int>(2, 4)(rng)));
        vector<int> pos(static_cast<size_t>(n));
        iota(pos.begin(), pos.end(), 0);
        shuffle(pos.begin(), pos.end(), rng);
        for (int m = 0; m < n_mut; m++) {
            int p = pos[static_cast<size_t>(m)];
            char old_c = s[static_cast<size_t>(p)];
            char nc = static_cast<char>(uniform_int_distribution<int>(33, 126)(rng));
            if (nc == old_c) nc = (old_c == '~') ? '!' : static_cast<char>(old_c + 1);
            s[static_cast<size_t>(p)] = nc;
        }
        if (levenshtein_dist(real_pw, s) >= 2) try_add(s);
    }
    // Top-up with uniform Split-A if needed
    while (static_cast<int>(cands.size()) <= C_POOL) {
        try_add(A.sample_uniform(rng));
    }

    const int M_TOT = static_cast<int>(cands.size()); // C_POOL + 1
    const int n_decoys = k_target - 1;

    // 2. Precompute 6 scalar Split-A surrogate features for 0..C_POOL
    // Feature order matches M=9:
    // 0:dict, 1:nn_lev, 2:nn_kbd, 3:grp_lev, 4:markov, 5:pcfg, 6:entropy, 7:charclass, 8:length
    vector<array<double, 6>> scal(static_cast<size_t>(M_TOT));
    for (int i = 0; i < M_TOT; i++) {
        const string& w = cands[static_cast<size_t>(i)];
        scal[static_cast<size_t>(i)] = {
            A.score_dict_a(w),
            A.score_markov_a(w),
            A.score_pcfg_a(w),
            score_entropy(w),
            score_charclass(w),
            static_cast<double>(w.size())
        };
    }

    // Precompute pairwise Lev and Kbd matrices
    vector<int> lev_mat(static_cast<size_t>(M_TOT * M_TOT), 0);
    vector<double> kbd_mat(static_cast<size_t>(M_TOT * M_TOT), 0.0);
    for (int i = 0; i < M_TOT; i++) {
        for (int j = i + 1; j < M_TOT; j++) {
            int dl = levenshtein_dist(cands[static_cast<size_t>(i)], cands[static_cast<size_t>(j)]);
            double dk = keyboard_dist(cands[static_cast<size_t>(i)], cands[static_cast<size_t>(j)], 1.0);
            lev_mat[static_cast<size_t>(i * M_TOT + j)] = dl;
            lev_mat[static_cast<size_t>(j * M_TOT + i)] = dl;
            kbd_mat[static_cast<size_t>(i * M_TOT + j)] = dk;
            kbd_mat[static_cast<size_t>(j * M_TOT + i)] = dk;
        }
    }

    // 3. Sample 4 family-level uniform target quantiles U[0,1] (orthogonal families)
    uniform_real_distribution<double> u01(0.0, 1.0);
    double u_dict = u01(rng);
    double u_geom = u01(rng);
    double u_lang = u01(rng);
    double u_lex  = u01(rng);
    array<double, 9> target_q = {
        u_dict,              // 0: f_dict
        u_geom, u_geom, u_geom, // 1..3: geometric family
        u_lang, u_lang,      // 4..5: language family
        u_lex, u_lex, u_lex  // 6..8: lexical family
    };

    constexpr double EPS = 1e-12;
    const double inv_km1 = 1.0 / static_cast<double>(n_decoys);

    // Evaluate a candidate decoy subset (size k-1)
    auto eval_bee = [&](const vector<int>& sub) -> double {
        array<int, 64> members{};
        members[0] = 0; // real_pw
        for (int i = 0; i < n_decoys; i++) members[static_cast<size_t>(i + 1)] = sub[static_cast<size_t>(i)];

        array<double, 9> real_q{};

        // Scalar features (mapped to slots 0, 4, 5, 6, 7, 8)
        static constexpr array<int, 6> SCAL_TO_M9 = {0, 4, 5, 6, 7, 8};
        for (int s = 0; s < 6; s++) {
            double rv = scal[0][static_cast<size_t>(s)];
            int less = 0, eq = 1;
            for (int i = 1; i < k_target; i++) {
                double v = scal[static_cast<size_t>(members[static_cast<size_t>(i)])][static_cast<size_t>(s)];
                if (v < rv - EPS) less++;
                else if (fabs(v - rv) <= EPS) eq++;
            }
            real_q[static_cast<size_t>(SCAL_TO_M9[static_cast<size_t>(s)])] =
                (static_cast<double>(less) + 0.5 * static_cast<double>(eq - 1)) * inv_km1;
        }

        // Geometric features (1: f_nn_lev, 2: f_nn_kbd, 3: f_grp_lev)
        array<double, 64> nn_l{}, nn_k{}, grp_l{};
        for (int i = 0; i < k_target; i++) {
            int mi = members[static_cast<size_t>(i)];
            int min_l = 1000000;
            double min_k = 1e18;
            int sum_l = 0;
            const int row_off = mi * M_TOT;
            for (int j = 0; j < k_target; j++) {
                if (i == j) continue;
                int mj = members[static_cast<size_t>(j)];
                int dl = lev_mat[static_cast<size_t>(row_off + mj)];
                double dk = kbd_mat[static_cast<size_t>(row_off + mj)];
                if (dl < min_l) min_l = dl;
                if (dk < min_k) min_k = dk;
                sum_l += dl;
            }
            nn_l[static_cast<size_t>(i)] = static_cast<double>(min_l);
            nn_k[static_cast<size_t>(i)] = min_k;
            grp_l[static_cast<size_t>(i)] = static_cast<double>(sum_l) * inv_km1;
        }

        auto rank_arr = [&](const array<double, 64>& arr) -> double {
            double rv = arr[0];
            int less = 0, eq = 1;
            for (int i = 1; i < k_target; i++) {
                if (arr[static_cast<size_t>(i)] < rv - EPS) less++;
                else if (fabs(arr[static_cast<size_t>(i)] - rv) <= EPS) eq++;
            }
            return (static_cast<double>(less) + 0.5 * static_cast<double>(eq - 1)) * inv_km1;
        };

        real_q[1] = rank_arr(nn_l);
        real_q[2] = rank_arr(nn_k);
        real_q[3] = rank_arr(grp_l);

        double sum_err = 0.0;
        double max_err = 0.0;
        for (int j = 0; j < 9; j++) {
            double e = fabs(real_q[static_cast<size_t>(j)] - target_q[static_cast<size_t>(j)]);
            sum_err += e;
            if (e > max_err) max_err = e;
        }
        return sum_err + 0.5 * max_err;
    };

    vector<int> all_ids(static_cast<size_t>(C_POOL));
    iota(all_ids.begin(), all_ids.end(), 1);

    auto random_bee = [&]() -> Bee {
        Bee b;
        b.idx.resize(static_cast<size_t>(n_decoys));
        // Partial Fisher-Yates
        for (int i = 0; i < n_decoys; i++) {
            int j = uniform_int_distribution<int>(i, C_POOL - 1)(rng);
            swap(all_ids[static_cast<size_t>(i)], all_ids[static_cast<size_t>(j)]);
            b.idx[static_cast<size_t>(i)] = all_ids[static_cast<size_t>(i)];
        }
        b.loss = eval_bee(b.idx);
        return b;
    };

    auto mutate_bee = [&](const Bee& src, int n_swaps) -> Bee {
        Bee b = src;
        array<bool, 128> in_set{};
        for (int id : b.idx) in_set[static_cast<size_t>(id)] = true;
        uniform_int_distribution<int> slot_dist(0, n_decoys - 1);
        uniform_int_distribution<int> cand_dist(1, C_POOL);
        for (int s = 0; s < n_swaps; s++) {
            int slot = slot_dist(rng);
            int nc = cand_dist(rng);
            while (in_set[static_cast<size_t>(nc)]) nc = cand_dist(rng);
            in_set[static_cast<size_t>(b.idx[static_cast<size_t>(slot)])] = false;
            in_set[static_cast<size_t>(nc)] = true;
            b.idx[static_cast<size_t>(slot)] = nc;
        }
        b.loss = eval_bee(b.idx);
        return b;
    };

    // 4. Bees Algorithm: fixed pop=40, iters=50
    // Elite sites e=4 (3 local bees each = 12), Selected m-e=6 (2 local bees each = 12), Scouts = pop - 24 (16)
    const int n_elite = min(4, pop_size);
    const int n_sel = min(10, pop_size);

    vector<Bee> pop;
    pop.reserve(static_cast<size_t>(pop_size));
    for (int i = 0; i < pop_size; i++) pop.push_back(random_bee());

    for (int it = 0; it < n_iters; it++) {
        sort(pop.begin(), pop.end(), [](const Bee& a, const Bee& b) { return a.loss < b.loss; });
        vector<Bee> next_pop;
        next_pop.reserve(static_cast<size_t>(pop_size));

        // Elite sites: keep site + local 1-swap neighborhood search (3 recruits)
        for (int i = 0; i < n_elite; i++) {
            Bee best_local = pop[static_cast<size_t>(i)];
            for (int r = 0; r < 3; r++) {
                Bee cand = mutate_bee(pop[static_cast<size_t>(i)], 1);
                if (cand.loss < best_local.loss) best_local = std::move(cand);
            }
            next_pop.push_back(std::move(best_local));
        }

        // Other selected sites: local 1-2 swap neighborhood search (2 recruits)
        for (int i = n_elite; i < n_sel; i++) {
            Bee best_local = pop[static_cast<size_t>(i)];
            for (int r = 0; r < 2; r++) {
                Bee cand = mutate_bee(pop[static_cast<size_t>(i)], (r == 0) ? 1 : 2);
                if (cand.loss < best_local.loss) best_local = std::move(cand);
            }
            next_pop.push_back(std::move(best_local));
        }

        // Remaining scout bees: global exploration (random or large-jump from elite)
        while (static_cast<int>(next_pop.size()) < pop_size) {
            if (static_cast<int>(next_pop.size()) % 2 == 0) {
                next_pop.push_back(mutate_bee(pop[static_cast<size_t>(next_pop.size() % n_elite)], 4));
            } else {
                next_pop.push_back(random_bee());
            }
        }
        pop = std::move(next_pop);
    }

    auto best_it = min_element(pop.begin(), pop.end(), [](const Bee& a, const Bee& b) { return a.loss < b.loss; });
    vector<string> out;
    out.reserve(static_cast<size_t>(k_target));
    out.push_back(real_pw);
    for (int id : best_it->idx) out.push_back(cands[static_cast<size_t>(id)]);
    return out;
}

} // namespace

int main(int argc, char** argv) {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    string input_path, out_path, split_a_dir = "data/assets/split_a";
    u64 seed = 101;
    int k_target = 20;
    int pop_size = 40;
    int n_iters = 50;
    int n_threads = 4;

    for (int i = 1; i < argc; i++) {
        string a = argv[i];
        auto need = [&]() -> string {
            if (i + 1 >= argc) throw runtime_error("Missing value for " + a);
            return argv[++i];
        };
        if (a == "--input") input_path = need();
        else if (a == "--out") out_path = need();
        else if (a == "--split-a") split_a_dir = need();
        else if (a == "--seed") seed = stoull(need());
        else if (a == "--k-target") k_target = stoi(need());
        else if (a == "--pop") pop_size = stoi(need());
        else if (a == "--iters") n_iters = stoi(need());
        else if (a == "--threads") n_threads = stoi(need());
        else {
            cerr << "Unknown arg: " << a << "\n";
            return 1;
        }
    }

    if (input_path.empty() || out_path.empty()) {
        cerr << "Usage: adv_bees_opt --input <accounts.jsonl> --out <raw_cands.jsonl> --seed <seed>\n";
        return 1;
    }

    auto t0 = chrono::steady_clock::now();
    SplitAAssets assets;
    assets.load(split_a_dir);
    auto t1 = chrono::steady_clock::now();
    double t_load_ms = chrono::duration<double, milli>(t1 - t0).count();

    auto accounts = load_input_accounts(input_path);
    const size_t n = accounts.size();
    vector<vector<string>> outputs(n);

    atomic<size_t> cursor{0};
    auto worker = [&]() {
        while (true) {
            size_t idx = cursor.fetch_add(1);
            if (idx >= n) break;
            outputs[idx] = run_bees_for_account(assets, accounts[idx], seed, k_target, pop_size, n_iters);
        }
    };

    int nt = max(1, min(n_threads, static_cast<int>(n)));
    vector<thread> threads;
    for (int t = 0; t < nt; t++) threads.emplace_back(worker);
    for (auto& th : threads) th.join();

    auto t2 = chrono::steady_clock::now();
    double t_gen_ms = chrono::duration<double, milli>(t2 - t1).count();

    ofstream fout(out_path);
    if (!fout) throw runtime_error("Cannot open output: " + out_path);
    for (size_t i = 0; i < n; i++) {
        fout << "{\"account_id\":\"" << json_escape(accounts[i].account_id)
             << "\",\"stratum\":\"" << json_escape(accounts[i].stratum)
             << "\",\"real_password\":\"" << json_escape(accounts[i].password)
             << "\",\"candidates\":[";
        for (size_t j = 0; j < outputs[i].size(); j++) {
            if (j > 0) fout << ",";
            fout << "\"" << json_escape(outputs[i][j]) << "\"";
        }
        fout << "]}\n";
    }

    cerr << fixed << setprecision(2)
         << "[adv_bees_opt] n=" << n << " seed=" << seed
         << " pop=" << pop_size << " iters=" << n_iters
         << " t_load_ms=" << t_load_ms << " t_gen_ms=" << t_gen_ms << "\n";
    return 0;
}
