#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace std;
using u32 = uint32_t;
using u64 = uint64_t;

constexpr u32 V = 96; // 0=BOS, 1=EOS, 2..95 = ASCII 33..126

inline u32 char_to_id(unsigned char ch) {
    if (ch < 33 || ch > 126) return 1;
    return static_cast<u32>(ch - 33 + 2);
}

inline char char_class_tag(unsigned char ch) {
    if (isalpha(ch)) return 'L';
    if (isdigit(ch)) return 'D';
    return 'S';
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    auto t0 = chrono::steady_clock::now();

    const string in_path = "data/splits/split_c_attack.tsv";
    const string out_dir = "data/assets/split_c";
    ifstream fin(in_path);
    if (!fin) {
        cerr << "Failed to open " << in_path << "\n";
        return 1;
    }

    // Markov tables:
    // Order 2: [V * V]
    // Order 3: [V * V * V]
    // Order 4: ctx totals [V * V * V] + sparse 4-gram counts
    vector<u64> m2(V * V, 0);
    vector<u64> m3(V * V * V, 0);
    vector<u64> m4_ctx(V * V * V, 0);
    unordered_map<u32, u64> m4_counts;
    m4_counts.reserve(12000000);

    // PCFG tables
    unordered_map<string, u64> struct_cnt;
    unordered_map<string, u64> tag_total;
    unordered_map<string, u64> term_cnt; // key: "TAG\tTERM"
    struct_cnt.reserve(500000);
    term_cnt.reserve(3000000);

    u64 total_lines = 0;
    u64 total_weight = 0;
    string line;
    vector<u32> ids;
    ids.reserve(40);

    while (getline(fin, line)) {
        auto tab = line.find('\t');
        if (tab == string::npos) continue;
        u64 w = stoull(line.substr(0, tab));
        string pw = line.substr(tab + 1);
        if (pw.empty()) continue;

        total_lines++;
        total_weight += w;

        // 1. Markov n-gram updates
        ids.clear();
        for (unsigned char ch : pw) ids.push_back(char_to_id(ch));
        ids.push_back(1); // EOS

        u32 p3 = 0, p2 = 0, p1 = 0; // BOS=0
        for (u32 cur : ids) {
            m2[p1 * V + cur] += w;
            m3[(p2 * V + p1) * V + cur] += w;
            u32 ctx3 = (p3 * V + p2) * V + p1;
            m4_ctx[ctx3] += w;
            u32 key4 = ctx3 * V + cur;
            m4_counts[key4] += w;
            p3 = p2;
            p2 = p1;
            p1 = cur;
        }

        // 2. PCFG structure & terminal updates (lowercase normalization on L segments)
        string st;
        size_t i = 0, n = pw.size();
        while (i < n) {
            char cls = char_class_tag(static_cast<unsigned char>(pw[i]));
            size_t j = i;
            string tok;
            while (j < n && char_class_tag(static_cast<unsigned char>(pw[j])) == cls) {
                unsigned char c = static_cast<unsigned char>(pw[j]);
                tok.push_back(cls == 'L' ? static_cast<char>(tolower(c)) : static_cast<char>(c));
                j++;
            }
            string tag = string(1, cls) + to_string(j - i);
            st += tag;
            tag_total[tag] += w;
            term_cnt[tag + "\t" + tok] += w;
            i = j;
        }
        struct_cnt[st] += w;
    }

    // Write Markov Order 2
    {
        ofstream f(out_dir + "/markov_o2.bin", ios::binary);
        f.write(reinterpret_cast<const char*>(m2.data()), static_cast<streamsize>(m2.size() * sizeof(u64)));
    }
    // Write Markov Order 3
    {
        ofstream f(out_dir + "/markov_o3.bin", ios::binary);
        f.write(reinterpret_cast<const char*>(m3.data()), static_cast<streamsize>(m3.size() * sizeof(u64)));
    }
    // Write Markov Order 4 (m4_ctx[V^3] + u64 n_entries + sorted (u32 key, u64 cnt) with cnt >= 2)
    u64 m4_kept = 0;
    {
        vector<pair<u32, u64>> entries;
        entries.reserve(m4_counts.size() / 2);
        for (const auto& kv : m4_counts) {
            if (kv.second >= 2) entries.push_back(kv);
        }
        sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        m4_kept = entries.size();

        ofstream f(out_dir + "/markov_o4.bin", ios::binary);
        f.write(reinterpret_cast<const char*>(m4_ctx.data()), static_cast<streamsize>(m4_ctx.size() * sizeof(u64)));
        f.write(reinterpret_cast<const char*>(&m4_kept), sizeof(u64));
        for (const auto& e : entries) {
            f.write(reinterpret_cast<const char*>(&e.first), sizeof(u32));
            f.write(reinterpret_cast<const char*>(&e.second), sizeof(u64));
        }
    }

    // Write PCFG structures (cnt >= 2)
    u64 struct_kept = 0;
    {
        ofstream f(out_dir + "/pcfg_struct.tsv");
        f << setprecision(12);
        for (const auto& kv : struct_cnt) {
            if (kv.second >= 2) {
                double p = static_cast<double>(kv.second) / static_cast<double>(total_weight);
                f << kv.first << "\t" << p << "\n";
                struct_kept++;
            }
        }
    }

    // Write PCFG terminals (cnt >= 2)
    u64 term_kept = 0;
    {
        ofstream f(out_dir + "/pcfg_term.tsv");
        f << setprecision(12);
        for (const auto& kv : term_cnt) {
            if (kv.second >= 2) {
                auto tab = kv.first.find('\t');
                string tag = kv.first.substr(0, tab);
                double p = static_cast<double>(kv.second) / static_cast<double>(tag_total[tag]);
                f << kv.first << "\t" << p << "\n";
                term_kept++;
            }
        }
    }

    double sec = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    cout << "[Split-C Trainer] lines=" << total_lines
         << " total_weight=" << total_weight
         << " m4_kept=" << m4_kept
         << " pcfg_struct=" << struct_kept
         << " pcfg_term=" << term_kept
         << " elapsed=" << fixed << setprecision(2) << sec << "s\n";
    return 0;
}
