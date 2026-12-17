#include <algorithm>
#include <array>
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

inline char tag_lds(unsigned char ch) {
    if (isalpha(ch)) return 'L';
    if (isdigit(ch)) return 'D';
    return 'S';
}

inline char tag_luds(unsigned char ch) {
    if (islower(ch)) return 'l';
    if (isupper(ch)) return 'u';
    if (isdigit(ch)) return 'd';
    return 's';
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    auto t0 = chrono::steady_clock::now();

    const string in_path = "data/splits/split_a_train.tsv";
    const string out_dir = "data/assets/split_a";
    ifstream fin(in_path);
    if (!fin) {
        cerr << "Failed to open " << in_path << "\n";
        return 1;
    }

    ofstream f_pool_bytes(out_dir + "/pool_bytes.bin", ios::binary);
    ofstream f_pool_off(out_dir + "/pool_offsets.bin", ios::binary);
    ofstream f_pool_cumw(out_dir + "/pool_cumweights.bin", ios::binary);

    // Markov tables for 2-char context -> 1-char backoff -> unigram
    vector<u64> m2_ctx(V * V * V, 0);
    vector<u64> m1_ctx(V * V, 0);
    vector<u64> m0_uni(V, 0);

    // PCFG (Split-A only, L/D/S)
    unordered_map<string, u64> pcfg_struct;
    unordered_map<string, unordered_map<string, u64>> pcfg_terms;
    pcfg_struct.reserve(500000);

    // Rethinking fragments (Split-A only, l/u/d/s)
    unordered_map<string, unordered_map<string, u64>> synth_frags;

    array<u64, 33> len_hist{};
    u64 n_lines = 0;
    u64 cum_weight = 0;
    u64 byte_offset = 0;
    f_pool_off.write(reinterpret_cast<const char*>(&byte_offset), sizeof(u64));

    string line;
    vector<u32> ids;
    ids.reserve(40);

    while (getline(fin, line)) {
        auto tab = line.find('\t');
        if (tab == string::npos) continue;
        u64 w = stoull(line.substr(0, tab));
        string pw = line.substr(tab + 1);
        if (pw.size() < 6 || pw.size() > 32) continue;

        n_lines++;
        cum_weight += w;
        len_hist[pw.size()] += w;

        // 1. Stream compact uint64-aligned pool directly to disk
        f_pool_bytes.write(pw.data(), static_cast<streamsize>(pw.size()));
        byte_offset += static_cast<u64>(pw.size());
        f_pool_off.write(reinterpret_cast<const char*>(&byte_offset), sizeof(u64));
        f_pool_cumw.write(reinterpret_cast<const char*>(&cum_weight), sizeof(u64));

        // 2. Markov 2-char context + 1-char backoff + unigram
        ids.clear();
        for (unsigned char ch : pw) ids.push_back(char_to_id(ch));
        ids.push_back(1); // EOS

        u32 p2 = 0, p1 = 0;
        for (u32 cur : ids) {
            m2_ctx[(p2 * V + p1) * V + cur] += w;
            m1_ctx[p1 * V + cur] += w;
            if (cur >= 2) m0_uni[cur] += w;
            p2 = p1;
            p1 = cur;
        }

        // 3. PCFG (L/D/S)
        {
            string st;
            size_t i = 0, n = pw.size();
            while (i < n) {
                char cls = tag_lds(static_cast<unsigned char>(pw[i]));
                size_t j = i;
                while (j < n && tag_lds(static_cast<unsigned char>(pw[j])) == cls) j++;
                string tag = string(1, cls) + to_string(j - i);
                st += tag;
                string tok = pw.substr(i, j - i);
                pcfg_terms[tag][tok] += w;
                i = j;
            }
            pcfg_struct[st] += w;
        }

        // 4. Rethinking syntax fragments (l/u/d/s)
        {
            size_t i = 0, n = pw.size();
            while (i < n) {
                char cls = tag_luds(static_cast<unsigned char>(pw[i]));
                size_t j = i;
                while (j < n && tag_luds(static_cast<unsigned char>(pw[j])) == cls) j++;
                string tag = string(1, cls) + to_string(j - i);
                string tok = pw.substr(i, j - i);
                synth_frags[tag][tok] += w;
                i = j;
            }
        }
    }

    // Write Markov binary (m2_ctx [V^3] + m1_ctx [V^2] + m0_uni [V])
    {
        ofstream f(out_dir + "/markov_a_o2.bin", ios::binary);
        f.write(reinterpret_cast<const char*>(m2_ctx.data()), static_cast<streamsize>(m2_ctx.size() * sizeof(u64)));
        f.write(reinterpret_cast<const char*>(m1_ctx.data()), static_cast<streamsize>(m1_ctx.size() * sizeof(u64)));
        f.write(reinterpret_cast<const char*>(m0_uni.data()), static_cast<streamsize>(m0_uni.size() * sizeof(u64)));
    }

    // Write PCFG structs (top 50,000 by weight, cnt >= 2)
    u64 pcfg_struct_kept = 0;
    {
        vector<pair<u64, string>> items;
        items.reserve(pcfg_struct.size());
        for (const auto& kv : pcfg_struct) {
            if (kv.second >= 2) items.push_back({kv.second, kv.first});
        }
        sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        if (items.size() > 50000) items.resize(50000);
        ofstream f(out_dir + "/pcfg_a_struct.tsv");
        for (const auto& it : items) {
            f << it.second << "\t" << it.first << "\n";
            pcfg_struct_kept++;
        }
    }

    // Write PCFG terminals (top 15,000 per tag, cnt >= 2)
    u64 pcfg_term_kept = 0;
    {
        ofstream f(out_dir + "/pcfg_a_term.tsv");
        vector<string> tags;
        for (const auto& kv : pcfg_terms) tags.push_back(kv.first);
        sort(tags.begin(), tags.end());
        for (const auto& tag : tags) {
            vector<pair<u64, string>> items;
            for (const auto& kv : pcfg_terms[tag]) {
                if (kv.second >= 2) items.push_back({kv.second, kv.first});
            }
            if (items.empty()) {
                for (const auto& kv : pcfg_terms[tag]) items.push_back({kv.second, kv.first});
            }
            sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            if (items.size() > 15000) items.resize(15000);
            for (const auto& it : items) {
                f << tag << "\t" << it.second << "\t" << it.first << "\n";
                pcfg_term_kept++;
            }
        }
    }

    // Write Rethinking fragments (top 12,000 per l/u/d/s tag)
    u64 frags_kept = 0;
    {
        ofstream f(out_dir + "/rethinking_frags.tsv");
        vector<string> tags;
        for (const auto& kv : synth_frags) tags.push_back(kv.first);
        sort(tags.begin(), tags.end());
        for (const auto& tag : tags) {
            vector<pair<u64, string>> items;
            for (const auto& kv : synth_frags[tag]) {
                if (kv.second >= 2) items.push_back({kv.second, kv.first});
            }
            if (items.empty()) {
                for (const auto& kv : synth_frags[tag]) items.push_back({kv.second, kv.first});
            }
            sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            if (items.size() > 12000) items.resize(12000);
            for (const auto& it : items) {
                f << tag << "\t" << it.second << "\t" << it.first << "\n";
                frags_kept++;
            }
        }
    }

    // Write metadata JSON
    {
        ofstream f(out_dir + "/split_a_meta.json");
        f << "{\n";
        f << "  \"n_unique_passwords\": " << n_lines << ",\n";
        f << "  \"total_weight\": " << cum_weight << ",\n";
        f << "  \"pool_bytes\": " << byte_offset << ",\n";
        f << "  \"pcfg_structs\": " << pcfg_struct_kept << ",\n";
        f << "  \"pcfg_terms\": " << pcfg_term_kept << ",\n";
        f << "  \"rethinking_frags\": " << frags_kept << ",\n";
        f << "  \"len_hist\": [";
        for (size_t i = 0; i <= 32; i++) f << (i ? "," : "") << len_hist[i];
        f << "]\n}\n";
    }

    double sec = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    cout << "[Split-A Trainer] unique=" << n_lines
         << " total_weight=" << cum_weight
         << " pcfg_structs=" << pcfg_struct_kept
         << " pcfg_terms=" << pcfg_term_kept
         << " frags=" << frags_kept
         << " elapsed=" << fixed << setprecision(2) << sec << "s\n";
    return 0;
}
