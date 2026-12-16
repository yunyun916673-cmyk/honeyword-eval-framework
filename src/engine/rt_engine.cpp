#include "features_common.hpp"

#include <chrono>
#include <iomanip>

using namespace std;
using namespace hw;

struct LinearLtrModel {
    // 10 features (within-group standardized): M=9 + f_tw_rule
    array<double, 10> w{};
    double bias = 0.0;
    bool loaded = false;

    void load_from_json(const JsonVal& obj) {
        const auto& arr = obj.obj.at("weights").arr;
        for (size_t i = 0; i < 10 && i < arr.size(); i++) w[i] = arr[i].num;
        if (obj.obj.count("bias")) bias = obj.obj.at("bias").num;
        loaded = true;
    }

    double score(const array<double, 10>& z) const {
        double s = bias;
        for (size_t i = 0; i < 10; i++) s += w[i] * z[i];
        return s;
    }
};

struct AttackerStats {
    u64 n = 0;
    u64 top1 = 0;
    u64 top3 = 0;
    double sum_rr = 0.0;
    double sum_rank = 0.0;

    void add(int rank1) {
        n++;
        if (rank1 == 1) top1++;
        if (rank1 <= 3) top3++;
        sum_rr += 1.0 / static_cast<double>(rank1);
        sum_rank += static_cast<double>(rank1);
    }
};

int main(int argc, char** argv) {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    auto t0 = chrono::steady_clock::now();

    string input_path, dict_path, assets_dir, tw_lex_path, ltr_path, out_path, dump_ranks_path;
    ModelConfig cfg;

    for (int i = 1; i < argc; i++) {
        string a = argv[i];
        auto need = [&]() -> string {
            if (i + 1 >= argc) throw runtime_error("Missing value for " + a);
            return argv[++i];
        };
        if (a == "--input") input_path = need();
        else if (a == "--dict") dict_path = need();
        else if (a == "--assets") assets_dir = need();
        else if (a == "--tw-lexicon") tw_lex_path = need();
        else if (a == "--ltr-weights") ltr_path = need();
        else if (a == "--out") out_path = need();
        else if (a == "--dump-ranks") dump_ranks_path = need();
        else if (a == "--k-target") cfg.k_target = stoi(need());
        else {
            cerr << "Unknown arg: " << a << "\n";
            return 1;
        }
    }

    if (input_path.empty() || dict_path.empty() || assets_dir.empty() || tw_lex_path.empty() || out_path.empty()) {
        cerr << "Usage: rt_engine --input <in.jsonl> --dict <dict.tsv> --assets <dir> --tw-lexicon <json> [--ltr-weights <json>] --out <out.json>\n";
        return 1;
    }

    SplitCAssets assets;
    assets.load_dict(dict_path);
    assets.load_split_c(assets_dir, cfg.markov_order);

    TwRuleScorer tw_scorer;
    tw_scorer.load(tw_lex_path);

    LinearLtrModel ltr_full, ltr_nodict;
    ltr_full.w = {1.0, -0.4, -0.3, -1.5, 0.7, 0.7, -0.1, -0.2, 0.0, 0.8};
    ltr_nodict.w = {0.0, -0.4, -0.3, -1.5, 0.8, 0.8, -0.1, -0.2, 0.0, 0.9};
    if (!ltr_path.empty()) {
        ifstream fl(ltr_path);
        if (!fl) throw runtime_error("Cannot open ltr weights: " + ltr_path);
        stringstream ss;
        ss << fl.rdbuf();
        JsonVal lj = JsonParser(ss.str()).parse();
        ltr_full.load_from_json(lj.obj.at("rt_ltr_full"));
        ltr_nodict.load_from_json(lj.obj.at("rt_ltr_nodict"));
    }

    auto records = load_sweetwords_jsonl(input_path);
    const int k = cfg.k_target;
    const array<string, 6> attacker_names = {
        "rt_dict", "rt_prob", "rt_geom", "rt_tw_rules", "rt_ltr_full", "rt_ltr_nodict"
    };
    array<AttackerStats, 6> stats{};

    ofstream f_ranks;
    if (!dump_ranks_path.empty()) f_ranks.open(dump_ranks_path);

    auto rank_of_real = [](const vector<double>& scores, int real_idx) -> int {
        constexpr double EPS = 1e-12;
        const double rs = scores[static_cast<size_t>(real_idx)];
        int rank = 1;
        for (int i = 0; i < static_cast<int>(scores.size()); i++) {
            if (i == real_idx) continue;
            if (scores[static_cast<size_t>(i)] > rs + EPS) {
                rank++;
            } else if (fabs(scores[static_cast<size_t>(i)] - rs) <= EPS && i < real_idx) {
                rank++;
            }
        }
        return rank;
    };

    size_t total_accounts = records.size();
    size_t ok_accounts = 0;

    for (const auto& rec : records) {
        if (rec.status != "OK" || static_cast<int>(rec.sweetwords.size()) != k ||
            rec.real_index < 0 || rec.real_index >= k) {
            continue;
        }
        ok_accounts++;
        const int ridx = rec.real_index;
        auto feats = compute_set_features(rec.sweetwords, assets, cfg);

        vector<array<double, 10>> raw_x(static_cast<size_t>(k));
        array<double, 10> g_mean{};
        for (int i = 0; i < k; i++) {
            const auto& f = feats[static_cast<size_t>(i)];
            double tw_s = tw_scorer.score(rec.sweetwords[static_cast<size_t>(i)]);
            raw_x[static_cast<size_t>(i)] = {f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8], tw_s};
            for (size_t d = 0; d < 10; d++) g_mean[d] += raw_x[static_cast<size_t>(i)][d];
        }
        for (size_t d = 0; d < 10; d++) g_mean[d] /= static_cast<double>(k);

        array<double, 10> g_std{};
        for (int i = 0; i < k; i++) {
            for (size_t d = 0; d < 10; d++) {
                double diff = raw_x[static_cast<size_t>(i)][d] - g_mean[d];
                g_std[d] += diff * diff;
            }
        }
        for (size_t d = 0; d < 10; d++) g_std[d] = sqrt(g_std[d] / static_cast<double>(k));

        array<vector<double>, 6> scores;
        for (auto& v : scores) v.resize(static_cast<size_t>(k));

        for (int i = 0; i < k; i++) {
            const auto& f = feats[static_cast<size_t>(i)];
            array<double, 10> z{};
            for (size_t d = 0; d < 10; d++) {
                z[d] = (g_std[d] > 1e-12) ? ((raw_x[static_cast<size_t>(i)][d] - g_mean[d]) / g_std[d]) : 0.0;
            }

            scores[0][static_cast<size_t>(i)] = f[0];               // rt_dict
            scores[1][static_cast<size_t>(i)] = f[4] + 0.1 * f[5];  // rt_prob
            scores[2][static_cast<size_t>(i)] = -f[3];              // rt_geom
            scores[3][static_cast<size_t>(i)] = raw_x[static_cast<size_t>(i)][9]; // rt_tw_rules
            scores[4][static_cast<size_t>(i)] = ltr_full.score(z);  // rt_ltr_full
            scores[5][static_cast<size_t>(i)] = ltr_nodict.score(z);// rt_ltr_nodict
        }

        array<int, 6> r_out{};
        for (size_t a = 0; a < 6; a++) {
            r_out[a] = rank_of_real(scores[a], ridx);
            stats[a].add(r_out[a]);
        }

        if (f_ranks.is_open()) {
            f_ranks << "{\"account_id\":\"" << json_escape(rec.account_id)
                    << "\",\"stratum\":\"" << json_escape(rec.stratum) << "\"";
            for (size_t a = 0; a < 6; a++) {
                f_ranks << ",\"" << attacker_names[a] << "\":" << r_out[a];
            }
            f_ranks << "}\n";
        }
    }

    double center = 0.5 * static_cast<double>(k + 1);
    double elapsed_ms = chrono::duration<double, milli>(chrono::steady_clock::now() - t0).count();

    ofstream fout(out_path);
    fout << fixed << setprecision(6);
    fout << "{\n";
    fout << "  \"total_accounts\": " << total_accounts << ",\n";
    fout << "  \"ok_accounts\": " << ok_accounts << ",\n";
    fout << "  \"k_target\": " << k << ",\n";
    fout << "  \"ideal_center_rank\": " << center << ",\n";
    fout << "  \"attackers\": {\n";
    for (size_t a = 0; a < 6; a++) {
        const auto& st = stats[a];
        double top1 = st.n ? static_cast<double>(st.top1) / static_cast<double>(st.n) : 0.0;
        double top3 = st.n ? static_cast<double>(st.top3) / static_cast<double>(st.n) : 0.0;
        double mrr = st.n ? st.sum_rr / static_cast<double>(st.n) : 0.0;
        double mr = st.n ? st.sum_rank / static_cast<double>(st.n) : center;
        double shift = fabs(mr - center);
        fout << "    \"" << attacker_names[a] << "\": {\n";
        fout << "      \"Top1\": " << top1 << ",\n";
        fout << "      \"Top3_secondary\": " << top3 << ",\n";
        fout << "      \"MRR\": " << mrr << ",\n";
        fout << "      \"MeanRank\": " << mr << ",\n";
        fout << "      \"AbsRankShift\": " << shift << "\n";
        fout << "    }" << (a + 1 < 6 ? "," : "") << "\n";
    }
    fout << "  },\n";
    fout << "  \"elapsed_ms\": " << setprecision(2) << elapsed_ms << "\n";
    fout << "}\n";
    return 0;
}
