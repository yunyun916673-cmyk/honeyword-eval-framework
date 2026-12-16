#include "features_common.hpp"

#include <chrono>
#include <iomanip>

using namespace std;
using namespace hw;

int main(int argc, char** argv) {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    auto t0 = chrono::steady_clock::now();

    string input_path, dict_path, assets_dir, out_path;
    string dump_ranks_path, dump_feats_path;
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
        else if (a == "--out") out_path = need();
        else if (a == "--dump-account-ranks") dump_ranks_path = need();
        else if (a == "--dump-features") dump_feats_path = need();
        else if (a == "--k-target") cfg.k_target = stoi(need());
        else if (a == "--nn-mode") cfg.nn_mode = need();
        else if (a == "--c-shift") cfg.c_shift = stod(need());
        else if (a == "--markov-order") cfg.markov_order = stoi(need());
        else if (a == "--alpha-smooth") cfg.alpha_smooth = stod(need());
        else if (a == "--eps-pcfg") cfg.eps_pcfg = stod(need());
        else {
            cerr << "Unknown arg: " << a << "\n";
            return 1;
        }
    }

    if (input_path.empty() || dict_path.empty() || assets_dir.empty() || out_path.empty()) {
        cerr << "Usage: hw_eval_engine --input <in.jsonl> --dict <dict.tsv> --assets <dir> --out <out.json>\n";
        return 1;
    }

    SplitCAssets assets;
    assets.load_dict(dict_path);
    assets.load_split_c(assets_dir, cfg.markov_order);

    auto records = load_sweetwords_jsonl(input_path);
    const int k = cfg.k_target;

    // Discrete rank histograms [M_FEATURES][k] (1-indexed ranks mapped to 0..k-1)
    array<vector<double>, M_FEATURES> rank_mass;
    for (size_t j = 0; j < M_FEATURES; j++) rank_mass[j].assign(static_cast<size_t>(k), 0.0);

    size_t total_accounts = records.size();
    size_t ok_accounts = 0;
    u64 typo_ed1_cands = 0;
    u64 typo_ed1_accts = 0;
    u64 typo_kbd_cands = 0;
    u64 total_decoys = 0;

    ofstream f_ranks;
    if (!dump_ranks_path.empty()) f_ranks.open(dump_ranks_path);
    ofstream f_feats;
    if (!dump_feats_path.empty()) {
        f_feats.open(dump_feats_path);
        f_feats << "account_id\tstratum\tis_real";
        for (const auto& fn : FEATURE_NAMES) f_feats << "\t" << fn;
        f_feats << "\n";
    }

    constexpr double TIE_EPS = 1e-12;

    for (const auto& rec : records) {
        if (rec.status != "OK" || static_cast<int>(rec.sweetwords.size()) != k ||
            rec.real_index < 0 || rec.real_index >= k) {
            continue;
        }
        ok_accounts++;
        const int ridx = rec.real_index;
        const string& real_pw = rec.sweetwords[static_cast<size_t>(ridx)];

        // Typo false-alarm proxy (ED <= 1 + secondary keyboard neighbor proxy)
        bool acct_has_ed1 = false;
        for (int idx = 0; idx < k; idx++) {
            if (idx == ridx) continue;
            total_decoys++;
            int ed = levenshtein_dist(rec.sweetwords[static_cast<size_t>(idx)], real_pw);
            if (ed <= 1) {
                typo_ed1_cands++;
                acct_has_ed1 = true;
            }
            double kd = keyboard_dist(rec.sweetwords[static_cast<size_t>(idx)], real_pw, cfg.c_shift);
            if (kd <= 1.25) {
                typo_kbd_cands++;
            }
        }
        if (acct_has_ed1) typo_ed1_accts++;

        // Compute M = 9 features for all k candidates
        auto feats = compute_set_features(rec.sweetwords, assets, cfg);

        if (f_feats.is_open()) {
            f_feats << setprecision(8);
            for (int idx = 0; idx < k; idx++) {
                f_feats << rec.account_id << "\t" << rec.stratum << "\t" << (idx == ridx ? 1 : 0);
                for (size_t j = 0; j < M_FEATURES; j++) f_feats << "\t" << feats[static_cast<size_t>(idx)][j];
                f_feats << "\n";
            }
        }

        // Deterministic tie-spreading within sweetword set
        array<int, M_FEATURES> L_arr{}, E_arr{};
        for (size_t j = 0; j < M_FEATURES; j++) {
            double pv = feats[static_cast<size_t>(ridx)][j];
            int L = 0, E = 0;
            for (int idx = 0; idx < k; idx++) {
                double v = feats[static_cast<size_t>(idx)][j];
                if (fabs(v - pv) <= TIE_EPS) E++;
                else if (v < pv) L++;
            }
            L_arr[j] = L;
            E_arr[j] = max(E, 1);
            double mass = 1.0 / static_cast<double>(E_arr[j]);
            for (int r = L; r < L + E_arr[j] && r < k; r++) {
                rank_mass[j][static_cast<size_t>(r)] += mass;
            }
        }

        if (f_ranks.is_open()) {
            f_ranks << "{\"account_id\":\"" << json_escape(rec.account_id)
                    << "\",\"stratum\":\"" << json_escape(rec.stratum)
                    << "\",\"has_ed1\":" << (acct_has_ed1 ? "true" : "false")
                    << ",\"L\":[";
            for (size_t j = 0; j < M_FEATURES; j++) f_ranks << (j ? "," : "") << L_arr[j];
            f_ranks << "],\"E\":[";
            for (size_t j = 0; j < M_FEATURES; j++) f_ranks << (j ? "," : "") << E_arr[j];
            f_ranks << "]}\n";
        }
    }

    // Exact O(k) two-sided KS distance per feature
    array<double, M_FEATURES> d_ks{};
    double max_d = 0.0;
    size_t bottleneck_idx = 0;
    if (ok_accounts > 0) {
        const double inv_n = 1.0 / static_cast<double>(ok_accounts);
        for (size_t j = 0; j < M_FEATURES; j++) {
            double cdf = 0.0;
            double best = 0.0;
            for (int r = 0; r < k; r++) {
                cdf += rank_mass[j][static_cast<size_t>(r)] * inv_n;
                double uni = static_cast<double>(r + 1) / static_cast<double>(k);
                double diff = fabs(cdf - uni);
                if (diff > best) best = diff;
            }
            d_ks[j] = best;
            if (best > max_d) {
                max_d = best;
                bottleneck_idx = j;
            }
        }
    }

    double s_sys_cond = (ok_accounts > 0) ? max(0.0, 1.0 - max_d) : 0.0;
    double coverage = (total_accounts > 0) ? (static_cast<double>(ok_accounts) / static_cast<double>(total_accounts)) : 0.0;
    double typo_ed1_cand_rate = (total_decoys > 0) ? (static_cast<double>(typo_ed1_cands) / static_cast<double>(total_decoys)) : 0.0;
    double typo_ed1_acct_rate = (ok_accounts > 0) ? (static_cast<double>(typo_ed1_accts) / static_cast<double>(ok_accounts)) : 0.0;
    double typo_kbd_cand_rate = (total_decoys > 0) ? (static_cast<double>(typo_kbd_cands) / static_cast<double>(total_decoys)) : 0.0;
    double elapsed_ms = chrono::duration<double, milli>(chrono::steady_clock::now() - t0).count();

    ofstream fout(out_path);
    fout << fixed << setprecision(6);
    fout << "{\n";
    fout << "  \"total_accounts\": " << total_accounts << ",\n";
    fout << "  \"ok_accounts\": " << ok_accounts << ",\n";
    fout << "  \"coverage\": " << coverage << ",\n";
    fout << "  \"low_coverage_flag\": " << (coverage < 0.95 ? "true" : "false") << ",\n";
    fout << "  \"k_target\": " << k << ",\n";
    fout << "  \"S_sys_cond\": " << s_sys_cond << ",\n";
    fout << "  \"S_sys_eff_appendix\": " << (coverage * s_sys_cond) << ",\n";
    fout << "  \"max_D_KS\": " << max_d << ",\n";
    fout << "  \"bottleneck\": \"" << FEATURE_NAMES[bottleneck_idx] << "\",\n";
    fout << "  \"D_KS\": {\n";
    for (size_t j = 0; j < M_FEATURES; j++) {
        fout << "    \"" << FEATURE_NAMES[j] << "\": " << d_ks[j] << (j + 1 < M_FEATURES ? "," : "") << "\n";
    }
    fout << "  },\n";
    fout << "  \"typo_ed1_cand_rate\": " << typo_ed1_cand_rate << ",\n";
    fout << "  \"typo_ed1_acct_rate\": " << typo_ed1_acct_rate << ",\n";
    fout << "  \"typo_kbd_cand_rate_secondary\": " << typo_kbd_cand_rate << ",\n";
    fout << "  \"elapsed_ms\": " << setprecision(2) << elapsed_ms << "\n";
    fout << "}\n";
    return 0;
}
