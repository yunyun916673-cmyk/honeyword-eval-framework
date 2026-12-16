#include "features_common.hpp"
#include <iomanip>

using namespace std;
using namespace hw;

int main(int argc, char** argv) {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    string input_path, dict_path, assets_dir, tw_lex_path, out_path;
    ModelConfig cfg;
    for (int i = 1; i < argc; i++) {
        string a = argv[i];
        auto need = [&]() -> string { return argv[++i]; };
        if (a == "--input") input_path = need();
        else if (a == "--dict") dict_path = need();
        else if (a == "--assets") assets_dir = need();
        else if (a == "--tw-lexicon") tw_lex_path = need();
        else if (a == "--out") out_path = need();
    }

    SplitCAssets assets;
    assets.load_dict(dict_path);
    assets.load_split_c(assets_dir, cfg.markov_order);
    TwRuleScorer tw;
    tw.load(tw_lex_path);

    auto records = load_sweetwords_jsonl(input_path);
    ofstream fout(out_path);
    fout << setprecision(8);
    for (const auto& rec : records) {
        if (rec.status != "OK" || static_cast<int>(rec.sweetwords.size()) != cfg.k_target) continue;
        auto feats = compute_set_features(rec.sweetwords, assets, cfg);
        for (int i = 0; i < cfg.k_target; i++) {
            fout << rec.account_id << "\t" << (i == rec.real_index ? 1 : 0);
            for (size_t j = 0; j < M_FEATURES; j++) fout << "\t" << feats[static_cast<size_t>(i)][j];
            fout << "\t" << tw.score(rec.sweetwords[static_cast<size_t>(i)]) << "\n";
        }
    }
    return 0;
}
