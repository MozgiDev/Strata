// nc_probe.inc - fidelity probe (included inside nc_engine.cu's anonymous namespace), one model load for a whole corpus.
//
//   --probe-gen FILE --n N : FILE has one prompt per line (ids, comma separated).  For each: a greedy continuation of up
//                            to N tokens (ends at EOS), printed as one line of ids.
//   --probe-follow FILE    : FILE lines are "prompt ids;continuation ids".  Each is run as one prompt in windows (heads on
//                            every window).  For each continuation token c_j, the row before it gives the engine's own
//                            pick and the log-probability of c_j.  Prints per line: "n same sum_logp_forced sum_gap"
//                            where gap = logp(own pick) - logp(c_j) (0 when they agree).
// Same method as the Qwen4 probe (q4bench.py probe + fid.py): a quantization is judged by how often it picks the
// reference's token on the reference's own text.

std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> v;
    std::istringstream is(s);
    std::string x;
    while (std::getline(is, x, ',')) if (!x.empty()) v.push_back(atoi(x.c_str()));
    return v;
}

int probe_gen(Engine& E, const std::string& file, int n, int win) {
    std::ifstream f(file);
    std::string line;
    E.cpu->awake(true);
    int k = 0;
    while (std::getline(f, line)) {
        const auto ids = parse_ids(line);
        if (ids.empty()) { printf("\n"); continue; }
        E.reset();
        int lastT = 1;
        for (size_t i = 0; i < ids.size();) {
            const int T = (int) std::min<size_t>((size_t) win, ids.size() - i);
            E.nohead = i + (size_t) T < ids.size();
            E.commit = true;
            E.step(ids.data() + i, T);
            E.commit = false;
            E.nohead = false;
            E.pos += T; i += (size_t) T; lastT = T;
        }
        int nx = E.best_of(lastT - 1);
        std::vector<int> out;
        for (int j = 0; j < n && nx != 2 && E.pos + 2 < E.ctx; ++j) {
            out.push_back(nx);
            E.step(&nx, 1); E.pos++; nx = E.best_of(0);
        }
        for (size_t j = 0; j < out.size(); ++j) printf("%d%s", out[j], j + 1 < out.size() ? "," : "");
        printf("\n");
        fflush(stdout);
        fprintf(stderr, "probe-gen %d: %zu prompt tokens, %zu generated\n", ++k, ids.size(), out.size());
    }
    return 0;
}

int probe_follow(Engine& E, const std::string& file, int win) {
    std::ifstream f(file);
    std::string line;
    E.cpu->awake(true);
    int k = 0;
    while (std::getline(f, line)) {
        const size_t sc = line.find(';');
        if (sc == std::string::npos) { printf("0 0 0 0\n"); continue; }
        const auto p = parse_ids(line.substr(0, sc)), c = parse_ids(line.substr(sc + 1));
        std::vector<int> ids = p;
        ids.insert(ids.end(), c.begin(), c.end());
        E.reset();
        int n = 0, same = 0;
        double slp = 0, sgap = 0;
        for (size_t i = 0; i < ids.size();) {
            const int T = (int) std::min<size_t>((size_t) std::min(win, kHeadRows), ids.size() - i);
            // rows i .. i+T-1 predict tokens i+1 .. i+T; the continuation starts at p.size()
            const bool need = i + (size_t) T >= p.size() && i + 1 < ids.size();
            E.nohead = !need;
            E.commit = true;
            E.step(ids.data() + i, T);
            E.commit = false;
            E.nohead = false;
            if (need) {
                CK(cudaMemcpy(E.hlogits, E.logits, (size_t) T * 262144 * 4, cudaMemcpyDeviceToHost));
                for (int t = 0; t < T; ++t) {
                    const size_t q = i + (size_t) t + 1;   // the token this row predicts
                    if (q < p.size() || q >= ids.size()) continue;
                    const float* y = E.hlogits + (size_t) t * 262144;
                    float mx = -INFINITY; int am = 0;
                    for (int v = 0; v < 262144; ++v) if (y[v] > mx) { mx = y[v]; am = v; }
                    double se = 0;
                    for (int v = 0; v < 262144; ++v) se += std::exp((double) (y[v] - mx));
                    const double lse = mx + std::log(se), lpf = y[ids[q]] - lse, lpo = mx - lse;
                    if (E.head2) am = E.best_of(t);   // the exact best (the card's logits are the approximate head's)
                    ++n; same += am == ids[q]; slp += lpf; sgap += lpo - lpf;
                }
            }
            E.pos += T; i += (size_t) T;
        }
        printf("%d %d %.6f %.6f\n", n, same, slp, sgap);
        fflush(stdout);
        fprintf(stderr, "probe-follow %d: %d positions, %.1f %% same\n", ++k, n, 100.0 * same / std::max(1, n));
    }
    return 0;
}
