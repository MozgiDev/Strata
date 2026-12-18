// nc_serve.inc - the engine's server mode, included inside nc_engine.cu's anonymous namespace.
//
// A line protocol on stdin / stdout, for a front end that builds the prompt (tools/nemochonk/nc_server.py):
//   -> READY <ctx>
//   <- GEN <max_new> [temperature=.. top_p=.. top_k=.. min_p=.. seed=..] <id,id,...>
//   -> T <id>  per token, then  DONE <produced> <prompt tokens> <prompt ms> <writing ms> <stop|length>
//   <- STOP    (during a request: it ends after the current step)
//   <- QUIT
// One conversation is kept: a request that starts with the tokens already in the engine goes on from there, and one
// that starts with the last request's prompt goes on from a copy of the recurrent states taken after that prompt.
// Sampling is exact with the MTP draft: row 0 is sampled, and the draft counts only if the sample equals it.

struct Sampling {
    float temp = 1.f, top_p = 1.f, min_p = 0.005f;
    int top_k = 0;
    bool has_seed = false;
    uint64_t seed = 0;
};

struct Lines {
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::string> q;
    bool eof = false;
    std::atomic<bool> stop{false};
    void start() {
        std::thread([this] {
            std::string s;
            while (std::getline(std::cin, s)) {
                if (!s.empty() && s.back() == '\r') s.pop_back();
                if (s == "STOP") { stop = true; continue; }
                std::lock_guard<std::mutex> g(m);
                q.push_back(s);
                cv.notify_one();
            }
            std::lock_guard<std::mutex> g(m);
            eof = true;
            cv.notify_one();
        }).detach();
    }
    bool next(std::string& s) {
        std::unique_lock<std::mutex> g(m);
        cv.wait(g, [&] { return !q.empty() || eof; });
        if (q.empty()) return false;
        s = std::move(q.front());
        q.pop_front();
        return true;
    }
};

/// The token for row t: the best one at temperature 0, else a draw among the candidates the card listed.
int pick(Engine& E, int t, const Sampling& sp, std::mt19937_64& rng) {
    if (sp.temp <= 0.f) return E.best_of(t);
    const int r = t - E.head_off;
    const int n = std::min(E.HC->n[r], kCand);
    if (n <= 1) return E.best_of(t);
    std::vector<std::pair<float, int>> c((size_t) n);
    float mx = -INFINITY;
    for (int i = 0; i < n; ++i) { c[(size_t) i] = {E.HC->lg[r][i], E.HC->id[r][i]}; mx = std::max(mx, c[(size_t) i].first); }
    for (auto& x : c) x.first = std::exp((x.first - mx) / sp.temp);
    std::sort(c.begin(), c.end(), [](auto& a, auto& b) { return a.first > b.first; });
    size_t keep = c.size();
    if (sp.min_p > 0.f) while (keep > 1 && c[keep - 1].first < sp.min_p * c[0].first) --keep;
    if (sp.top_k > 0) keep = std::min(keep, (size_t) sp.top_k);
    double tot = 0;
    for (size_t i = 0; i < keep; ++i) tot += c[i].first;
    if (sp.top_p < 1.f) {
        double cum = 0;
        for (size_t i = 0; i < keep; ++i) { cum += c[i].first; if (cum >= sp.top_p * tot) { keep = i + 1; tot = cum; break; } }
    }
    double u = std::uniform_real_distribution<double>(0.0, tot)(rng);
    for (size_t i = 0; i < keep; ++i) { u -= c[i].first; if (u <= 0) return c[i].second; }
    return c[keep - 1].second;
}

/// The recurrent states (GDP state and ring of the 32 linear layers) after a prompt.  The attention caches need no copy:
/// what follows the prompt only writes later positions.
struct Snap {
    std::vector<float*> S, R;
    int spos = 0, pos = 0;
    std::vector<int> ids;
    bool ok = false;
};
void snap_take(Engine& E, Snap& sn, const std::vector<int>& ids) {
    size_t k = 0;
    for (auto& l : E.L) {
        if (!l.S) continue;
        if (sn.S.size() <= k) { sn.S.push_back(E.dev<float>((size_t) kHeads * kVd * kKd, false)); sn.R.push_back(E.dev<float>((size_t) kRing * kRaw, false)); }
        CK(cudaMemcpy(sn.S[k], l.S, sizeof(float) * kHeads * kVd * kKd, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(sn.R[k], l.raw, sizeof(float) * kRing * kRaw, cudaMemcpyDeviceToDevice));
        ++k;
    }
    sn.spos = E.spos; sn.pos = E.pos; sn.ids = ids; sn.ok = true;
}
void snap_restore(Engine& E, const Snap& sn) {
    size_t k = 0;
    for (auto& l : E.L) {
        if (!l.S) continue;
        CK(cudaMemcpy(l.S, sn.S[k], sizeof(float) * kHeads * kVd * kKd, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(l.raw, sn.R[k], sizeof(float) * kRing * kRaw, cudaMemcpyDeviceToDevice));
        ++k;
    }
    E.spos = sn.spos; E.pos = sn.pos;
}

int serve(Engine& E, int win) {
    constexpr int kEos = 2;
    Lines in;
    in.start();
    E.cpu->awake(false);
    printf("READY %d\n", E.ctx);
    fflush(stdout);
    const bool use_mtp = env_int("NC_MTP", 1) != 0;
    std::vector<int> seq;       // the conversation: E.pos of its tokens are in the engine
    Snap sn;
    std::string line;
    while (in.next(line)) {
        if (line == "QUIT") break;
        if (line.rfind("GEN ", 0) != 0) { printf("ERR unknown command\n"); fflush(stdout); continue; }
        std::istringstream ss(line.substr(4));
        std::string w;
        int max_new = 0;
        Sampling sp;
        std::vector<int> ids;
        ss >> max_new;
        while (ss >> w) {
            const size_t e = w.find('=');
            if (e == std::string::npos) {
                std::istringstream is(w);
                std::string x;
                while (std::getline(is, x, ',')) if (!x.empty()) ids.push_back(atoi(x.c_str()));
                continue;
            }
            const std::string k = w.substr(0, e), v = w.substr(e + 1);
            if (k == "temperature") sp.temp = (float) atof(v.c_str());
            else if (k == "top_p") sp.top_p = (float) atof(v.c_str());
            else if (k == "top_k") sp.top_k = atoi(v.c_str());
            else if (k == "min_p") sp.min_p = (float) atof(v.c_str());
            else if (k == "seed") { sp.has_seed = true; sp.seed = strtoull(v.c_str(), nullptr, 10); }
        }
        if (ids.empty() || (int) ids.size() + 2 >= E.ctx) {
            printf("ERR the prompt (%zu tokens) does not fit the context (%d)\n", ids.size(), E.ctx);
            fflush(stdout);
            continue;
        }
        std::mt19937_64 rng(sp.has_seed ? sp.seed : std::random_device{}() * 0x9e3779b97f4a7c15ull ^ (uint64_t) Clock::now().time_since_epoch().count());
        E.lthr = sp.temp > 0.f ? sp.temp * std::log(std::max(sp.min_p, 1e-4f)) : 0.f;
        in.stop = false;
        E.cpu->awake(true);
        const auto t0 = Clock::now();
        auto starts_with = [&](const std::vector<int>& a, int n) {
            return n > 0 && (int) a.size() >= n && (int) ids.size() > n && std::equal(a.begin(), a.begin() + n, ids.begin());
        };
        int keep = 0;
        if (starts_with(seq, E.pos)) keep = E.pos;
        else if (sn.ok && starts_with(sn.ids, sn.pos)) { snap_restore(E, sn); keep = sn.pos; }
        else E.reset();
        E.kv_fit((long long) ids.size(), true);   // a new or shorter conversation gives the keys' spare slots back
        seq = ids;
        int nx = -1, d = -1;
        for (size_t i = (size_t) keep; i < ids.size();) {
            const int T = (int) std::min<size_t>((size_t) win, ids.size() - i);
            const bool last = i + (size_t) T == ids.size();
            E.nohead = !last;   // only the last window's logits are read
            E.commit = true;    // prompt tokens: the GDP states are stored after the window
            E.step(ids.data() + i, T);
            E.commit = false;
            if (last) nx = pick(E, T - 1, sp, rng);
            if (use_mtp) {
                // the MTP block over the prompt too: its attention needs those keys
                int nt[kMaxT];
                for (int t = 0; t < T; ++t) nt[t] = i + (size_t) t + 1 < ids.size() ? ids[i + (size_t) t + 1] : nx;
                E.mtp_step(nt, T);
                if (last) d = E.best_of(T - 1);
            }
            E.nohead = false;
            E.pos += T;
            i += (size_t) T;
        }
        const double prompt_ms = ms_since(t0);
        snap_take(E, sn, ids);
        const auto t1 = Clock::now();
        int produced = 0;
        const char* fin = "length";
        auto emit = [&](int tk) -> bool {
            if (tk == kEos) { fin = "stop"; return false; }
            printf("T %d\n", tk);
            fflush(stdout);
            ++produced;
            seq.push_back(tk);
            if (produced >= max_new) { fin = "length"; return false; }
            if (in.stop) { fin = "stop"; return false; }
            return true;
        };
        if (emit(nx))
            while (true) {
                if (E.pos + 3 > E.ctx) { fin = "length"; break; }
                const int T = use_mtp && d >= 0 ? 2 : 1, tk[2] = {nx, d};
                E.step(tk, T);
                const int s0 = pick(E, 0, sp, rng);
                if (T == 2 && s0 == d) {
                    const int s1 = pick(E, 1, sp, rng), dd = d, nt[2] = {d, s1};
                    E.mtp_step(nt, 2);
                    E.pos += 2; nx = s1; d = E.best_of(1);
                    if (!emit(dd) || !emit(s1)) break;
                } else {
                    if (use_mtp) { const int nt[1] = {s0}; E.mtp_step(nt, 1); d = E.best_of(0); }
                    E.pos += 1; nx = s0;
                    if (!emit(s0)) break;
                }
            }
        E.cpu->awake(false);
        printf("DONE %d %zu %.1f %.1f %s\n", produced, ids.size(), prompt_ms, ms_since(t1), fin);
        fflush(stdout);
        fprintf(stderr, "request: %zu prompt tokens (%d reused) in %.0f ms, %d written in %.0f ms (%.1f tok/s), %s\n", ids.size(), keep, prompt_ms,
                produced, ms_since(t1), produced / std::max(1e-3, ms_since(t1)) * 1e3, fin);
    }
    return 0;
}
