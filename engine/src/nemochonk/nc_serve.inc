// nc_serve.inc - the engine's server mode, included inside nc_engine.cu's anonymous namespace.
//
// A line protocol on stdin / stdout, for a front end that builds the prompt (tools/nemochonk/nc_server.py):
//   -> READY <ctx>
//   <- GEN <max_new> [temperature=.. top_p=.. top_k=.. min_p=.. seed=..] <id,id,...>
//   -> PP <read> <total> after each prompt window, T <id> per token, then
//      DONE <produced> <prompt tokens> <prompt ms> <writing ms> <stop|length> <reused> <drafts> <accepted>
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
/// The sampling distribution of row r of a candidate list: temperature, min_p, top_k, top_p, normalized.
/// Empty when the list has at most one entry (the caller then takes the row's best).
std::vector<std::pair<int, double>> dist_of(const HostCand* H, int r, const Sampling& sp) {
    std::vector<std::pair<int, double>> c;
    const int n = std::min(H->n[r], kCand);
    if (n <= 1) return c;
    c.resize((size_t) n);
    float mx = -INFINITY;
    for (int i = 0; i < n; ++i) mx = std::max(mx, H->lg[r][i]);
    for (int i = 0; i < n; ++i) c[(size_t) i] = {H->id[r][i], std::exp((double) (H->lg[r][i] - mx) / sp.temp)};
    std::sort(c.begin(), c.end(), [](auto& a, auto& b) { return a.second > b.second; });
    size_t keep = c.size();
    if (sp.min_p > 0.f) while (keep > 1 && c[keep - 1].second < sp.min_p * c[0].second) --keep;
    if (sp.top_k > 0) keep = std::min(keep, (size_t) sp.top_k);
    double tot = 0;
    for (size_t i = 0; i < keep; ++i) tot += c[i].second;
    if (sp.top_p < 1.f) {
        double cum = 0;
        for (size_t i = 0; i < keep; ++i) { cum += c[i].second; if (cum >= sp.top_p * tot) { keep = i + 1; tot = cum; break; } }
    }
    c.resize(keep);
    for (auto& x : c) x.second /= tot;
    return c;
}
int draw(const std::vector<std::pair<int, double>>& c, std::mt19937_64& rng) {
    double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    for (auto& x : c) { u -= x.second; if (u <= 0) return x.first; }
    return c.back().first;
}
int pick(Engine& E, int t, const Sampling& sp, std::mt19937_64& rng) {
    if (sp.temp <= 0.f) return E.best_of(t);
    const auto c = dist_of(E.HC, t - E.head_off, sp);
    return c.empty() ? E.best_of(t) : draw(c, rng);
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

/// Saved conversation session in host RAM (all 32 GDP recurrent states + 9 MQA KV layers) for instant agent switching.
struct HostSession {
    std::vector<int> ids;           // exact length == pos
    int pos = 0, spos = 0;
    std::vector<uint8_t> gdp;       // 32 layers x (S + raw + qkv)
    std::vector<uint8_t> kv;        // pos * kv_tok bytes (contiguous VRAM slice)
    uint64_t lru = 0;
    size_t bytes() const { return gdp.size() + kv.size() + ids.size() * sizeof(int); }
};
struct SessionCache {
    std::vector<HostSession> items;
    size_t max_bytes = 0;
    int max_items = 0;
    uint64_t tick = 0;
    void init() {
        max_items = env_int("NC_SESSIONS", 8);
        max_bytes = (size_t) std::max(0, env_int("NC_SESSIONS_MB", 4096)) << 20;
    }
    size_t total_bytes() const {
        size_t s = 0;
        for (auto& x : items) s += x.bytes();
        return s;
    }
    static size_t gdp_bytes(const Engine& E) {
        size_t n = 0;
        const size_t per = sizeof(float) * ((size_t) kHeads * kVd * kKd + (size_t) kRing * kRaw + (size_t) kRing * kQkvRow);
        for (auto& l : E.L) if (l.S) n += per;
        return n;
    }
    void evict_for(size_t need) {
        while (!items.empty() && ((int) items.size() >= max_items || total_bytes() + need > max_bytes)) {
            auto it = std::min_element(items.begin(), items.end(), [](const HostSession& a, const HostSession& b) { return a.lru < b.lru; });
            items.erase(it);
        }
    }
    void save(Engine& E, const std::vector<int>& seq) {
        if (max_items <= 0 || max_bytes == 0 || E.pos < 32 || (int) seq.size() < E.pos) return;
        const size_t gb = gdp_bytes(E), kb = (size_t) E.pos * (size_t) E.kv_tok;
        if (gb + kb > max_bytes) return;
        // Replace an existing session if it is a prefix of this one (same agent advancing turns) or identical
        for (size_t i = 0; i < items.size(); ++i) {
            if (items[i].pos <= E.pos && std::equal(items[i].ids.begin(), items[i].ids.end(), seq.begin())) {
                items.erase(items.begin() + (ptrdiff_t) i);
                break;
            }
        }
        evict_for(gb + kb);
        HostSession s;
        s.ids.assign(seq.begin(), seq.begin() + E.pos);
        s.pos = E.pos; s.spos = E.spos; s.lru = ++tick;
        s.gdp.resize(gb);
        uint8_t* dst = s.gdp.data();
        const size_t bS = sizeof(float) * kHeads * kVd * kKd;
        const size_t bR = sizeof(float) * kRing * kRaw;
        const size_t bQ = sizeof(float) * kRing * kQkvRow;
        for (auto& l : E.L) {
            if (!l.S) continue;
            CK(cudaMemcpy(dst, l.S, bS, cudaMemcpyDeviceToHost)); dst += bS;
            CK(cudaMemcpy(dst, l.raw, bR, cudaMemcpyDeviceToHost)); dst += bR;
            CK(cudaMemcpy(dst, l.qkv, bQ, cudaMemcpyDeviceToHost)); dst += bQ;
        }
        s.kv.resize(kb);
        const uint8_t* kv_src = E.kv_elastic ? (E.pool + (size_t) E.slots * kRec - kb) : (const uint8_t*) E.kv;
        CK(cudaMemcpy(s.kv.data(), kv_src, kb, cudaMemcpyDeviceToHost));
        items.push_back(std::move(s));
    }
    /// Finds the cached session with the longest exact prefix matching `ids` (strictly shorter than ids.size()).
    int find_best(const std::vector<int>& ids) const {
        int best = -1, best_len = 0;
        for (int i = 0; i < (int) items.size(); ++i) {
            const auto& s = items[(size_t) i];
            if (s.pos > best_len && s.pos < (int) ids.size() && std::equal(s.ids.begin(), s.ids.end(), ids.begin())) {
                best = i; best_len = s.pos;
            }
        }
        return best;
    }
    int restore(Engine& E, int idx, std::vector<int>& seq) {
        HostSession& s = items[(size_t) idx];
        s.lru = ++tick;
        const auto a = Clock::now();
        E.kv_fit((long long) s.pos, true);
        CK(cudaStreamSynchronize(E.cp));
        const uint8_t* src = s.gdp.data();
        const size_t bS = sizeof(float) * kHeads * kVd * kKd;
        const size_t bR = sizeof(float) * kRing * kRaw;
        const size_t bQ = sizeof(float) * kRing * kQkvRow;
        for (auto& l : E.L) {
            if (!l.S) continue;
            CK(cudaMemcpy(l.S, src, bS, cudaMemcpyHostToDevice)); src += bS;
            CK(cudaMemcpy(l.raw, src, bR, cudaMemcpyHostToDevice)); src += bR;
            CK(cudaMemcpy(l.qkv, src, bQ, cudaMemcpyHostToDevice)); src += bQ;
        }
        uint8_t* kv_dst = E.kv_elastic ? (E.pool + (size_t) E.slots * kRec - s.kv.size()) : (uint8_t*) E.kv;
        CK(cudaMemcpy(kv_dst, s.kv.data(), s.kv.size(), cudaMemcpyHostToDevice));
        E.pos = s.pos; E.spos = s.spos;
        seq = s.ids;
        fprintf(stderr, "session: restored %d tokens from RAM in %.1f ms (%zu cached, %.0f MiB)\n",
                s.pos, ms_since(a), items.size(), total_bytes() / 1048576.0);
        return s.pos;
    }
};

int serve(Engine& E, int win) {
    constexpr int kEos = 2;
    Lines in;
    in.start();
    E.cpu->awake(false);
    printf("READY %d %d %d %.0f\n", E.ctx, E.slots, E.n_moe * kExperts, (double) E.slots * kRec / 1048576.0);   // context, expert slots in VRAM, experts, their MiB
    fflush(stdout);
    const bool use_mtp = env_int("NC_MTP", 1) != 0;
    std::vector<int> seq;       // the conversation: E.pos of its tokens are in the engine
    Snap sn;
    SessionCache scache;
    scache.init();
    std::string line;
    while (in.next(line)) {
        if (line == "QUIT") break;
        if (line.rfind("GEN ", 0) != 0) { printf("ERR unknown command\n"); fflush(stdout); continue; }
        std::istringstream ss(line.substr(4));
        std::string w;
        int max_new = 0;
        Sampling sp;
        std::vector<int> ids;
        std::string emb_path;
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
            else if (k == "emb") emb_path = v;   // the images' rows (float32, kDim each, one per [IMG] token in order)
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
        // images: the [IMG] tokens (id 10) take the rows of the embeddings file in order
        std::vector<float> img_rows; std::vector<int> img_at;
        if (!emb_path.empty()) {
            FILE* f = fopen(emb_path.c_str(), "rb");
            if (f) {
                fseek(f, 0, SEEK_END); const long nb = ftell(f); fseek(f, 0, SEEK_SET);
                img_rows.resize((size_t) nb / 4);
                if (fread(img_rows.data(), 4, img_rows.size(), f) != img_rows.size()) img_rows.clear();
                fclose(f);
            }
            const int n_img = (int) (img_rows.size() / kDim);
            img_at.assign(ids.size(), -1);
            int r = 0;
            for (size_t i = 0; i < ids.size(); ++i) if (ids[i] == 10 && r < n_img) img_at[i] = r++;
            E.img_at = img_at.data(); E.img_at_n = (int64_t) img_at.size(); E.img_emb = img_rows.data();
            fprintf(stderr, "images: %d [IMG] rows from %s\n", r, emb_path.c_str());
        }
        int keep = 0;
        if (starts_with(seq, E.pos)) keep = E.pos;
        else if (sn.ok && starts_with(sn.ids, sn.pos)) { snap_restore(E, sn); keep = sn.pos; }
        else {
            const int hit = scache.find_best(ids);
            if (hit >= 0) scache.items[(size_t) hit].lru = ++scache.tick;
            scache.save(E, seq);
            if (hit >= 0) {
                const int hit2 = scache.find_best(ids);
                if (hit2 >= 0) keep = scache.restore(E, hit2, seq);
                else E.reset();
            } else {
                E.reset();
            }
        }
        E.kv_fit((long long) ids.size(), true);   // a new or shorter conversation gives the keys' spare slots back
        seq = ids;
        int nx = -1, d = -1;
        // NC_SPEC (sampling only): the draft is drawn from the draft head's own distribution q (same filters), and
        // checked by speculative sampling; otherwise it is the draft head's best token
        static const bool spec = env_int("NC_SPEC", 1) != 0;
        std::vector<std::pair<int, double>> qd;
        int n_dr = 0, n_ac = 0;
        auto draft = [&](int t) -> int {
            qd.clear();
            if (!spec || sp.temp <= 0.f) return E.best_of(t);
            qd = dist_of(E.HCd, t - E.head_off, sp);
            if (qd.empty()) { const int b = E.best_of(t); qd.push_back({b, 1.0}); return b; }
            return draw(qd, rng);
        };
        for (size_t i = (size_t) keep; i < ids.size();) {
            const int T = (int) std::min<size_t>((size_t) win, ids.size() - i);
            const bool last = i + (size_t) T == ids.size();
            E.nohead = !last;   // only the last window's logits are read
            E.commit = true;    // prompt tokens: the GDP states are stored after the window
            E.step(ids.data() + i, T);
            E.commit = false;
            if (last) nx = pick(E, T - 1, sp, rng);
            static const int mtail = env_int("NC_MTP_TAIL", 4096);   // the MTP block over the prompt's last tokens only
            if (use_mtp && mtail > 0 && i + (size_t) T + (size_t) mtail < ids.size()) E.mtp_skip(T);
            else if (use_mtp) {
                // the MTP block over the prompt too: its attention needs those keys
                int nt[kMaxT];
                for (int t = 0; t < T; ++t) nt[t] = i + (size_t) t + 1 < ids.size() ? ids[i + (size_t) t + 1] : nx;
                E.mtp_step(nt, T);
                if (last) d = draft(T - 1);
            }
            E.nohead = false;
            E.pos += T;
            i += (size_t) T;
            if (!last) { printf("PP %zu %zu\n", i, ids.size()); fflush(stdout); }
        }
        E.img_at = nullptr; E.img_at_n = 0; E.img_emb = nullptr;   // decoding writes no image token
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
                int s0;
                bool acc;
                if (T == 2 && spec && sp.temp > 0.f && !qd.empty()) {
                    // speculative sampling: keep the draft with probability min(1, p(d) / q(d)), else draw from
                    // max(0, p - q): the tokens follow p exactly
                    auto p = dist_of(E.HC, 0, sp);
                    if (p.empty()) p.push_back({E.best_of(0), 1.0});
                    double pd = 0, qv = 0;
                    for (auto& x : p) if (x.first == d) pd = x.second;
                    for (auto& x : qd) if (x.first == d) qv = x.second;
                    const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
                    acc = qv > 0 && u * qv < pd;
                    if (acc) s0 = d;
                    else {
                        double tot = 0;
                        for (auto& x : p) {
                            double qx = 0;
                            for (auto& y : qd) if (y.first == x.first) { qx = y.second; break; }
                            x.second = std::max(0.0, x.second - qx); tot += x.second;
                        }
                        if (tot <= 0) s0 = draw(dist_of(E.HC, 0, sp).empty() ? p : dist_of(E.HC, 0, sp), rng);
                        else { for (auto& x : p) x.second /= tot; s0 = draw(p, rng); }
                    }
                } else {
                    s0 = pick(E, 0, sp, rng);
                    acc = T == 2 && s0 == d;
                }
                if (T == 2) { ++n_dr; n_ac += acc; }
                if (T == 2 && acc) {
                    const int s1 = pick(E, 1, sp, rng), dd = d, nt[2] = {d, s1};
                    E.mtp_step(nt, 2);
                    E.pos += 2; nx = s1; d = draft(1);
                    if (!emit(dd) || !emit(s1)) break;
                } else {
                    if (use_mtp) { const int nt[1] = {s0}; E.mtp_step(nt, 1); d = draft(0); }
                    E.pos += 1; nx = s0;
                    if (!emit(s0)) break;
                }
            }
        E.cpu->awake(false);
        printf("DONE %d %zu %.1f %.1f %s %d %d %d\n", produced, ids.size(), prompt_ms, ms_since(t1), fin, keep, n_dr, n_ac);
        fflush(stdout);
        fprintf(stderr, "request: %zu prompt tokens (%d reused) in %.0f ms, %d written in %.0f ms (%.1f tok/s), %s; drafts %d accepted %d (%.0f %%)\n", ids.size(), keep, prompt_ms,
                produced, ms_since(t1), produced / std::max(1e-3, ms_since(t1)) * 1e3, fin, n_dr, n_ac, 100.0 * n_ac / std::max(1, n_dr));
    }
    return 0;
}
