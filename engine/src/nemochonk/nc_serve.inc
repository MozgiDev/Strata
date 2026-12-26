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
    std::vector<int> bstop;
    bool eof = false;
    std::atomic<bool> stop{false};
    void start() {
        std::thread([this] {
            std::string s;
            while (std::getline(std::cin, s)) {
                if (!s.empty() && s.back() == '\r') s.pop_back();
                if (s == "STOP") { stop = true; continue; }
                if (s.rfind("BSTOP ", 0) == 0) {
                    const int rid = atoi(s.c_str() + 6);
                    std::lock_guard<std::mutex> g(m);
                    bstop.push_back(rid);
                    continue;
                }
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
    bool has_next() {
        std::lock_guard<std::mutex> g(m);
        return !q.empty();
    }
    bool peek_is_bgen() {
        std::lock_guard<std::mutex> g(m);
        return !q.empty() && q.front().rfind("BGEN ", 0) == 0;
    }
    static int bgen_line_lcp(const std::string& line, const std::vector<int>& ids) {
        if (line.rfind("BGEN ", 0) != 0 || ids.size() < 2) return 0;
        const char* p = line.c_str() + 5;
        auto skip_ws = [&]() { while (*p == ' ' || *p == '\t') ++p; };
        auto skip_tok = [&]() { skip_ws(); while (*p && *p != ' ' && *p != '\t') ++p; };
        skip_tok(); // rid
        skip_tok(); // max_new
        const char* list = nullptr;
        while (*p) {
            skip_ws();
            if (!*p) break;
            const char* start = p;
            bool has_eq = false;
            while (*p && *p != ' ' && *p != '\t') { if (*p == '=') has_eq = true; ++p; }
            if (!has_eq) { list = start; break; }
        }
        if (!list) return 0;
        const size_t limit = ids.size() - 1;
        size_t k = 0;
        const char* q = list;
        while (k < limit && *q && *q != ' ' && *q != '\t') {
            if (*q == ',') { ++q; continue; }
            int sign = 1;
            if (*q == '-') { sign = -1; ++q; }
            int v = 0;
            bool any = false;
            while (*q >= '0' && *q <= '9') { v = v * 10 + (*q - '0'); ++q; any = true; }
            if (!any) break;
            if (sign * v != ids[k]) break;
            ++k;
            if (*q == ',') ++q;
        }
        return (int) k;
    }
    /// Peeks queued BGEN prompts (without popping) and returns the longest shared prefix >= 256 strictly < ids.size().
    int peek_bgen_lcp(const std::vector<int>& ids, const std::deque<std::string>& deferred) {
        int best = 0;
        for (const auto& s : deferred) {
            const int l = bgen_line_lcp(s, ids);
            if (l > best) best = l;
        }
        std::lock_guard<std::mutex> g(m);
        for (const auto& s : q) {
            const int l = bgen_line_lcp(s, ids);
            if (l > best) best = l;
        }
        return best >= 256 ? best : 0;
    }
    bool try_next(std::string& s) {
        std::lock_guard<std::mutex> g(m);
        if (q.empty()) return false;
        s = std::move(q.front());
        q.pop_front();
        return true;
    }
    bool take_bstop(int rid) {
        std::lock_guard<std::mutex> g(m);
        auto it = std::find(bstop.begin(), bstop.end(), rid);
        if (it == bstop.end()) return false;
        bstop.erase(it);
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
    void save_from(Engine& E, const std::vector<int>& seq, int pos, int spos, const uint8_t* gdp_vram, const uint8_t* kv_top) {
        if (max_items <= 0 || max_bytes == 0 || pos < 32 || (int) seq.size() < pos) return;
        const size_t gb = gdp_bytes(E), kb = (size_t) pos * (size_t) E.kv_tok;
        if (gb + kb > max_bytes) return;
        for (size_t i = 0; i < items.size(); ++i) {
            if (items[i].pos == pos && std::equal(items[i].ids.begin(), items[i].ids.end(), seq.begin())) {
                items.erase(items.begin() + (ptrdiff_t) i);
                break;
            }
        }
        evict_for(gb + kb);
        HostSession s;
        s.ids.assign(seq.begin(), seq.begin() + pos);
        s.pos = pos; s.spos = spos; s.lru = ++tick;
        s.gdp.resize(gb);
        if (gdp_vram) {
            CK(cudaMemcpy(s.gdp.data(), gdp_vram, gb, cudaMemcpyDeviceToHost));
        } else {
            uint8_t* dst = s.gdp.data();
            const size_t bS = Engine::kGdpS, bR = Engine::kGdpR, bQ = Engine::kGdpQ;
            for (auto& l : E.L) {
                if (!l.S) continue;
                CK(cudaMemcpy(dst, l.S, bS, cudaMemcpyDeviceToHost)); dst += bS;
                CK(cudaMemcpy(dst, l.raw, bR, cudaMemcpyDeviceToHost)); dst += bR;
                CK(cudaMemcpy(dst, l.qkv, bQ, cudaMemcpyDeviceToHost)); dst += bQ;
            }
        }
        s.kv.resize(kb);
        const uint8_t* kv_src = E.kv_elastic ? (kv_top - kb) : (const uint8_t*) E.kv;
        CK(cudaMemcpy(s.kv.data(), kv_src, kb, cudaMemcpyDeviceToHost));
        items.push_back(std::move(s));
    }
    void save(Engine& E, const std::vector<int>& seq) {
        const uint8_t* kv_top = E.pool + (size_t) E.slots * kRec;
        save_from(E, seq, E.pos, E.spos, nullptr, kv_top);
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
    int restore(Engine& E, int idx, std::vector<int>& seq, bool trim_pool = true, uint8_t* kv_top = nullptr) {
        HostSession& s = items[(size_t) idx];
        s.lru = ++tick;
        const auto a = Clock::now();
        E.kv_fit((long long) s.pos, trim_pool);
        CK(cudaStreamSynchronize(E.cp));
        const uint8_t* src = s.gdp.data();
        const size_t bS = Engine::kGdpS, bR = Engine::kGdpR, bQ = Engine::kGdpQ;
        for (auto& l : E.L) {
            if (!l.S) continue;
            CK(cudaMemcpy(l.S, src, bS, cudaMemcpyHostToDevice)); src += bS;
            CK(cudaMemcpy(l.raw, src, bR, cudaMemcpyHostToDevice)); src += bR;
            CK(cudaMemcpy(l.qkv, src, bQ, cudaMemcpyHostToDevice)); src += bQ;
        }
        uint8_t* top = kv_top ? kv_top : (E.pool + (size_t) E.slots * kRec);
        uint8_t* kv_dst = E.kv_elastic ? (top - s.kv.size()) : (uint8_t*) E.kv;
        CK(cudaMemcpy(kv_dst, s.kv.data(), s.kv.size(), cudaMemcpyHostToDevice));
        E.pos = s.pos; E.spos = s.spos;
        seq = s.ids;
        fprintf(stderr, "session: restored %d tokens from RAM in %.1f ms (%zu cached, %.0f MiB)\n",
                s.pos, ms_since(a), items.size(), total_bytes() / 1048576.0);
        return s.pos;
    }
};

/// Safe D2D copy that handles overlapping VRAM ranges cleanly with pure chunked D2D (0 host traffic for gap >= 4 KB,
/// bounded 16 MiB host staging otherwise — never allocates multi-GB host buffers!).
void safe_d2d(uint8_t* dst, const uint8_t* src, size_t n) {
    if (n == 0 || dst == src) return;
    if (dst + n <= src || src + n <= dst) {
        CK(cudaMemcpy(dst, src, n, cudaMemcpyDeviceToDevice));
        return;
    }
    if (dst < src) {
        const size_t gap = (size_t) (src - dst);
        if (gap >= 4096) {
            for (size_t off = 0; off < n; off += gap) {
                const size_t len = std::min(gap, n - off);
                CK(cudaMemcpy(dst + off, src + off, len, cudaMemcpyDeviceToDevice));
            }
            return;
        }
    } else {
        const size_t gap = (size_t) (dst - src);
        if (gap >= 4096) {
            for (size_t rem = n; rem > 0;) {
                const size_t len = std::min(gap, rem);
                rem -= len;
                CK(cudaMemcpy(dst + rem, src + rem, len, cudaMemcpyDeviceToDevice));
            }
            return;
        }
    }
    static constexpr size_t kChunk = 16u << 20;
    std::vector<uint8_t> tmp(std::min(n, kChunk));
    if (dst < src) {
        for (size_t off = 0; off < n; off += tmp.size()) {
            const size_t len = std::min(tmp.size(), n - off);
            CK(cudaMemcpy(tmp.data(), src + off, len, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(dst + off, tmp.data(), len, cudaMemcpyHostToDevice));
        }
    } else {
        for (size_t rem = n; rem > 0;) {
            const size_t len = std::min(tmp.size(), rem);
            rem -= len;
            CK(cudaMemcpy(tmp.data(), src + rem, len, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(dst + rem, tmp.data(), len, cudaMemcpyHostToDevice));
        }
    }
}
void gdp_from_live(Engine& E, uint8_t* dst_vram) {
    for (auto& l : E.L) {
        if (!l.S) continue;
        CK(cudaMemcpy(dst_vram, l.S, Engine::kGdpS, cudaMemcpyDeviceToDevice)); dst_vram += Engine::kGdpS;
        CK(cudaMemcpy(dst_vram, l.raw, Engine::kGdpR, cudaMemcpyDeviceToDevice)); dst_vram += Engine::kGdpR;
        CK(cudaMemcpy(dst_vram, l.qkv, Engine::kGdpQ, cudaMemcpyDeviceToDevice)); dst_vram += Engine::kGdpQ;
    }
}
void gdp_to_live(Engine& E, const uint8_t* src_vram) {
    for (auto& l : E.L) {
        if (!l.S) continue;
        CK(cudaMemcpy(l.S, src_vram, Engine::kGdpS, cudaMemcpyDeviceToDevice)); src_vram += Engine::kGdpS;
        CK(cudaMemcpy(l.raw, src_vram, Engine::kGdpR, cudaMemcpyDeviceToDevice)); src_vram += Engine::kGdpR;
        CK(cudaMemcpy(l.qkv, src_vram, Engine::kGdpQ, cudaMemcpyDeviceToDevice)); src_vram += Engine::kGdpQ;
    }
}
void gdp_live_to_host(Engine& E, std::vector<uint8_t>& out) {
    out.resize(SessionCache::gdp_bytes(E));
    uint8_t* dst = out.data();
    for (auto& l : E.L) {
        if (!l.S) continue;
        CK(cudaMemcpy(dst, l.S, Engine::kGdpS, cudaMemcpyDeviceToHost)); dst += Engine::kGdpS;
        CK(cudaMemcpy(dst, l.raw, Engine::kGdpR, cudaMemcpyDeviceToHost)); dst += Engine::kGdpR;
        CK(cudaMemcpy(dst, l.qkv, Engine::kGdpQ, cudaMemcpyDeviceToHost)); dst += Engine::kGdpQ;
    }
}
void gdp_host_to_live(Engine& E, const std::vector<uint8_t>& in) {
    const uint8_t* src = in.data();
    for (auto& l : E.L) {
        if (!l.S) continue;
        CK(cudaMemcpy(l.S, src, Engine::kGdpS, cudaMemcpyHostToDevice)); src += Engine::kGdpS;
        CK(cudaMemcpy(l.raw, src, Engine::kGdpR, cudaMemcpyHostToDevice)); src += Engine::kGdpR;
        CK(cudaMemcpy(l.qkv, src, Engine::kGdpQ, cudaMemcpyHostToDevice)); src += Engine::kGdpQ;
    }
}

/// Host-RAM GDP checkpoint captured at queued-peer LCP boundaries or periodic strides during prefill.
struct PrefixCkpt {
    std::vector<int> ids;           // key_ids[0..len)
    int len = 0, spos = 0;
    bool pinned_lcp = false;
    std::vector<uint8_t> gdp;
};
/// Single read-only shared prefix KV region pinned at the very top of the elastic VRAM pool:
/// [kv_pool_top - len * kv_tok, kv_pool_top), referenced by all matching active agents with zero KV duplication.
struct SharedPrefix {
    std::vector<int> ids;           // key_ids[0..len)
    int len = 0, spos = 0, refcnt = 0;
    uint8_t* kv_base = nullptr;     // kv_pool_top - kv_tok
    std::vector<uint8_t> gdp;
    void clear() { ids.clear(); gdp.clear(); len = spos = refcnt = 0; kv_base = nullptr; }
};

/// Zero-VRAM prompt/history n-gram lookup drafter (inspired by Strata ncx_spec2.inc).
/// Tracks the last 64k tokens with O(1) incremental sync and proposes up to kLookMax tokens whenever the
/// recent 3..6 tokens match an earlier span (code edits, JSON, tool calls, quotes). 100% lossless via exact verification.
struct SuffixDrafter {
    static constexpr int kOrder = 4, kLong = 6, kSlots = 4, kMaxIndex = 65536;
    static constexpr uint32_t kMask = 131071u;   // 131072 flat slots (50% max load, 0 per-node heap allocs)
    struct PosList {
        int pos[kSlots];
        uint8_t cnt = 0, head = 0;
        void push(int p) { pos[head] = p; head = (uint8_t) ((head + 1) & (kSlots - 1)); if (cnt < kSlots) ++cnt; }
    };
    struct Entry {
        uint64_t key = 0;   // 0 = empty (keys are forced non-zero)
        PosList pl;
    };
    struct FlatTable {
        std::vector<Entry> t;
        void reset() {
            if (t.size() != kMask + 1) t.assign(kMask + 1, Entry{});
            else memset(t.data(), 0, t.size() * sizeof(Entry));
        }
        void insert(uint64_t k, int p) {
            k |= 1ull;
            uint32_t idx = (uint32_t) k & kMask;
            for (int probe = 0; probe < 8; ++probe) {
                Entry& e = t[(idx + (uint32_t) probe) & kMask];
                if (e.key == 0 || e.key == k) { e.key = k; e.pl.push(p); return; }
            }
            Entry& e = t[idx];
            e.key = k; e.pl = PosList{}; e.pl.push(p);
        }
        const PosList* find(uint64_t k) const {
            if (t.empty()) return nullptr;
            k |= 1ull;
            uint32_t idx = (uint32_t) k & kMask;
            for (int probe = 0; probe < 8; ++probe) {
                const Entry& e = t[(idx + (uint32_t) probe) & kMask];
                if (e.key == 0) return nullptr;
                if (e.key == k) return &e.pl;
            }
            return nullptr;
        }
    };
    FlatTable idx4, idx6;
    size_t synced = 0;
    size_t prev_len = 0;
    uint64_t prev_tail_hash = 0;
    int cur = -1;      // live cursor in `h`: next predicted index if valid
    int streak = 0;    // consecutive 100%-accepted LOOK batches (escalates T=8 -> T=16 on verified copy streaks)

    static uint64_t mix(uint64_t x) {
        x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull; x ^= x >> 33;
        return x;
    }
    static uint64_t hash_n(const int* p, int n) {
        uint64_t h = 0x9E3779B97F4A7C15ull;
        for (int i = 0; i < n; ++i) h = mix(h ^ (uint32_t) p[i]) + (uint64_t) i;
        return h;
    }
    void init(const std::vector<int>& h, int keep = 0) {
        cur = -1; streak = 0;
        // Cross-turn incremental reuse: if this turn extends the exact prefix already indexed, sync only the new tokens!
        if (keep >= 8 && (size_t) keep == prev_len && prev_len <= h.size()
            && hash_n(h.data() + keep - 8, 8) == prev_tail_hash && !idx4.t.empty()
            && h.size() - synced <= (size_t) kMaxIndex) {
            sync(h);
            return;
        }
        idx4.reset(); idx6.reset();
        const size_t n = h.size();
        const size_t start = n > (size_t) kMaxIndex ? n - (size_t) kMaxIndex : 0;
        synced = start;
        sync(h);
    }
    void remember(const std::vector<int>& h) {
        prev_len = h.size();
        prev_tail_hash = prev_len >= 8 ? hash_n(h.data() + prev_len - 8, 8) : 0;
    }
    void sync(const std::vector<int>& h) {
        for (; synced + 1 < h.size(); ++synced) {
            if (synced + 1 >= (size_t) kOrder) idx4.insert(hash_n(h.data() + synced + 1 - kOrder, kOrder), (int) synced);
            if (synced + 1 >= (size_t) kLong)  idx6.insert(hash_n(h.data() + synced + 1 - kLong,  kLong ), (int) synced);
        }
    }
    /// Proposes 3 (T=4), 7 (T=8), or 15 (T=16 on verified live-cursor streak) continuation tokens matching a >=4-gram suffix.
    int propose(const std::vector<int>& h, int max_k, int* out) {
        sync(h);
        const int sz = (int) h.size();
        if (sz < kOrder + 1 || max_k < 3) return 0;
        // Fast path: live cursor riding a verified match -> escalate to 15 (T=16) after a full T=8 accept, else 7 (T=8) or 3 (T=4)
        if (cur >= kOrder && cur < sz - 1 && h[(size_t) (cur - 1)] == h.back()) {
            const int avail = std::min(max_k, sz - 1 - cur);
            const int take = (streak >= 1 && avail >= 15) ? 15 : (avail >= 7 ? 7 : (avail >= 3 ? 3 : 0));
            if (take > 0) {
                for (int i = 0; i < take; ++i) out[i] = h[(size_t) (cur + i)];
                return take;
            }
        }
        cur = -1; streak = 0;
        int best_end = -1, best_mlen = 0;
        auto scan = [&](const FlatTable& tbl, int ord) {
            if (sz < ord + 1) return;
            const PosList* pl = tbl.find(hash_n(h.data() + sz - ord, ord));
            if (!pl) return;
            for (int s = 0; s < pl->cnt; ++s) {
                const int end = pl->pos[(pl->head + kSlots - 1 - s) & (kSlots - 1)];
                if (end >= sz - 2 || end < ord - 1) continue;
                int ml = 0;
                while (ml < 32 && end - ml >= 0 && sz - 1 - ml >= 0 && h[(size_t) (end - ml)] == h[(size_t) (sz - 1 - ml)]) ++ml;
                if (ml >= ord && (ml > best_mlen || (ml == best_mlen && end > best_end))) {
                    best_mlen = ml; best_end = end;
                }
            }
        };
        scan(idx6, kLong);
        if (best_mlen < kLong) scan(idx4, kOrder);
        if (best_end < 0 || best_mlen < kOrder) return 0;
        const int avail = std::min(max_k, sz - 1 - (best_end + 1));
        const int take = (best_mlen >= kLong && avail >= 7) ? 7 : (avail >= 3 ? 3 : 0);
        if (take == 0) return 0;
        cur = best_end + 1;
        for (int i = 0; i < take; ++i) out[i] = h[(size_t) (cur + i)];
        return take;
    }
    void advance(int accepted) {
        if (cur >= 0) cur += accepted;
    }
};

struct ActiveReq {
    int rid = 0, max_new = 0;
    Sampling sp;
    std::mt19937_64 rng;
    std::vector<int> ids;           // full token history (prompt + emitted so far)
    int pos = 0, spos = 0, cap = 0; // pos: total tokens (shared + private); cap: reserved PRIVATE KV tokens in VRAM
    uint8_t* kv_top = nullptr;      // top byte pointer of PRIVATE KV region in pool (grows downward)
    uint8_t* gdp_base = nullptr;    // nullptr for slot 0 (live l.S/raw/qkv), else in pool
    uint8_t* bottom = nullptr;      // lowest byte used by this slot in pool
    uint8_t* sh_base = nullptr;     // optional shared read-only prefix KV base (pos 0..sh_len-1)
    int sh_len = 0;                 // shared prefix token count (0 = none)
    bool prefilling = false;        // true while slot 0 is running chunked prefill interleaved with decode
    int pf_idx = 0, pf_target_lcp = 0;
    std::vector<int> pf_ids, pf_key_ids, pf_img_at;
    std::vector<float> pf_img_rows;
    Clock::time_point t_pf0;
    int nx = -1, d = -1, d2 = -1, d3 = -1;
    std::vector<std::pair<int, double>> qd, qd2, qd3;
    float d2_ema = 0.5f, d3_ema = 0.45f;
    int d2_skip = 0, d3_skip = 0;
    bool look_init = false;
    bool mtp_valid = true;
    int produced = 0, prompt_len = 0, keep = 0, n_dr = 0, n_ac = 0;
    double prompt_ms = 0.0;
    Clock::time_point t_gen0;
    const char* fin = "length";
};

/// FNV-1a 30-bit synthetic tag in [0x40000000, 0x7FFFFFFF] for an [IMG] embedding row so prefix/session caching
/// reuses identical images across turns without ever confusing two different images at the same token position.
int img_row_tag(const float* row) {
    uint32_t h = 2166136261u;
    const uint8_t* p = (const uint8_t*) row;
    for (size_t i = 0; i < (size_t) kDim * 4; i += 4) {
        h ^= p[i]; h *= 16777619u;
        h ^= p[i + 1]; h *= 16777619u;
        h ^= p[i + 2]; h *= 16777619u;
        h ^= p[i + 3]; h *= 16777619u;
    }
    return (int) (0x40000000u | (h & 0x3fffffffu));
}

bool parse_gen_args(std::istringstream& ss, int& max_new, Sampling& sp, std::vector<int>& ids, std::string& emb_path) {
    std::string w;
    if (!(ss >> max_new)) return false;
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
        else if (k == "emb") emb_path = v;
    }
    return true;
}

int serve(Engine& E, int win) {
    constexpr int kEos = 2;
    Lines in;
    in.start();
    E.cpu->awake(false);
    printf("READY %d %d %d %.0f\n", E.ctx, E.slots, E.n_moe * kExperts, (double) E.slots * kRec / 1048576.0);   // context, expert slots in VRAM, experts, their MiB
    fflush(stdout);
    const bool use_mtp = env_int("NC_MTP", 1) != 0;
    const int max_batch = E.kv_elastic ? std::max(1, std::min(Engine::kMaxBatch, env_int("NC_MAX_BATCH", 8))) : 1;
    const size_t gdp_aligned = (SessionCache::gdp_bytes(E) + 255) & ~(size_t) 255;
    uint8_t* const kv_pool_top = E.pool + (size_t) E.slots * kRec;
    const size_t pool_limit_bytes = (size_t) std::max(0, E.slots - env_int("NC_KV_KEEP_SLOTS", 64)) * kRec;
    static const bool spec = env_int("NC_SPEC", 1) != 0;
    static const int mtail = env_int("NC_MTP_TAIL", 4096);
    std::vector<int> seq;       // the conversation: E.pos of its tokens are in the engine
    Snap sn;
    SessionCache scache;
    scache.init();
    std::vector<PrefixCkpt> pfx_ckpts;
    const int prefill_chunk = env_int("NC_PREFILL_CHUNK", 512);
    const int prefill_decode_steps = std::max(1, env_int("NC_PREFILL_DECODE_STEPS", 8));
    const int pfx_max_ckpts = std::max(0, env_int("NC_PFX_CKPTS", 6));
    const int pfx_stride = std::max(256, env_int("NC_PFX_STRIDE", 1024));
    const bool use_spfx = E.kv_elastic && E.kv8 && env_int("NC_SHARED_PREFIX", 1) != 0;
    std::string line;
    while (in.next(line)) {
        if (line == "QUIT") break;
        if (line.rfind("BGEN ", 0) == 0) {
            // Continuous-batching scheduler: handles 1..max_batch concurrent BGEN requests seamlessly,
            // with Phase 2 chunked prefill interleaved with active decode and Phase 3 shared read-only prefix KV.
            std::vector<ActiveReq> active;
            std::deque<std::string> deferred;
            SharedPrefix spfx;
            deferred.push_back(std::move(line));
            E.cpu->awake(true);

            auto align_cap = [](int n) { return ((n + 511) / 512) * 512; };
            auto align_down_256 = [](uint8_t* p) -> uint8_t* { return (uint8_t*) ((uintptr_t) p & ~(uintptr_t) 255); };
            auto spfx_bytes = [&]() -> size_t { return spfx.refcnt > 0 ? (size_t) spfx.len * (size_t) E.kv_tok : 0; };
            auto slot_pool_top = [&]() -> uint8_t* { return kv_pool_top - spfx_bytes(); };
            auto sync_kv_top = [&]() {
                if (active.empty() || spfx.refcnt == 0 || active[0].sh_len > 0) E.set_kv_top(kv_pool_top);
                else E.set_kv_top(slot_pool_top());
            };
            auto save_pfx_ckpt = [&](const std::vector<int>& key_ids, int len, bool is_lcp) {
                if (!use_spfx || pfx_max_ckpts <= 0 || len < 256 || spfx.refcnt > 0 || (int) key_ids.size() < len) return;
                for (auto& c : pfx_ckpts) {
                    if (c.len == len && std::equal(c.ids.begin(), c.ids.end(), key_ids.begin())) {
                        if (is_lcp) c.pinned_lcp = true;
                        return;
                    }
                }
                while ((int) pfx_ckpts.size() >= pfx_max_ckpts) {
                    auto it = std::find_if(pfx_ckpts.begin(), pfx_ckpts.end(), [](const PrefixCkpt& c) { return !c.pinned_lcp; });
                    if (it == pfx_ckpts.end()) it = pfx_ckpts.begin();
                    pfx_ckpts.erase(it);
                }
                PrefixCkpt ck;
                ck.ids.assign(key_ids.begin(), key_ids.begin() + len);
                ck.len = len;
                ck.spos = E.spos;
                ck.pinned_lcp = is_lcp;
                gdp_live_to_host(E, ck.gdp);
                pfx_ckpts.push_back(std::move(ck));
            };

            auto pool_bytes_needed = [&](const std::vector<int>& caps, int override_spfx_len = -1) -> size_t {
                size_t tot = override_spfx_len >= 0 ? (size_t) override_spfx_len * (size_t) E.kv_tok : spfx_bytes();
                for (size_t i = 0; i < caps.size(); ++i) {
                    tot += (size_t) caps[i] * (size_t) E.kv_tok;
                    if (i > 0) tot = ((tot + 255) & ~(size_t) 255) + gdp_aligned;
                }
                return tot;
            };

            auto repack_slots = [&](const std::vector<int>& new_caps) {
                const size_t B = active.size();
                if (B == 0) {
                    E.set_kv_top(kv_pool_top);
                    E.pool_fit_bytes(0, true);
                    return;
                }
                // Compute new layout downward from slot_pool_top() (below pinned spfx if active)
                std::vector<uint8_t*> n_kv_top(B), n_gdp(B, nullptr), n_bot(B);
                uint8_t* cur = slot_pool_top();
                for (size_t i = 0; i < B; ++i) {
                    n_kv_top[i] = cur;
                    cur -= (size_t) new_caps[i] * (size_t) E.kv_tok;
                    if (i > 0) {
                        cur = align_down_256(cur - gdp_aligned);
                        n_gdp[i] = cur;
                    }
                    n_bot[i] = cur;
                }
                E.pool_fit_bytes((size_t) (kv_pool_top - n_bot.back()), false);
                CK(cudaStreamSynchronize(E.cp));
                // Move slots: verify strict global non-overlap against every unmoved slot before in-place D2D;
                // otherwise fall back to 100%-safe host staging.
                bool simple_down = true, simple_up = true;
                for (size_t i = 0; i < B; ++i) {
                    if (n_bot[i] > active[i].bottom) simple_down = false;
                    if (n_kv_top[i] < active[i].kv_top) simple_up = false;
                    for (size_t j = 0; j < i; ++j)
                        if (n_kv_top[i] > active[j].bottom) simple_down = false;
                    for (size_t j = i + 1; j < B; ++j)
                        if (n_bot[i] < active[j].kv_top) simple_up = false;
                }
                auto move_one = [&](size_t i) {
                    const size_t kb = (size_t) std::max(0, active[i].pos - active[i].sh_len) * (size_t) E.kv_tok;
                    if (n_kv_top[i] != active[i].kv_top && kb > 0)
                        safe_d2d(n_kv_top[i] - kb, active[i].kv_top - kb, kb);
                    if (i > 0 && n_gdp[i] != active[i].gdp_base && active[i].gdp_base)
                        safe_d2d(n_gdp[i], active[i].gdp_base, gdp_aligned);
                    active[i].cap = new_caps[i];
                    active[i].kv_top = n_kv_top[i];
                    active[i].gdp_base = n_gdp[i];
                    active[i].bottom = n_bot[i];
                };
                if (simple_down) {
                    for (size_t i = B; i-- > 0;) move_one(i);
                } else if (simple_up) {
                    for (size_t i = 0; i < B; ++i) move_one(i);
                } else {
                    // Mixed direction: stage slots to host RAM temporarily (rare)
                    std::vector<std::vector<uint8_t>> hkv(B), hgdp(B);
                    for (size_t i = 0; i < B; ++i) {
                        const size_t kb = (size_t) std::max(0, active[i].pos - active[i].sh_len) * (size_t) E.kv_tok;
                        if (i > 0 || n_kv_top[0] != active[0].kv_top) {
                            hkv[i].resize(kb);
                            if (kb) CK(cudaMemcpy(hkv[i].data(), active[i].kv_top - kb, kb, cudaMemcpyDeviceToHost));
                        }
                        if (i > 0) {
                            hgdp[i].resize(gdp_aligned);
                            if (active[i].gdp_base) CK(cudaMemcpy(hgdp[i].data(), active[i].gdp_base, gdp_aligned, cudaMemcpyDeviceToHost));
                        }
                    }
                    for (size_t i = 0; i < B; ++i) {
                        const bool moved0 = (i == 0 && n_kv_top[0] != active[0].kv_top);
                        active[i].cap = new_caps[i];
                        active[i].kv_top = n_kv_top[i];
                        active[i].gdp_base = n_gdp[i];
                        active[i].bottom = n_bot[i];
                        if (i > 0 || moved0) {
                            const size_t kb = hkv[i].size();
                            if (kb) CK(cudaMemcpy(active[i].kv_top - kb, hkv[i].data(), kb, cudaMemcpyHostToDevice));
                        }
                        if (i > 0) CK(cudaMemcpy(active[i].gdp_base, hgdp[i].data(), gdp_aligned, cudaMemcpyHostToDevice));
                    }
                }
                sync_kv_top();
                E.pool_fit_bytes((size_t) (kv_pool_top - active.back().bottom), true);
            };

            auto finish_slot = [&](size_t idx) {
                ActiveReq r = std::move(active[idx]);
                const double gen_ms = ms_since(r.t_gen0);
                if (r.prefilling && r.ids.empty() && !r.pf_key_ids.empty()) {
                    const size_t n_ok = std::min<size_t>((size_t) std::max(0, r.pos), r.pf_key_ids.size());
                    r.ids.assign(r.pf_key_ids.begin(), r.pf_key_ids.begin() + (ptrdiff_t) n_ok);
                }
                printf("BDONE %d %d %d %.1f %.1f %s %d %d %d\n", r.rid, r.produced, r.prompt_len, r.prompt_ms, gen_ms, r.fin, r.keep, r.n_dr, r.n_ac);
                fflush(stdout);
                fprintf(stderr, "request[%d]: %d prompt tokens (%d reused) in %.0f ms, %d written in %.0f ms (%.1f tok/s), %s; drafts %d accepted %d (%.0f %%)\n",
                        r.rid, r.prompt_len, r.keep, r.prompt_ms, r.produced, gen_ms, r.produced / std::max(1e-3, gen_ms) * 1e3, r.fin, r.n_dr, r.n_ac, 100.0 * r.n_ac / std::max(1, r.n_dr));
                if (active.size() == 1) {
                    if (r.sh_len > 0) {
                        --spfx.refcnt;
                        if (spfx.refcnt == 0) {
                            // Keep spfx as a PrefixCkpt while its KV remains live at kv_pool_top (0ms reuse for wave 2!)
                            if (use_spfx && pfx_max_ckpts > 0 && spfx.len >= 256 && !spfx.gdp.empty()) {
                                pfx_ckpts.clear();
                                pfx_ckpts.push_back(PrefixCkpt{std::move(spfx.ids), spfx.len, spfx.spos, true, std::move(spfx.gdp)});
                            }
                            spfx.clear();
                        }
                    }
                    E.set_kv_top(kv_pool_top);
                    // Last active slot: keep it live in VRAM (E.pos/seq) for 0ms next-turn reuse AND save in scache
                    // (when r.sh_len > 0, spfx + r's private suffix are already physically contiguous at kv_pool_top!)
                    E.pos = r.pos; E.spos = r.spos; seq = r.ids;
                    scache.save(E, seq);
                    active.clear();
                    return;
                }
                static const bool batch_save = env_int("NC_BATCH_SAVE", 0) != 0;
                if (batch_save && r.sh_len == 0) scache.save_from(E, r.ids, r.pos, r.spos, r.gdp_base, r.kv_top);
                if (r.sh_len > 0) {
                    --spfx.refcnt;
                    if (spfx.refcnt == 0) spfx.clear();
                }
                if (idx == 0) {
                    pfx_ckpts.clear();
                    // Promote the bottom-most slot into slot 0 (zero sliding of middle slots when it fits!)
                    ActiveReq prom = std::move(active.back());
                    active.pop_back();
                    uint8_t* const top0 = slot_pool_top();
                    const int priv_pos = std::max(0, prom.pos - prom.sh_len);
                    const size_t kb = (size_t) priv_pos * (size_t) E.kv_tok;
                    const int hr0 = std::min(2048, std::max(128, prom.max_new - prom.produced + 64));
                    const int need_cap0 = std::min(E.ctx - prom.sh_len, align_cap(priv_pos + hr0));
                    if (active.size() == 1) {
                        gdp_to_live(E, prom.gdp_base);
                        if (kb) safe_d2d(top0 - kb, prom.kv_top - kb, kb);
                        prom.gdp_base = nullptr;
                        prom.kv_top = top0;
                        prom.cap = std::max(prom.cap, need_cap0);
                        prom.bottom = top0 - (size_t) prom.cap * (size_t) E.kv_tok;
                        active[0] = std::move(prom);
                    } else {
                        const int avail0 = (int) ((top0 - active[1].kv_top) / (size_t) E.kv_tok);
                        if (need_cap0 > avail0) {
                            std::vector<uint8_t> hkv(kb);
                            if (kb) CK(cudaMemcpy(hkv.data(), prom.kv_top - kb, kb, cudaMemcpyDeviceToHost));
                            gdp_to_live(E, prom.gdp_base);
                            const int saved_pos = prom.pos;
                            active[0] = std::move(prom);
                            active[0].gdp_base = nullptr;
                            active[0].kv_top = top0;
                            active[0].cap = avail0;
                            active[0].bottom = active[1].kv_top;
                            active[0].pos = active[0].sh_len;
                            std::vector<int> caps;
                            caps.push_back(need_cap0);
                            for (size_t i = 1; i < active.size(); ++i) caps.push_back(active[i].cap);
                            repack_slots(caps);
                            if (kb) CK(cudaMemcpy(active[0].kv_top - kb, hkv.data(), kb, cudaMemcpyHostToDevice));
                            active[0].pos = saved_pos;
                        } else {
                            gdp_to_live(E, prom.gdp_base);
                            if (kb) safe_d2d(top0 - kb, prom.kv_top - kb, kb);
                            prom.gdp_base = nullptr;
                            prom.kv_top = top0;
                            prom.cap = avail0;
                            prom.bottom = active[1].kv_top;
                            active[0] = std::move(prom);
                        }
                    }
                    E.pos = active[0].pos; E.spos = active[0].spos; seq = active[0].ids;
                    sync_kv_top();
                    E.pool_fit_bytes((size_t) (kv_pool_top - active.back().bottom), true);
                } else {
                    active.erase(active.begin() + (ptrdiff_t) idx);
                    std::vector<int> caps;
                    for (auto& a : active) caps.push_back(a.cap);
                    repack_slots(caps);
                }
            };

            auto emit_first_token = [&](size_t slot_idx) {
                ActiveReq& a0 = active[slot_idx];
                bool done_now = false;
                if (a0.nx == kEos) { a0.fin = "stop"; done_now = true; }
                else {
                    printf("BT %d %d\n", a0.rid, a0.nx); fflush(stdout);
                    ++a0.produced; a0.ids.push_back(a0.nx);
                    if (a0.produced >= a0.max_new) { a0.fin = "length"; done_now = true; }
                    else if (in.take_bstop(a0.rid)) { a0.fin = "stop"; done_now = true; }
                }
                if (done_now) finish_slot(slot_idx);
            };

            auto try_admit = [&](const std::string& cmd) -> bool {
                std::istringstream ss(cmd.substr(5));
                int rid = 0, max_new = 0;
                if (!(ss >> rid)) return true;
                Sampling sp;
                std::vector<int> ids;
                std::string emb_path;
                parse_gen_args(ss, max_new, sp, ids, emb_path);
                if (ids.empty() || (int) ids.size() + 2 >= E.ctx) {
                    printf("BERR %d the prompt (%zu tokens) does not fit the context (%d)\n", rid, ids.size(), E.ctx);
                    fflush(stdout);
                    return true;
                }
                const auto t0 = Clock::now();
                std::vector<float> img_rows; std::vector<int> img_at;
                std::vector<int> key_ids = ids;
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
                    int ri = 0;
                    for (size_t i = 0; i < ids.size(); ++i) if (ids[i] == 10 && ri < n_img) {
                        img_at[i] = ri;
                        key_ids[i] = img_row_tag(img_rows.data() + (size_t) ri * kDim);
                        ++ri;
                    }
                    fprintf(stderr, "images: %d [IMG] rows from %s\n", ri, emb_path.c_str());
                }
                auto starts_with_k = [&](const std::vector<int>& a, int n) {
                    return n > 0 && (int) a.size() >= n && (int) key_ids.size() > n && std::equal(a.begin(), a.begin() + n, key_ids.begin());
                };

                // Phase 3: check active SharedPrefix OR promotable PrefixCkpt on active[0] BEFORE mutating VRAM layout!
                bool hit_spfx = false;
                int promote_ck = -1;
                int match_sh_len = 0;
                if (!active.empty() && use_spfx) {
                    if (spfx.refcnt > 0 && starts_with_k(spfx.ids, spfx.len)) {
                        hit_spfx = true;
                        match_sh_len = spfx.len;
                    } else if (spfx.refcnt == 0 && active.size() == 1 && !active[0].prefilling && !pfx_ckpts.empty()) {
                        for (int ci = 0; ci < (int) pfx_ckpts.size(); ++ci) {
                            const auto& ck = pfx_ckpts[(size_t) ci];
                            if (ck.len > match_sh_len && ck.len <= active[0].pos && (int) active[0].ids.size() >= ck.len
                                && std::equal(ck.ids.begin(), ck.ids.end(), active[0].ids.begin())
                                && starts_with_k(ck.ids, ck.len)) {
                                promote_ck = ci;
                                match_sh_len = ck.len;
                            }
                        }
                    }
                }

                const int headroom = std::min(4096, std::max(128, max_new + 64));
                const int priv_prompt = (int) ids.size() - match_sh_len;
                const int new_cap0 = std::min(E.ctx - match_sh_len, align_cap(priv_prompt + headroom));
                int eff_cap0 = new_cap0;

                if (!active.empty()) {
                    const int old0_sh = promote_ck >= 0 ? match_sh_len : active[0].sh_len;
                    const int old0_priv = std::max(0, active[0].pos - old0_sh);
                    const int old0_hr = std::min(2048, std::max(128, active[0].max_new - active[0].produced + 64));
                    const int old0_cap = std::min(E.ctx - old0_sh,
                        promote_ck >= 0 ? align_cap(old0_priv + old0_hr) : std::max(active[0].cap, align_cap(old0_priv + old0_hr)));
                    eff_cap0 = active.size() == 1 ? new_cap0 : std::max(new_cap0, active[0].cap);
                    std::vector<int> want_caps;
                    want_caps.push_back(eff_cap0);
                    for (size_t i = 1; i < active.size(); ++i) want_caps.push_back(active[i].cap);
                    want_caps.push_back(old0_cap);
                    const int ov_spfx = promote_ck >= 0 ? match_sh_len : -1;
                    if (pool_bytes_needed(want_caps, ov_spfx) > pool_limit_bytes) return false;   // defer cleanly!

                    if (promote_ck >= 0) {
                        // Promote [0..L) at kv_pool_top into read-only SharedPrefix IN-PLACE (zero KV copy of prefix!)
                        const PrefixCkpt& ck = pfx_ckpts[(size_t) promote_ck];
                        spfx.ids = ck.ids;
                        spfx.len = ck.len;
                        spfx.spos = ck.spos;
                        spfx.gdp = ck.gdp;
                        spfx.kv_base = kv_pool_top - (size_t) E.kv_tok;
                        spfx.refcnt = 2;   // active[0] + new request r
                        uint8_t* const top0 = slot_pool_top();
                        active[0].sh_base = spfx.kv_base;
                        active[0].sh_len = spfx.len;
                        active[0].kv_top = top0;
                        uint8_t* const new_top = top0 - (size_t) eff_cap0 * (size_t) E.kv_tok;
                        uint8_t* const new_kv_bot = new_top - (size_t) old0_cap * (size_t) E.kv_tok;
                        uint8_t* const new_gdp = align_down_256(new_kv_bot - gdp_aligned);
                        E.pool_fit_bytes((size_t) (kv_pool_top - new_gdp), false);
                        CK(cudaStreamSynchronize(E.cp));
                        gdp_from_live(E, new_gdp);
                        const size_t kb0 = (size_t) old0_priv * (size_t) E.kv_tok;
                        if (kb0) safe_d2d(new_top - kb0, top0 - kb0, kb0);
                        ActiveReq moved = std::move(active[0]);
                        moved.cap = old0_cap;
                        moved.kv_top = new_top;
                        moved.gdp_base = new_gdp;
                        moved.bottom = new_gdp;
                        moved.d = -1; moved.qd.clear(); moved.d2 = -1; moved.qd2.clear(); moved.d3 = -1; moved.qd3.clear();
                        active.push_back(std::move(moved));
                    } else {
                        if (hit_spfx) ++spfx.refcnt;
                        uint8_t* const top0 = slot_pool_top();
                        if (new_cap0 > active[0].cap && active.size() > 1) {
                            std::vector<int> caps;
                            caps.push_back(new_cap0);
                            for (size_t i = 1; i < active.size(); ++i) caps.push_back(active[i].cap);
                            repack_slots(caps);
                        }
                        uint8_t* const new_top = active.size() == 1 ? (top0 - (size_t) eff_cap0 * (size_t) E.kv_tok) : active.back().bottom;
                        uint8_t* const new_kv_bot = new_top - (size_t) old0_cap * (size_t) E.kv_tok;
                        uint8_t* const new_gdp = align_down_256(new_kv_bot - gdp_aligned);
                        E.pool_fit_bytes((size_t) (kv_pool_top - new_gdp), false);
                        CK(cudaStreamSynchronize(E.cp));
                        gdp_from_live(E, new_gdp);
                        const size_t kb0 = (size_t) old0_priv * (size_t) E.kv_tok;
                        if (kb0) safe_d2d(new_top - kb0, active[0].kv_top - kb0, kb0);
                        ActiveReq moved = std::move(active[0]);
                        moved.cap = old0_cap;
                        moved.kv_top = new_top;
                        moved.gdp_base = new_gdp;
                        moved.bottom = new_gdp;
                        moved.d = -1; moved.qd.clear(); moved.d2 = -1; moved.qd2.clear(); moved.d3 = -1; moved.qd3.clear();
                        active.push_back(std::move(moved));
                    }
                    // Slot 0 is now free for the new request
                    E.pos = 0; E.spos = 0; seq.clear(); sn.ok = false;
                }

                const bool solo = active.empty();
                uint8_t* const top0 = slot_pool_top();
                ActiveReq r;
                r.rid = rid; r.max_new = max_new; r.sp = sp; r.prompt_len = (int) ids.size();
                r.rng.seed(sp.has_seed ? sp.seed : std::random_device{}() * 0x9e3779b97f4a7c15ull ^ (uint64_t) Clock::now().time_since_epoch().count());
                r.cap = eff_cap0;
                r.kv_top = top0;
                r.gdp_base = nullptr;
                r.bottom = top0 - (size_t) r.cap * (size_t) E.kv_tok;
                if (hit_spfx || promote_ck >= 0) {
                    r.sh_base = spfx.kv_base;
                    r.sh_len = spfx.len;
                }

                // Ensure E.set_kv_top matches slot 0 (kv_pool_top if sharing spfx or no spfx, else top0 below spfx)
                E.set_kv_top((r.sh_len > 0 || spfx.refcnt == 0) ? kv_pool_top : top0);
                E.lthr = sp.temp > 0.f ? sp.temp * std::log(std::max(sp.min_p, 1e-4f)) : 0.f;

                int keep = 0;
                if (hit_spfx || promote_ck >= 0) {
                    const auto a = Clock::now();
                    gdp_host_to_live(E, spfx.gdp);
                    E.pos = spfx.len;
                    E.spos = spfx.spos;
                    keep = spfx.len;
                    fprintf(stderr, "shared prefix: request[%d] reused %d tokens (%s, refcnt=%d) in %.1f ms\n",
                            rid, keep, promote_ck >= 0 ? "promoted" : "hit", spfx.refcnt, ms_since(a));
                } else if (solo && starts_with_k(seq, E.pos)) {
                    keep = E.pos;
                } else if (solo && sn.ok && starts_with_k(sn.ids, sn.pos)) {
                    snap_restore(E, sn); keep = sn.pos;
                    pfx_ckpts.erase(std::remove_if(pfx_ckpts.begin(), pfx_ckpts.end(), [&](const PrefixCkpt& c) { return c.len > keep; }), pfx_ckpts.end());
                } else {
                    // Bonus: sequential solo request sharing a PrefixCkpt with the live KV still at kv_pool_top!
                    int solo_ck = -1, solo_ck_len = 0;
                    if (solo && use_spfx && spfx.refcnt == 0 && !pfx_ckpts.empty()) {
                        for (int ci = 0; ci < (int) pfx_ckpts.size(); ++ci) {
                            const auto& ck = pfx_ckpts[(size_t) ci];
                            if (ck.len > solo_ck_len && ck.len <= E.pos && (int) seq.size() >= ck.len
                                && std::equal(ck.ids.begin(), ck.ids.end(), seq.begin())
                                && starts_with_k(ck.ids, ck.len)) {
                                solo_ck = ci;
                                solo_ck_len = ck.len;
                            }
                        }
                    }
                    if (solo_ck >= 0) {
                        const auto a = Clock::now();
                        const PrefixCkpt& ck = pfx_ckpts[(size_t) solo_ck];
                        gdp_host_to_live(E, ck.gdp);
                        E.pos = ck.len; E.spos = ck.spos;
                        keep = ck.len;
                        pfx_ckpts.erase(std::remove_if(pfx_ckpts.begin(), pfx_ckpts.end(), [&](const PrefixCkpt& c) { return c.len > keep; }), pfx_ckpts.end());
                        fprintf(stderr, "prefix ckpt: request[%d] reused %d tokens in %.1f ms\n", rid, keep, ms_since(a));
                    } else {
                        const int hit = scache.find_best(key_ids);
                        if (hit >= 0) scache.items[(size_t) hit].lru = ++scache.tick;
                        if (solo) scache.save(E, seq);
                        if (hit >= 0) {
                            const int hit2 = scache.find_best(key_ids);
                            if (hit2 >= 0) {
                                keep = scache.restore(E, hit2, seq, solo, r.kv_top);
                                if (spfx.refcnt == 0) pfx_ckpts.clear();
                            } else {
                                E.reset();
                                if (spfx.refcnt == 0) pfx_ckpts.clear();
                            }
                        } else {
                            E.reset();
                            if (spfx.refcnt == 0) pfx_ckpts.clear();
                        }
                    }
                }
                if (solo) E.kv_fit((long long) ids.size(), true);
                seq = key_ids;

                // Phase 2: Chunked Prefill when other agents are actively decoding and remaining prompt > prefill_chunk!
                if (!solo && prefill_chunk > 0 && (int) ids.size() - keep > prefill_chunk) {
                    r.prefilling = true;
                    r.pf_idx = keep;
                    r.pos = keep;
                    r.spos = E.spos;
                    r.keep = keep;
                    r.mtp_valid = false;
                    r.pf_ids = std::move(ids);
                    r.pf_key_ids = std::move(key_ids);
                    r.pf_img_rows = std::move(img_rows);
                    r.pf_img_at = std::move(img_at);
                    r.t_pf0 = t0;
                    r.t_gen0 = t0;
                    active[0] = std::move(r);
                    return true;
                }

                // Synchronous prefill (solo request, or short suffix <= prefill_chunk such as a SharedPrefix hit!)
                if (!img_at.empty()) { E.img_at = img_at.data(); E.img_at_n = (int64_t) img_at.size(); E.img_emb = img_rows.data(); }
                auto draft_for = [&](ActiveReq& rq, int t) -> int {
                    rq.qd.clear();
                    if (!spec || rq.sp.temp <= 0.f) return E.best_of(t);
                    rq.qd = dist_of(E.HCd, t - E.head_off, rq.sp);
                    if (rq.qd.empty()) { const int b = E.best_of(t); rq.qd.push_back({b, 1.0}); return b; }
                    return draw(rq.qd, rq.rng);
                };
                bool retry_snapped = false;
                int target_lcp = (solo && use_spfx && spfx.refcnt == 0) ? in.peek_bgen_lcp(ids, deferred) : 0;
                int next_periodic = ((keep / pfx_stride) + 1) * pfx_stride;
                for (size_t i = (size_t) keep; i < ids.size();) {
                    if (solo && use_spfx && spfx.refcnt == 0 && target_lcp == 0) {
                        const int l = in.peek_bgen_lcp(ids, deferred);
                        if (l > (int) i) target_lcp = l;
                    }
                    int T = (int) std::min<size_t>((size_t) win, ids.size() - i);
                    // Land exactly on queued peer's LCP boundary to capture a 100%-exact SharedPrefix checkpoint!
                    if (target_lcp > (int) i && (int) i + T > target_lcp) T = target_lcp - (int) i;
                    // For long solo prompts (>= 1024 tokens), split the final token so `sn` captures ids[0..N-1)
                    if (solo && !retry_snapped && ids.size() >= 1024 && i + (size_t) T == ids.size() && T > 1) {
                        T -= 1;
                    }
                    const bool last = i + (size_t) T == ids.size();
                    E.nohead = !last; E.commit = true;
                    E.step(ids.data() + i, T);
                    E.commit = false;
                    if (last) r.nx = pick(E, T - 1, r.sp, r.rng);
                    if (use_mtp && solo) {
                        if (mtail > 0 && i + (size_t) T + (size_t) mtail < ids.size()) E.mtp_skip(T);
                        else {
                            int nt[kMaxT];
                            for (int t = 0; t < T; ++t) nt[t] = i + (size_t) t + 1 < ids.size() ? ids[i + (size_t) t + 1] : r.nx;
                            E.mtp_step(nt, T);
                            if (last) r.d = draft_for(r, T - 1);
                        }
                    }
                    E.nohead = false;
                    E.pos += T; i += (size_t) T;
                    if (solo && use_spfx && spfx.refcnt == 0 && !last) {
                        if (target_lcp > 0 && (int) i == target_lcp) {
                            save_pfx_ckpt(key_ids, (int) i, true);
                            target_lcp = 0;
                        } else if ((int) i >= next_periodic) {
                            save_pfx_ckpt(key_ids, (int) i, false);
                            next_periodic = ((int) i / pfx_stride + 1) * pfx_stride;
                        }
                    }
                    if (solo && !retry_snapped && ids.size() >= 1024 && i + 1 == ids.size()) {
                        std::vector<int> pre(key_ids.begin(), key_ids.begin() + (ptrdiff_t) i);
                        snap_take(E, sn, pre);
                        retry_snapped = true;
                    }
                    if (!last) { printf("BPP %d %zu %zu\n", rid, i, ids.size()); fflush(stdout); }
                }
                E.img_at = nullptr; E.img_at_n = 0; E.img_emb = nullptr;
                r.prompt_ms = ms_since(t0);
                r.keep = keep;
                r.mtp_valid = solo;
                r.pos = E.pos; r.spos = E.spos;
                r.ids = std::move(key_ids);
                if (solo && !retry_snapped) snap_take(E, sn, r.ids);
                r.t_gen0 = Clock::now();
                if (solo) active.push_back(std::move(r));
                else active[0] = std::move(r);
                emit_first_token(0);
                return true;
            };

            auto admit_pending = [&]() {
                while ((int) active.size() < max_batch) {
                    if (!active.empty() && active[0].prefilling) break;   // finish active chunked prefill before stealing slot 0
                    std::string next_cmd;
                    if (!deferred.empty()) {
                        next_cmd = std::move(deferred.front());
                        deferred.pop_front();
                    } else if (in.peek_is_bgen()) {
                        if (!in.try_next(next_cmd)) break;
                    } else {
                        break;
                    }
                    if (!try_admit(next_cmd)) {
                        deferred.push_front(std::move(next_cmd));
                        break;
                    }
                }
            };

            admit_pending();
            while (!active.empty()) {
                if (active[0].prefilling) {
                    // Phase 2: Chunked Prefill on slot 0 interleaved with batched decode on active[1..B-1]!
                    ActiveReq& a0 = active[0];
                    sync_kv_top();
                    E.pos = a0.pos; E.spos = a0.spos;
                    E.lthr = a0.sp.temp > 0.f ? a0.sp.temp * std::log(std::max(a0.sp.min_p, 1e-4f)) : 0.f;
                    const int chunk = std::min(win, prefill_chunk);
                    const int rem = (int) a0.pf_ids.size() - a0.pf_idx;
                    const int T = std::min(chunk, rem);
                    const bool last = (a0.pf_idx + T == (int) a0.pf_ids.size());
                    if (!a0.pf_img_at.empty()) {
                        E.img_at = a0.pf_img_at.data();
                        E.img_at_n = (int64_t) a0.pf_img_at.size();
                        E.img_emb = a0.pf_img_rows.data();
                    }
                    E.nohead = !last; E.commit = true;
                    E.step(a0.pf_ids.data() + a0.pf_idx, T);
                    E.commit = false; E.nohead = false;
                    E.img_at = nullptr; E.img_at_n = 0; E.img_emb = nullptr;
                    E.pos += T;
                    a0.pos = E.pos; a0.spos = E.spos; a0.pf_idx += T;
                    if (last) {
                        a0.nx = pick(E, T - 1, a0.sp, a0.rng);
                        a0.prompt_ms = ms_since(a0.t_pf0);
                        a0.ids = std::move(a0.pf_key_ids);
                        a0.pf_ids.clear(); a0.pf_img_rows.clear(); a0.pf_img_at.clear();
                        a0.prefilling = false;
                        a0.t_gen0 = Clock::now();
                        emit_first_token(0);
                        admit_pending();
                        continue;
                    }
                    printf("BPP %d %d %zu\n", a0.rid, a0.pf_idx, a0.pf_ids.size()); fflush(stdout);
                    if (in.take_bstop(a0.rid)) {
                        a0.fin = "stop";
                        a0.prompt_ms = ms_since(a0.t_pf0);
                        a0.t_gen0 = Clock::now();
                        finish_slot(0);
                        admit_pending();
                        continue;
                    }
                    // Interleave up to prefill_decode_steps batched decode steps on decoding agents active[1..B-1]!
                    for (int ds = 0; ds < prefill_decode_steps && active.size() > 1; ++ds) {
                        const int B_all = (int) active.size();
                        bool need_repack = false;
                        std::vector<int> caps(B_all);
                        caps[0] = active[0].cap;
                        for (int i = 1; i < B_all; ++i) {
                            caps[i] = active[(size_t) i].cap;
                            const int priv_i = active[(size_t) i].pos - active[(size_t) i].sh_len;
                            if (priv_i + 2 >= caps[i]) {
                                const int hr = std::min(4096, std::max(128, active[(size_t) i].max_new - active[(size_t) i].produced + 64));
                                caps[i] = std::min(E.ctx - active[(size_t) i].sh_len, align_cap(priv_i + hr));
                                need_repack = true;
                            }
                        }
                        if (need_repack) {
                            if (pool_bytes_needed(caps) <= pool_limit_bytes) {
                                repack_slots(caps);
                            } else {
                                bool evicted = false;
                                for (size_t i = active.size(); i-- > 1;) {
                                    if (active[i].pos - active[i].sh_len + 2 >= active[i].cap) {
                                        active[i].fin = "length";
                                        finish_slot(i);
                                        evicted = true;
                                    }
                                }
                                if (evicted) continue;
                            }
                        }
                        const int D = (int) active.size() - 1;
                        if (D <= 0) break;
                        Engine::BatchSlot bs[Engine::kMaxBatch];
                        int tok[Engine::kMaxBatch];
                        float min_lthr = 0.f;
                        for (int j = 0; j < D; ++j) {
                            auto& a = active[(size_t) (j + 1)];
                            a.mtp_valid = false; a.d = -1; a.qd.clear(); a.d2 = -1; a.qd2.clear(); a.d3 = -1; a.qd3.clear();
                            tok[j] = a.nx;
                            bs[j].pos = a.pos;
                            bs[j].spos = a.spos;
                            bs[j].kv_base = a.kv_top - (size_t) E.kv_tok;
                            bs[j].gdp_base = a.gdp_base;
                            bs[j].sh_base = a.sh_base;
                            bs[j].sh_len = a.sh_len;
                            const float lt = a.sp.temp > 0.f ? a.sp.temp * std::log(std::max(a.sp.min_p, 1e-4f)) : 0.f;
                            if (lt < min_lthr) min_lthr = lt;
                        }
                        E.lthr = min_lthr;
                        E.step_batch(tok, D, bs);
                        std::vector<size_t> done_idx;
                        for (int j = 0; j < D; ++j) {
                            auto& a = active[(size_t) (j + 1)];
                            a.pos += 1; a.spos = a.pos;
                            const int s0 = pick(E, j, a.sp, a.rng);
                            a.nx = s0;
                            if (s0 == kEos) { a.fin = "stop"; done_idx.push_back((size_t) (j + 1)); }
                            else {
                                printf("BT %d %d\n", a.rid, s0);
                                ++a.produced; a.ids.push_back(s0);
                                if (a.produced >= a.max_new || a.pos + 2 >= E.ctx) { a.fin = "length"; done_idx.push_back((size_t) (j + 1)); }
                                else if (in.take_bstop(a.rid)) { a.fin = "stop"; done_idx.push_back((size_t) (j + 1)); }
                            }
                        }
                        fflush(stdout);
                        for (size_t k = done_idx.size(); k-- > 0;) finish_slot(done_idx[k]);
                    }
                    continue;
                }
                if (active.size() == 1) {
                    // Exact fast B == 1 path with persistent SuffixDrafter (LOOK, 0 VRAM, up to 15 drafts) + adaptive MTP depth-1/2/3
                    static SuffixDrafter g_look;
                    static const int mtp_k = env_int("NC_MTP_K", 2);
                    static const float d2_thr = env_int("NC_D2_THR", 22) * 0.01f;
                    static const float d3_thr = env_int("NC_D3_THR", 28) * 0.01f;
                    static const int d_skip = env_int("NC_D_SKIP", 16);
                    static const bool use_look = env_int("NC_LOOK", 1) != 0;
                    static const int look_max = std::max(3, std::min(15, env_int("NC_LOOK_MAX", 15)));
                    ActiveReq& a = active[0];
                    const bool can_mtp = use_mtp && a.mtp_valid;
                    if (a.pos + 2 > E.ctx) { a.fin = "length"; finish_slot(0); admit_pending(); continue; }
                    if (a.pos - a.sh_len + 17 >= a.cap && a.cap < E.ctx - a.sh_len) {
                        const int hr = std::min(4096, std::max(128, a.max_new - a.produced + 64));
                        a.cap = std::min(E.ctx - a.sh_len, align_cap(a.pos - a.sh_len + hr));
                        a.bottom = a.kv_top - (size_t) a.cap * (size_t) E.kv_tok;
                    }
                    sync_kv_top();
                    E.pos = a.pos; E.spos = a.spos;
                    E.lthr = a.sp.temp > 0.f ? a.sp.temp * std::log(std::max(a.sp.min_p, 1e-4f)) : 0.f;

                    auto verify_one = [&](int row, int dr, const std::vector<std::pair<int, double>>& qv_dist, int& out_s, bool& out_acc) {
                        if (spec && a.sp.temp > 0.f && !qv_dist.empty()) {
                            auto p = dist_of(E.HC, row, a.sp);
                            if (p.empty()) p.push_back({E.best_of(row), 1.0});
                            double pd = 0, qv = 0;
                            for (auto& x : p) if (x.first == dr) pd = x.second;
                            for (auto& x : qv_dist) if (x.first == dr) qv = x.second;
                            const double u = std::uniform_real_distribution<double>(0.0, 1.0)(a.rng);
                            out_acc = qv > 0 && u * qv < pd;
                            if (out_acc) { out_s = dr; return; }
                            double tot = 0;
                            for (auto& x : p) {
                                double qx = 0;
                                for (auto& y : qv_dist) if (y.first == x.first) { qx = y.second; break; }
                                x.second = std::max(0.0, x.second - qx); tot += x.second;
                            }
                            if (tot <= 0) out_s = draw(dist_of(E.HC, row, a.sp).empty() ? p : dist_of(E.HC, row, a.sp), a.rng);
                            else { for (auto& x : p) x.second /= tot; out_s = draw(p, a.rng); }
                        } else {
                            out_s = pick(E, row, a.sp, a.rng);
                            out_acc = out_s == dr;
                        }
                    };
                    auto emit_b1 = [&](int tk_out) -> bool {
                        if (tk_out == kEos) { a.fin = "stop"; return false; }
                        printf("BT %d %d\n", a.rid, tk_out);
                        ++a.produced; a.ids.push_back(tk_out);
                        if (a.produced >= a.max_new) { a.fin = "length"; return false; }
                        if (in.take_bstop(a.rid)) { a.fin = "stop"; return false; }
                        return true;
                    };
                    auto draft_into = [&](int t, std::vector<std::pair<int, double>>& qout) -> int {
                        qout.clear();
                        if (!spec || a.sp.temp <= 0.f) return E.best_of(t);
                        qout = dist_of(E.HCd, t - E.head_off, a.sp);
                        if (qout.empty()) { const int b = E.best_of(t); qout.push_back({b, 1.0}); return b; }
                        return draw(qout, a.rng);
                    };
                    auto maybe_chain_drafts = [&](int from_row) {
                        a.d2 = -1; a.qd2.clear(); a.d3 = -1; a.qd3.clear();
                        if (!can_mtp || mtp_k < 2 || a.d < 0 || a.pos + 5 >= E.ctx || a.produced + 3 >= a.max_new) return;
                        if (a.d2_ema < d2_thr && ++a.d2_skip < d_skip) return;
                        a.d2_skip = 0;
                        E.mtp_chain(from_row, a.d);
                        a.d2 = draft_into(0, a.qd2);
                        if (mtp_k >= 3 && a.d2 >= 0 && a.produced + 4 < a.max_new) {
                            if (a.d3_ema >= d3_thr || ++a.d3_skip >= d_skip) {
                                a.d3_skip = 0;
                                E.pos += 1;
                                E.mtp_chain(0, a.d2);
                                E.pos -= 1;
                                a.d3 = draft_into(0, a.qd3);
                            }
                        }
                    };

                    // Try zero-VRAM SuffixDrafter (LOOK) first: if it finds >= 3 matching continuation tokens, verify up to 15 in one step!
                    int lbuf[16];
                    int lk = 0;
                    if (use_look) {
                        if (!a.look_init) { g_look.init(a.ids, a.keep); a.look_init = true; }
                        const int ctx_room = std::max(0, E.ctx - a.pos - 2);
                        const int room = std::min({look_max, ctx_room, std::max(0, a.max_new - a.produced - 1)});
                        if (room >= 3) lk = g_look.propose(a.ids, room, lbuf);
                    }
                    if (lk >= 3) {
                        int tk[16];
                        tk[0] = a.nx;
                        for (int i = 0; i < lk; ++i) tk[i + 1] = lbuf[i];
                        const int T = lk + 1;
                        E.step(tk, T);
                        int out_toks[16];
                        int n_out = 0;
                        int n_acc = 0;
                        std::vector<std::pair<int, double>> q1(1);
                        for (int r = 0; r < lk; ++r) {
                            int s_r = 0; bool ok = false;
                            q1[0] = {lbuf[r], 1.0};
                            verify_one(r, lbuf[r], q1, s_r, ok);
                            ++a.n_dr; a.n_ac += ok;
                            out_toks[n_out++] = s_r;
                            if (!ok) break;
                            ++n_acc;
                        }
                        if (n_acc == lk) out_toks[n_out++] = pick(E, lk, a.sp, a.rng);
                        g_look.advance(n_out);
                        if (n_acc < lk) { g_look.cur = -1; g_look.streak = 0; }
                        else if (lk >= 7) ++g_look.streak;
                        // Check if suffix cursor still has a continuation; if so, skip mtp_step (~0.01 ms kvzero), else prime MTP!
                        bool alive = true;
                        for (int i = 0; i < n_out && alive; ++i) alive = emit_b1(out_toks[i]);
                        fflush(stdout);
                        int next_lk = 0;
                        if (alive && use_look && a.max_new - a.produced > 3) {
                            int tmp_l[16];
                            next_lk = g_look.propose(a.ids, std::min(look_max, a.max_new - a.produced - 1), tmp_l);
                        }
                        if (can_mtp) {
                            if (next_lk >= 3 || !alive) {
                                E.mtp_skip(n_out);
                                a.d = -1; a.qd.clear(); a.d2 = -1; a.qd2.clear(); a.d3 = -1; a.qd3.clear();
                            } else {
                                E.mtp_step(out_toks, n_out);
                                a.d = draft_into(n_out - 1, a.qd);
                            }
                        }
                        E.pos += n_out; a.pos = E.pos; a.spos = E.spos; a.nx = out_toks[n_out - 1];
                        if (alive && can_mtp && next_lk < 3) maybe_chain_drafts(n_out - 1);
                        if (!alive) { g_look.sync(a.ids); g_look.remember(a.ids); finish_slot(0); }
                        admit_pending();
                        continue;
                    }

                    const int max_t = std::max(1, std::min(4, E.ctx - a.pos - 1));
                    const int T = std::min(max_t, can_mtp && a.d >= 0 ? (mtp_k >= 2 && a.d2 >= 0 ? (mtp_k >= 3 && a.d3 >= 0 ? 4 : 3) : 2) : 1);
                    const int tk[4] = {a.nx, a.d, a.d2, a.d3};
                    E.step(tk, T);
                    int s0 = 0; bool acc0 = false;
                    if (T >= 2) { verify_one(0, a.d, a.qd, s0, acc0); ++a.n_dr; a.n_ac += acc0; }
                    else s0 = pick(E, 0, a.sp, a.rng);
                    bool alive = true;
                    if (T >= 3 && acc0) {
                        int s1 = 0; bool acc1 = false;
                        verify_one(1, a.d2, a.qd2, s1, acc1);
                        ++a.n_dr; a.n_ac += acc1;
                        a.d2_ema = 0.85f * a.d2_ema + 0.15f * (acc1 ? 1.f : 0.f);
                        const int dd0 = a.d, dd1 = a.d2, dd2 = a.d3;
                        if (T == 4 && acc1) {
                            int s2 = 0; bool acc2 = false;
                            verify_one(2, dd2, a.qd3, s2, acc2);
                            ++a.n_dr; a.n_ac += acc2;
                            a.d3_ema = 0.85f * a.d3_ema + 0.15f * (acc2 ? 1.f : 0.f);
                            if (acc2) {
                                const int s3 = pick(E, 3, a.sp, a.rng), nt[4] = {dd0, dd1, dd2, s3};
                                E.mtp_step(nt, 4);
                                E.pos += 4; a.pos = E.pos; a.spos = E.spos; a.nx = s3; a.d = draft_into(3, a.qd);
                                alive = emit_b1(dd0) && emit_b1(dd1) && emit_b1(dd2) && emit_b1(s3);
                                if (alive) maybe_chain_drafts(3);
                            } else {
                                const int nt[3] = {dd0, dd1, s2};
                                E.mtp_step(nt, 3);
                                E.pos += 3; a.pos = E.pos; a.spos = E.spos; a.nx = s2; a.d = draft_into(2, a.qd);
                                alive = emit_b1(dd0) && emit_b1(dd1) && emit_b1(s2);
                                if (alive) maybe_chain_drafts(2);
                            }
                        } else if (acc1) {
                            const int s2 = pick(E, 2, a.sp, a.rng), nt[3] = {dd0, dd1, s2};
                            E.mtp_step(nt, 3);
                            E.pos += 3; a.pos = E.pos; a.spos = E.spos; a.nx = s2; a.d = draft_into(2, a.qd);
                            alive = emit_b1(dd0) && emit_b1(dd1) && emit_b1(s2);
                            if (alive) maybe_chain_drafts(2);
                        } else {
                            const int nt[2] = {dd0, s1};
                            E.mtp_step(nt, 2);
                            E.pos += 2; a.pos = E.pos; a.spos = E.spos; a.nx = s1; a.d = draft_into(1, a.qd);
                            alive = emit_b1(dd0) && emit_b1(s1);
                            if (alive) maybe_chain_drafts(1);
                        }
                    } else if (T >= 2 && acc0) {
                        const int s1 = pick(E, 1, a.sp, a.rng), dd = a.d, nt[2] = {a.d, s1};
                        E.mtp_step(nt, 2);
                        E.pos += 2; a.pos = E.pos; a.spos = E.spos; a.nx = s1; a.d = draft_into(1, a.qd);
                        alive = emit_b1(dd) && emit_b1(s1);
                        if (alive) maybe_chain_drafts(1);
                    } else {
                        if (can_mtp) { const int nt[1] = {s0}; E.mtp_step(nt, 1); a.d = draft_into(0, a.qd); }
                        E.pos += 1; a.pos = E.pos; a.spos = E.spos; a.nx = s0;
                        alive = emit_b1(s0);
                        if (alive) maybe_chain_drafts(0);
                    }
                    fflush(stdout);
                    if (!alive) { if (use_look) { g_look.sync(a.ids); g_look.remember(a.ids); } finish_slot(0); }
                    admit_pending();
                } else {
                    // True parallel batched decode (B = 2..max_batch): 1 token per active agent simultaneously!
                    const int B = (int) active.size();
                    // Check if any slot needs private KV cap growth before stepping
                    bool need_repack = false;
                    std::vector<int> caps(B);
                    for (int i = 0; i < B; ++i) {
                        caps[i] = active[(size_t) i].cap;
                        const int priv_i = active[(size_t) i].pos - active[(size_t) i].sh_len;
                        if (priv_i + 2 >= caps[i]) {
                            const int hr = std::min(4096, std::max(128, active[(size_t) i].max_new - active[(size_t) i].produced + 64));
                            caps[i] = std::min(E.ctx - active[(size_t) i].sh_len, align_cap(priv_i + hr));
                            need_repack = true;
                        }
                    }
                    if (need_repack) {
                        if (pool_bytes_needed(caps) <= pool_limit_bytes) {
                            repack_slots(caps);
                        } else {
                            // Never step a slot past its reserved KV cap: finish overflowing slot(s) cleanly first
                            bool evicted = false;
                            for (size_t i = active.size(); i-- > 0;) {
                                if (active[i].pos - active[i].sh_len + 2 >= active[i].cap) {
                                    active[i].fin = "length";
                                    finish_slot(i);
                                    evicted = true;
                                }
                            }
                            if (evicted) { admit_pending(); continue; }
                        }
                    }
                    Engine::BatchSlot bs[Engine::kMaxBatch];
                    int tok[Engine::kMaxBatch];
                    float min_lthr = 0.f;
                    for (int i = 0; i < B; ++i) {
                        auto& a = active[(size_t) i];
                        a.mtp_valid = false; a.d = -1; a.qd.clear(); a.d2 = -1; a.qd2.clear(); a.d3 = -1; a.qd3.clear();
                        tok[i] = a.nx;
                        bs[i].pos = a.pos;
                        bs[i].spos = a.spos;
                        bs[i].kv_base = a.kv_top - (size_t) E.kv_tok;
                        bs[i].gdp_base = a.gdp_base;
                        bs[i].sh_base = a.sh_base;
                        bs[i].sh_len = a.sh_len;
                        const float lt = a.sp.temp > 0.f ? a.sp.temp * std::log(std::max(a.sp.min_p, 1e-4f)) : 0.f;
                        if (lt < min_lthr) min_lthr = lt;
                    }
                    E.lthr = min_lthr;
                    E.step_batch(tok, B, bs);
                    std::vector<size_t> done_idx;
                    for (int i = 0; i < B; ++i) {
                        auto& a = active[(size_t) i];
                        a.pos += 1; a.spos = a.pos;
                        const int s0 = pick(E, i, a.sp, a.rng);
                        a.nx = s0;
                        if (s0 == kEos) { a.fin = "stop"; done_idx.push_back((size_t) i); }
                        else {
                            printf("BT %d %d\n", a.rid, s0);
                            ++a.produced; a.ids.push_back(s0);
                            if (a.produced >= a.max_new || a.pos + 2 >= E.ctx) { a.fin = "length"; done_idx.push_back((size_t) i); }
                            else if (in.take_bstop(a.rid)) { a.fin = "stop"; done_idx.push_back((size_t) i); }
                        }
                    }
                    fflush(stdout);
                    // Remove finished slots from highest index down to lowest
                    for (size_t k = done_idx.size(); k-- > 0;) finish_slot(done_idx[k]);
                    admit_pending();
                }
            }
            E.cpu->awake(false);
            continue;
        }
        if (line.rfind("GEN ", 0) != 0) { printf("ERR unknown command\n"); fflush(stdout); continue; }
        pfx_ckpts.clear();
        E.set_kv_top(kv_pool_top);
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
