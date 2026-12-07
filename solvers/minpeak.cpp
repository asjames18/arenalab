// minpeak_v2.cpp — Zero-Dependency C++20 Exact & Anytime Minimum-Peak-Memory DAG Scheduler (v2)
// Exact semantics match facebookresearch/MODel_opt (ICML 2023) Simulator.Simulate.
//
// v2 Upgrades over v1:
//  1. O(deg([L..R])) exact incremental span evaluation with timestamped scratch arrays
//     and O(1) prefix/suffix max bounds (eliminates O(N+M) per-move simulation).
//  2. Cached live-tensor index per (schedule_version, t_star).
//  3. Local-edge-remapped Windowed Rollout LNS (zero O(M) copies, L1-resident).
//  4. Exact Windowed Branch-and-Bound (W <= 22) with Zobrist cut memoization & safe-firing.
//  5. Multi-tensor cone shifts + Simulated Annealing / stagnation-restart plateau escape.
//  6. Ablation CLI (--mode full|greedy|beam|cone|window|exact).
//
// Compile: g++ -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -march=native minpeak_v2.cpp -o minpeak_v2

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

using i64 = int64_t;
using u64 = uint64_t;

struct Edge {
    int src = -1;
    i64 size = 0;
    std::vector<int> sinks;
};

struct Graph {
    int n = 0;
    int m = 0;
    std::vector<Edge> edges;
    std::vector<std::vector<int>> out_edges;
    std::vector<std::vector<int>> in_edges;
    std::vector<std::vector<int>> adj;
    std::vector<std::vector<int>> radj;
    std::vector<int> indeg;
    std::vector<i64> out_size;
    std::vector<i64> in_size;
    std::vector<i64> node_lb;
    i64 global_lb = 0;

    void finalize() {
        out_edges.assign(n, {});
        in_edges.assign(n, {});
        adj.assign(n, {});
        radj.assign(n, {});
        indeg.assign(n, 0);
        out_size.assign(n, 0);
        in_size.assign(n, 0);
        node_lb.assign(n, 0);

        for (int e = 0; e < m; ++e) {
            int u = edges[e].src;
            auto& snks = edges[e].sinks;
            std::sort(snks.begin(), snks.end());
            snks.erase(std::unique(snks.begin(), snks.end()), snks.end());
            out_edges[u].push_back(e);
            if (edges[e].size > 0) out_size[u] += edges[e].size;
            for (int v : snks) {
                in_edges[v].push_back(e);
                if (edges[e].size > 0) in_size[v] += edges[e].size;
                adj[u].push_back(v);
                radj[v].push_back(u);
            }
        }
        global_lb = 0;
        for (int u = 0; u < n; ++u) {
            std::sort(adj[u].begin(), adj[u].end());
            adj[u].erase(std::unique(adj[u].begin(), adj[u].end()), adj[u].end());
            std::sort(radj[u].begin(), radj[u].end());
            radj[u].erase(std::unique(radj[u].begin(), radj[u].end()), radj[u].end());
            indeg[u] = (int)radj[u].size();
            node_lb[u] = in_size[u] + out_size[u];
            if (node_lb[u] > global_lb) global_lb = node_lb[u];
        }
    }
};

struct EvalResult {
    i64 peak = std::numeric_limits<i64>::max();
    int peak_count = 0;
    i64 area_above_90 = 0;
    int first_peak_t = -1;
    std::vector<int> peak_steps;
};

static inline bool is_better(const EvalResult& a, const EvalResult& b) {
    if (a.peak != b.peak) return a.peak < b.peak;
    if (a.peak_count != b.peak_count) return a.peak_count < b.peak_count;
    return a.area_above_90 < b.area_above_90;
}

EvalResult evaluate_schedule(const Graph& g, const std::vector<int>& order, bool record_peaks = false) {
    EvalResult res;
    if ((int)order.size() != g.n) return res;
    std::vector<int> rem_sinks(g.m, 0);
    std::vector<i64> mem_trace(g.n, 0);
    i64 mem = 0;
    i64 peak = 0;

    for (int t = 0; t < g.n; ++t) {
        int u = order[t];
        for (int e : g.out_edges[u]) {
            i64 sz = g.edges[e].size;
            if (sz > 0) {
                rem_sinks[e] = (int)g.edges[e].sinks.size();
                mem += sz;
            }
        }
        mem_trace[t] = mem;
        if (mem > peak) peak = mem;
        for (int e : g.in_edges[u]) {
            i64 sz = g.edges[e].size;
            if (sz == 0) continue;
            rem_sinks[e]--;
            if (rem_sinks[e] == 0) mem -= sz;
        }
    }

    res.peak = peak;
    res.peak_count = 0;
    res.area_above_90 = 0;
    i64 thresh = (peak * 9) / 10;
    res.first_peak_t = -1;
    for (int t = 0; t < g.n; ++t) {
        if (mem_trace[t] == peak) {
            res.peak_count++;
            if (res.first_peak_t < 0) res.first_peak_t = t;
            if (record_peaks) res.peak_steps.push_back(t);
        }
        if (mem_trace[t] > thresh) {
            res.area_above_90 += (mem_trace[t] - thresh);
        }
    }
    return res;
}

bool verify_topo(const Graph& g, const std::vector<int>& order) {
    if ((int)order.size() != g.n) return false;
    std::vector<int> pos(g.n, -1);
    for (int i = 0; i < g.n; ++i) {
        int u = order[i];
        if (u < 0 || u >= g.n || pos[u] != -1) return false;
        pos[u] = i;
    }
    for (int e = 0; e < g.m; ++e) {
        int u = g.edges[e].src;
        for (int v : g.edges[e].sinks) {
            if (pos[u] >= pos[v]) return false;
        }
    }
    return true;
}

// ---------- Baselines ----------

std::vector<int> sched_input_topo(const Graph& g) {
    std::vector<int> deg = g.indeg;
    std::priority_queue<int, std::vector<int>, std::greater<int>> pq;
    for (int u = 0; u < g.n; ++u) if (deg[u] == 0) pq.push(u);
    std::vector<int> order;
    order.reserve(g.n);
    while (!pq.empty()) {
        int u = pq.top(); pq.pop();
        order.push_back(u);
        for (int v : g.adj[u]) if (--deg[v] == 0) pq.push(v);
    }
    return order;
}

std::vector<int> sched_bfs(const Graph& g) {
    std::vector<int> deg = g.indeg;
    std::queue<int> q;
    for (int u = 0; u < g.n; ++u) if (deg[u] == 0) q.push(u);
    std::vector<int> order;
    order.reserve(g.n);
    while (!q.empty()) {
        int u = q.front(); q.pop();
        order.push_back(u);
        for (int v : g.adj[u]) if (--deg[v] == 0) q.push(v);
    }
    return order;
}

std::vector<int> sched_dfs(const Graph& g) {
    std::vector<int> deg = g.indeg;
    std::vector<int> st;
    for (int u = g.n - 1; u >= 0; --u) if (deg[u] == 0) st.push_back(u);
    std::vector<int> order;
    order.reserve(g.n);
    while (!st.empty()) {
        int u = st.back(); st.pop_back();
        order.push_back(u);
        for (int i = (int)g.adj[u].size() - 1; i >= 0; --i) {
            int v = g.adj[u][i];
            if (--deg[v] == 0) st.push_back(v);
        }
    }
    return order;
}

std::vector<int> sched_greedy(const Graph& g, int mode, uint64_t seed = 0) {
    std::vector<int> deg = g.indeg;
    std::vector<int> rem_sinks(g.m, 0);
    std::vector<int> ready;
    ready.reserve(g.n);
    for (int u = 0; u < g.n; ++u) if (deg[u] == 0) ready.push_back(u);

    std::mt19937_64 rng(seed);
    std::vector<int> order;
    order.reserve(g.n);

    while (!ready.empty()) {
        int best_idx = 0;
        i64 best_k1 = std::numeric_limits<i64>::max();
        i64 best_k2 = std::numeric_limits<i64>::max();
        uint64_t best_tie = std::numeric_limits<uint64_t>::max();

        for (int i = 0; i < (int)ready.size(); ++i) {
            int u = ready[i];
            i64 freed = 0;
            for (int e : g.in_edges[u]) {
                if (g.edges[e].size > 0 && rem_sinks[e] == 1) freed += g.edges[e].size;
            }
            i64 out = g.out_size[u];
            i64 delta = out - freed;
            i64 k1 = 0, k2 = 0;
            if (mode == 0) {
                k1 = out;
                k2 = delta;
            } else if (mode == 1) {
                k1 = delta;
                k2 = out;
            } else if (mode == 2) {
                k1 = -freed;
                k2 = out;
            } else {
                i64 jitter = (i64)(rng() % (uint64_t)(std::max<i64>(1, std::abs(delta) / 4 + 1)));
                k1 = delta + jitter;
                k2 = out;
            }
            uint64_t tie = (mode == 3) ? rng() : (uint64_t)u;
            if (k1 < best_k1 || (k1 == best_k1 && (k2 < best_k2 || (k2 == best_k2 && tie < best_tie)))) {
                best_k1 = k1;
                best_k2 = k2;
                best_tie = tie;
                best_idx = i;
            }
        }

        int u = ready[best_idx];
        ready[best_idx] = ready.back();
        ready.pop_back();
        order.push_back(u);

        for (int e : g.out_edges[u]) {
            if (g.edges[e].size > 0) rem_sinks[e] = (int)g.edges[e].sinks.size();
        }
        for (int e : g.in_edges[u]) {
            if (g.edges[e].size > 0) rem_sinks[e]--;
        }
        for (int v : g.adj[u]) {
            if (--deg[v] == 0) ready.push_back(v);
        }
    }
    return order;
}

// ---------- Zobrist-Deduplicated Beam Search ----------

struct BeamState {
    u64 h1 = 0, h2 = 0;
    i64 cur_mem = 0;
    i64 cur_peak = 0;
    i64 score = 0;
    std::vector<int> rem_deg;
    std::vector<int> rem_sinks;
    std::vector<int> ready;
};

struct U64PairHash {
    size_t operator()(const std::pair<u64, u64>& p) const noexcept {
        return (size_t)(p.first ^ (p.second * 0x9e3779b97f4a7c15ULL));
    }
};

std::vector<int> sched_beam(const Graph& g, int beam_width, double time_budget_s,
                            const std::vector<u64>& z1, const std::vector<u64>& z2) {
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::vector<std::pair<int, int>>> backptr(g.n);

    BeamState init;
    init.rem_deg = g.indeg;
    init.rem_sinks.assign(g.m, 0);
    for (int u = 0; u < g.n; ++u) if (init.rem_deg[u] == 0) init.ready.push_back(u);

    std::vector<BeamState> beam;
    beam.push_back(std::move(init));

    for (int step = 0; step < g.n; ++step) {
        if ((step & 31) == 0) {
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (elapsed > time_budget_s) {
                beam.resize(1);
                beam_width = 1;
            }
        }

        struct Cand {
            u64 h1, h2;
            i64 peak;
            i64 mem;
            i64 score;
            int parent;
            int u;
        };
        std::vector<Cand> cands;
        cands.reserve(beam.size() * 8);

        for (int bi = 0; bi < (int)beam.size(); ++bi) {
            const auto& st = beam[bi];
            int zero_out_u = -1;
            i64 best_zero_freed = -1;
            for (int u : st.ready) {
                if (g.out_size[u] == 0) {
                    i64 freed = 0;
                    for (int e : g.in_edges[u]) {
                        if (g.edges[e].size > 0 && st.rem_sinks[e] == 1) freed += g.edges[e].size;
                    }
                    if (freed > best_zero_freed) {
                        best_zero_freed = freed;
                        zero_out_u = u;
                    }
                }
            }
            if (zero_out_u != -1) {
                int u = zero_out_u;
                i64 new_mem = st.cur_mem - best_zero_freed;
                cands.push_back({st.h1 ^ z1[u], st.h2 ^ z2[u], st.cur_peak, new_mem, new_mem, bi, u});
                continue;
            }

            int rsz = (int)st.ready.size();
            if (rsz <= 12) {
                for (int u : st.ready) {
                    i64 freed = 0;
                    i64 partial_bonus = 0;
                    for (int e : g.in_edges[u]) {
                        i64 sz = g.edges[e].size;
                        if (sz > 0) {
                            if (st.rem_sinks[e] == 1) freed += sz;
                            else if (st.rem_sinks[e] == 2) partial_bonus += sz / 4;
                        }
                    }
                    i64 trans_mem = st.cur_mem + g.out_size[u];
                    i64 new_peak = std::max(st.cur_peak, trans_mem);
                    i64 new_mem = trans_mem - freed;
                    cands.push_back({st.h1 ^ z1[u], st.h2 ^ z2[u], new_peak, new_mem, new_mem - partial_bonus, bi, u});
                }
            } else {
                std::vector<std::pair<i64, int>> scored;
                scored.reserve(rsz);
                for (int u : st.ready) {
                    i64 freed = 0;
                    for (int e : g.in_edges[u]) {
                        if (g.edges[e].size > 0 && st.rem_sinks[e] == 1) freed += g.edges[e].size;
                    }
                    scored.push_back({g.out_size[u] - freed, u});
                }
                int take = std::min(rsz, 10);
                std::nth_element(scored.begin(), scored.begin() + take, scored.end());
                for (int k = 0; k < take; ++k) {
                    int u = scored[k].second;
                    i64 freed = 0;
                    for (int e : g.in_edges[u]) {
                        if (g.edges[e].size > 0 && st.rem_sinks[e] == 1) freed += g.edges[e].size;
                    }
                    i64 trans_mem = st.cur_mem + g.out_size[u];
                    i64 new_peak = std::max(st.cur_peak, trans_mem);
                    i64 new_mem = trans_mem - freed;
                    cands.push_back({st.h1 ^ z1[u], st.h2 ^ z2[u], new_peak, new_mem, new_mem, bi, u});
                }
            }
        }

        std::unordered_map<std::pair<u64, u64>, int, U64PairHash> dedup;
        dedup.reserve(cands.size() * 2);
        std::vector<Cand> uniq;
        uniq.reserve(cands.size());
        for (const auto& c : cands) {
            auto key = std::make_pair(c.h1, c.h2);
            auto it = dedup.find(key);
            if (it == dedup.end()) {
                dedup[key] = (int)uniq.size();
                uniq.push_back(c);
            } else {
                auto& prev = uniq[it->second];
                if (c.peak < prev.peak || (c.peak == prev.peak && (c.mem < prev.mem || (c.mem == prev.mem && c.score < prev.score)))) {
                    prev = c;
                }
            }
        }

        int keep = std::min((int)uniq.size(), beam_width);
        std::nth_element(uniq.begin(), uniq.begin() + keep, uniq.end(), [](const Cand& a, const Cand& b) {
            if (a.peak != b.peak) return a.peak < b.peak;
            if (a.score != b.score) return a.score < b.score;
            return a.mem < b.mem;
        });
        uniq.resize(keep);
        std::sort(uniq.begin(), uniq.end(), [](const Cand& a, const Cand& b) {
            if (a.peak != b.peak) return a.peak < b.peak;
            if (a.score != b.score) return a.score < b.score;
            return a.mem < b.mem;
        });

        std::vector<BeamState> next_beam;
        next_beam.reserve(keep);
        backptr[step].resize(keep);

        for (int k = 0; k < keep; ++k) {
            const auto& c = uniq[k];
            BeamState ns = beam[c.parent];
            int u = c.u;
            ns.h1 = c.h1;
            ns.h2 = c.h2;
            ns.cur_peak = c.peak;
            ns.cur_mem = c.mem;
            ns.score = c.score;
            for (int i = 0; i < (int)ns.ready.size(); ++i) {
                if (ns.ready[i] == u) {
                    ns.ready[i] = ns.ready.back();
                    ns.ready.pop_back();
                    break;
                }
            }
            for (int e : g.out_edges[u]) {
                if (g.edges[e].size > 0) ns.rem_sinks[e] = (int)g.edges[e].sinks.size();
            }
            for (int e : g.in_edges[u]) {
                if (g.edges[e].size > 0) ns.rem_sinks[e]--;
            }
            for (int v : g.adj[u]) {
                if (--ns.rem_deg[v] == 0) ns.ready.push_back(v);
            }
            backptr[step][k] = {c.parent, u};
            next_beam.push_back(std::move(ns));
        }
        beam = std::move(next_beam);
    }

    std::vector<int> order(g.n, -1);
    int idx = 0;
    for (int step = g.n - 1; step >= 0; --step) {
        order[step] = backptr[step][idx].second;
        idx = backptr[step][idx].first;
    }
    return order;
}

// ---------- Exact Branch-and-Bound with Zobrist Cut Transposition Table ----------

struct ExactSolver {
    const Graph& g;
    const std::vector<u64>& z1;
    const std::vector<u64>& z2;
    i64 best_peak;
    std::vector<int> best_order;
    std::vector<int> cur_order;
    std::vector<int> rem_deg;
    std::vector<int> rem_sinks;
    std::vector<int> ready;

    struct TTEntry {
        u64 h1 = 0;
        u64 h2 = 0;
        i64 peak = 0;
        uint8_t used = 0;
    };
    std::vector<TTEntry> tt;
    size_t tt_mask = 0;

    u64 nodes_visited = 0;
    u64 node_limit = 2000000;
    std::chrono::steady_clock::time_point deadline;
    bool timed_out = false;
    bool proven_optimal = false;

    ExactSolver(const Graph& graph, const std::vector<u64>& z1_, const std::vector<u64>& z2_,
                i64 init_ub, const std::vector<int>& init_order, size_t tt_bits = 20)
        : g(graph), z1(z1_), z2(z2_), best_peak(init_ub), best_order(init_order) {
        cur_order.reserve(g.n);
        rem_deg = g.indeg;
        rem_sinks.assign(g.m, 0);
        for (int u = 0; u < g.n; ++u) if (rem_deg[u] == 0) ready.push_back(u);
        size_t sz = 1ULL << tt_bits;
        tt.resize(sz);
        tt_mask = sz - 1;
    }

    bool tt_prune_or_store(u64 h1, u64 h2, i64 cur_peak) {
        size_t idx = (size_t)h1 & tt_mask;
        for (int probe = 0; probe < 8; ++probe) {
            auto& e = tt[(idx + probe) & tt_mask];
            if (!e.used) {
                e.used = 1;
                e.h1 = h1;
                e.h2 = h2;
                e.peak = cur_peak;
                return false;
            }
            if (e.h1 == h1 && e.h2 == h2) {
                if (cur_peak >= e.peak) return true;
                e.peak = cur_peak;
                return false;
            }
        }
        auto& e = tt[idx];
        e.used = 1;
        e.h1 = h1;
        e.h2 = h2;
        e.peak = cur_peak;
        return false;
    }

    void dfs(int depth, u64 h1, u64 h2, i64 cur_mem, i64 cur_peak) {
        if (timed_out) return;
        if (cur_peak >= best_peak) return;
        if (best_peak <= g.global_lb) return;

        if (depth == g.n) {
            best_peak = cur_peak;
            best_order = cur_order;
            return;
        }

        if ((++nodes_visited & 4095) == 0) {
            if (nodes_visited >= node_limit || std::chrono::steady_clock::now() >= deadline) {
                timed_out = true;
                return;
            }
        }

        if (tt_prune_or_store(h1, h2, cur_peak)) return;

        int forced_u = -1;
        int forced_pos = -1;
        for (int i = 0; i < (int)ready.size(); ++i) {
            if (g.out_size[ready[i]] == 0) {
                forced_u = ready[i];
                forced_pos = i;
                break;
            }
        }

        auto do_branch = [&](int u, int rpos) {
            ready[rpos] = ready.back();
            ready.pop_back();
            cur_order.push_back(u);

            i64 next_mem = cur_mem + g.out_size[u];
            i64 next_peak = std::max(cur_peak, next_mem);

            for (int e : g.out_edges[u]) {
                if (g.edges[e].size > 0) rem_sinks[e] = (int)g.edges[e].sinks.size();
            }
            for (int e : g.in_edges[u]) {
                i64 sz = g.edges[e].size;
                if (sz > 0) {
                    rem_sinks[e]--;
                    if (rem_sinks[e] == 0) next_mem -= sz;
                }
            }

            int added = 0;
            for (int v : g.adj[u]) {
                if (--rem_deg[v] == 0) {
                    ready.push_back(v);
                    added++;
                }
            }

            if (next_peak < best_peak) {
                dfs(depth + 1, h1 ^ z1[u], h2 ^ z2[u], next_mem, next_peak);
            }

            while (added--) ready.pop_back();
            for (int v : g.adj[u]) rem_deg[v]++;
            for (int e : g.in_edges[u]) {
                if (g.edges[e].size > 0) rem_sinks[e]++;
            }
            for (int e : g.out_edges[u]) {
                if (g.edges[e].size > 0) rem_sinks[e] = 0;
            }
            cur_order.pop_back();
            ready.push_back(u);
            std::swap(ready[rpos], ready.back());
        };

        if (forced_u != -1) {
            do_branch(forced_u, forced_pos);
            return;
        }

        i64 min_out = std::numeric_limits<i64>::max();
        for (int u : ready) {
            if (g.out_size[u] < min_out) min_out = g.out_size[u];
        }
        if (cur_mem + min_out >= best_peak) return;

        int rsz = (int)ready.size();
        std::vector<std::tuple<i64, i64, int>> order_cands;
        order_cands.reserve(rsz);
        for (int i = 0; i < rsz; ++i) {
            int u = ready[i];
            if (cur_mem + g.out_size[u] >= best_peak) continue;
            i64 freed = 0;
            for (int e : g.in_edges[u]) {
                if (g.edges[e].size > 0 && rem_sinks[e] == 1) freed += g.edges[e].size;
            }
            order_cands.emplace_back(g.out_size[u] - freed, g.out_size[u], u);
        }
        std::sort(order_cands.begin(), order_cands.end());

        for (const auto& [delta, out, u] : order_cands) {
            if (timed_out || best_peak <= g.global_lb) break;
            if (cur_mem + out >= best_peak) continue;
            int rpos = -1;
            for (int i = 0; i < (int)ready.size(); ++i) {
                if (ready[i] == u) { rpos = i; break; }
            }
            if (rpos >= 0) do_branch(u, rpos);
        }
    }

    void solve(double time_budget_s, u64 max_nodes = 4000000) {
        node_limit = max_nodes;
        deadline = std::chrono::steady_clock::now() +
                   std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                       std::chrono::duration<double>(time_budget_s));
        timed_out = false;
        if (best_peak > g.global_lb) {
            dfs(0, 0, 0, 0, 0);
        }
        proven_optimal = !timed_out;
    }
};

// ---------- v2 Incremental Schedule State & O(deg([L..R])) LNS Engine ----------

struct LiveT {
    int e;
    i64 size;
    int prod_pos;
    int last_sink_pos;
};

struct IncrementalEngine {
    const Graph& g;
    const std::vector<u64>& z1;
    const std::vector<u64>& z2;

    std::vector<int> order;
    std::vector<int> pos;
    std::vector<i64> mem_peak_t;
    std::vector<i64> mem_after_t;
    std::vector<i64> prefix_max;
    std::vector<i64> suffix_max;
    EvalResult cur_eval;
    u64 version = 0;

    // Best-ever tracking (for SA / escape moves)
    std::vector<int> best_order;
    EvalResult best_eval;

    // Timestamped scratch arrays (never zeroed O(N) or O(M) per move!)
    std::vector<int> edge_stamp;
    std::vector<int> edge_rs;
    int cur_edge_stamp = 1;

    std::vector<int> node_stamp;
    int cur_node_stamp = 1;

    std::vector<int> g2l_stamp;
    std::vector<int> g2l_val;
    int cur_g2l_stamp = 1;

    // Scratch buffers reused across moves
    std::vector<int> sub_buf;
    std::vector<i64> sub_peak_buf;
    std::vector<i64> sub_after_buf;
    std::vector<int> bfs_q;

    // Cached live tensors for (version, t_star)
    u64 live_cache_ver = std::numeric_limits<u64>::max();
    int live_cache_t = -1;
    std::vector<LiveT> live_cache;

    // Stats
    u64 cone_tries = 0, cone_accepts = 0;
    u64 win_rollout_tries = 0, win_rollout_accepts = 0;
    u64 win_exact_tries = 0, win_exact_accepts = 0;

    IncrementalEngine(const Graph& graph, const std::vector<u64>& z1_, const std::vector<u64>& z2_,
                      const std::vector<int>& init_order)
        : g(graph), z1(z1_), z2(z2_), order(init_order) {
        pos.resize(g.n);
        mem_peak_t.resize(g.n);
        mem_after_t.resize(g.n);
        prefix_max.resize(g.n);
        suffix_max.resize(g.n);
        edge_stamp.assign(g.m, 0);
        edge_rs.assign(g.m, 0);
        node_stamp.assign(g.n, 0);
        g2l_stamp.assign(g.n, 0);
        g2l_val.assign(g.n, -1);
        sub_buf.reserve(512);
        sub_peak_buf.reserve(512);
        sub_after_buf.reserve(512);
        bfs_q.reserve(512);
        rebuild_full();
        best_order = order;
        best_eval = cur_eval;
    }

    int next_edge_stamp() {
        if (++cur_edge_stamp == std::numeric_limits<int>::max()) {
            std::fill(edge_stamp.begin(), edge_stamp.end(), 0);
            cur_edge_stamp = 1;
        }
        return cur_edge_stamp;
    }
    int next_node_stamp() {
        if (++cur_node_stamp == std::numeric_limits<int>::max()) {
            std::fill(node_stamp.begin(), node_stamp.end(), 0);
            cur_node_stamp = 1;
        }
        return cur_node_stamp;
    }
    int next_g2l_stamp() {
        if (++cur_g2l_stamp == std::numeric_limits<int>::max()) {
            std::fill(g2l_stamp.begin(), g2l_stamp.end(), 0);
            cur_g2l_stamp = 1;
        }
        return cur_g2l_stamp;
    }

    void refresh_aggregates() {
        i64 p = 0;
        for (int t = 0; t < g.n; ++t) {
            if (mem_peak_t[t] > p) p = mem_peak_t[t];
            prefix_max[t] = p;
        }
        i64 s = 0;
        for (int t = g.n - 1; t >= 0; --t) {
            if (mem_peak_t[t] > s) s = mem_peak_t[t];
            suffix_max[t] = s;
        }
        cur_eval.peak = p;
        cur_eval.peak_count = 0;
        cur_eval.area_above_90 = 0;
        cur_eval.first_peak_t = -1;
        cur_eval.peak_steps.clear();
        i64 thresh = (p * 9) / 10;
        for (int t = 0; t < g.n; ++t) {
            if (mem_peak_t[t] == p) {
                cur_eval.peak_count++;
                if (cur_eval.first_peak_t < 0) cur_eval.first_peak_t = t;
                cur_eval.peak_steps.push_back(t);
            }
            if (mem_peak_t[t] > thresh) {
                cur_eval.area_above_90 += (mem_peak_t[t] - thresh);
            }
        }
        version++;
    }

    void rebuild_full() {
        for (int t = 0; t < g.n; ++t) pos[order[t]] = t;
        int st = next_edge_stamp();
        i64 mem = 0;
        for (int t = 0; t < g.n; ++t) {
            int u = order[t];
            for (int e : g.out_edges[u]) {
                i64 sz = g.edges[e].size;
                if (sz > 0) {
                    edge_stamp[e] = st;
                    edge_rs[e] = (int)g.edges[e].sinks.size();
                    mem += sz;
                }
            }
            mem_peak_t[t] = mem;
            for (int e : g.in_edges[u]) {
                i64 sz = g.edges[e].size;
                if (sz > 0) {
                    edge_rs[e]--;
                    if (edge_rs[e] == 0) mem -= sz;
                }
            }
            mem_after_t[t] = mem;
        }
        refresh_aggregates();
    }

    void reset_to_best() {
        order = best_order;
        rebuild_full();
    }

    // O(deg([L..R])) exact span evaluation of candidate sub-order sub[0..w-1] replacing order[L..R].
    // Returns false if span_peak > max_allowed_peak (early abort!).
    // Otherwise fills out_span_peak, out_span_peak_cnt (at new_global_peak), and sub_peak_buf / sub_after_buf.
    struct SpanEval {
        bool aborted = true;
        i64 new_peak = 0;
        int delta_peak_cnt = 0;
        i64 delta_area90 = 0;
    };

    SpanEval eval_span(int L, int R, const std::vector<int>& sub, i64 max_allowed_peak) {
        SpanEval se;
        int w = R - L + 1;
        i64 out_peak = 0;
        if (L > 0) out_peak = std::max(out_peak, prefix_max[L - 1]);
        if (R + 1 < g.n) out_peak = std::max(out_peak, suffix_max[R + 1]);
        if (out_peak > max_allowed_peak) return se;

        int st = next_edge_stamp();
        // Initialize rem_sinks for edges consumed inside [L..R] that were produced before L
        for (int i = 0; i < w; ++i) {
            int u = sub[i];
            for (int e : g.in_edges[u]) {
                if (g.edges[e].size > 0 && edge_stamp[e] != st) {
                    edge_stamp[e] = st;
                    if (pos[g.edges[e].src] < L) {
                        int cnt = 0;
                        for (int s : g.edges[e].sinks) {
                            if (pos[s] >= L) cnt++;
                        }
                        edge_rs[e] = cnt;
                    } else {
                        edge_rs[e] = 0;
                    }
                }
            }
        }

        sub_peak_buf.resize(w);
        sub_after_buf.resize(w);
        i64 mem = (L > 0) ? mem_after_t[L - 1] : 0;
        i64 span_peak = 0;

        for (int i = 0; i < w; ++i) {
            int u = sub[i];
            for (int e : g.out_edges[u]) {
                i64 sz = g.edges[e].size;
                if (sz > 0) {
                    edge_stamp[e] = st;
                    edge_rs[e] = (int)g.edges[e].sinks.size();
                    mem += sz;
                }
            }
            if (mem > max_allowed_peak) return se;
            sub_peak_buf[i] = mem;
            if (mem > span_peak) span_peak = mem;
            for (int e : g.in_edges[u]) {
                i64 sz = g.edges[e].size;
                if (sz > 0) {
                    edge_rs[e]--;
                    if (edge_rs[e] == 0) mem -= sz;
                }
            }
            sub_after_buf[i] = mem;
        }

        se.aborted = false;
        se.new_peak = std::max(out_peak, span_peak);

        if (se.new_peak == cur_eval.peak) {
            i64 thresh = (cur_eval.peak * 9) / 10;
            int old_pc = 0, new_pc = 0;
            i64 old_a = 0, new_a = 0;
            for (int i = 0; i < w; ++i) {
                i64 om = mem_peak_t[L + i];
                i64 nm = sub_peak_buf[i];
                if (om == cur_eval.peak) old_pc++;
                if (nm == cur_eval.peak) new_pc++;
                if (om > thresh) old_a += (om - thresh);
                if (nm > thresh) new_a += (nm - thresh);
            }
            se.delta_peak_cnt = new_pc - old_pc;
            se.delta_area90 = new_a - old_a;
        }
        return se;
    }

    void commit_span(int L, int R, const std::vector<int>& sub) {
        int w = R - L + 1;
        for (int i = 0; i < w; ++i) {
            order[L + i] = sub[i];
            pos[sub[i]] = L + i;
            mem_peak_t[L + i] = sub_peak_buf[i];
            mem_after_t[L + i] = sub_after_buf[i];
        }
        refresh_aggregates();
        if (is_better(cur_eval, best_eval)) {
            best_order = order;
            best_eval = cur_eval;
        }
    }

    bool should_accept(const SpanEval& se, double sa_temp, std::mt19937_64& rng) {
        if (se.aborted) return false;
        if (se.new_peak < cur_eval.peak) return true;
        if (se.new_peak == cur_eval.peak) {
            if (se.delta_peak_cnt < 0) return true;
            if (se.delta_peak_cnt == 0 && se.delta_area90 < 0) return true;
            // Small probability of neutral plateau walk when sa_temp > 0
            if (sa_temp > 0.0 && se.delta_peak_cnt == 0 && se.delta_area90 == 0 && (rng() & 15) == 0) {
                return true;
            }
            return false;
        }
        // Strictly worse peak: SA acceptance
        if (sa_temp > 0.0) {
            double rel_diff = (double)(se.new_peak - cur_eval.peak) / (double)std::max<i64>(1, cur_eval.peak);
            if (rel_diff < 0.04) {
                double prob = std::exp(-rel_diff / sa_temp);
                double u = (double)(rng() >> 11) * (1.0 / 9007199254740992.0);
                if (u < prob) return true;
            }
        }
        return false;
    }

    const std::vector<LiveT>& get_live_at(int t_star) {
        if (live_cache_ver == version && live_cache_t == t_star) return live_cache;
        live_cache.clear();
        for (int e = 0; e < g.m; ++e) {
            if (g.edges[e].size <= 0 || g.edges[e].sinks.empty()) continue;
            int pp = pos[g.edges[e].src];
            if (pp > t_star) continue;
            int lsp = -1;
            for (int s : g.edges[e].sinks) {
                if (pos[s] > lsp) lsp = pos[s];
            }
            if (lsp >= t_star) {
                live_cache.push_back({e, g.edges[e].size, pp, lsp});
            }
        }
        std::sort(live_cache.begin(), live_cache.end(), [](const LiveT& a, const LiveT& b) {
            return a.size > b.size;
        });
        live_cache_ver = version;
        live_cache_t = t_star;
        return live_cache;
    }

    // Move 1: Incremental Peak-Targeted Cone-Shift (single or dual tensor)
    bool try_cone_shift(std::mt19937_64& rng, double sa_temp) {
        if (cur_eval.peak_steps.empty()) return false;
        cone_tries++;
        int t_star = cur_eval.peak_steps[rng() % cur_eval.peak_steps.size()];
        const auto& live = get_live_at(t_star);
        if (live.empty()) return false;

        int top_k = std::min((int)live.size(), 10);
        int idx1 = (int)(rng() % top_k);
        const auto& t1 = live[idx1];
        bool dual = (top_k >= 2 && (rng() % 5) == 0);
        int idx2 = dual ? (int)(rng() % top_k) : idx1;
        if (idx2 == idx1) dual = false;

        bool pull_earlier = (rng() & 1) == 0;
        int L = 0, R = 0;

        i64 max_allowed = (sa_temp > 0.0) ? (cur_eval.peak + cur_eval.peak / 25) : cur_eval.peak;
        int nst = next_node_stamp();
        bfs_q.clear();

        if (pull_earlier && t1.prod_pos < t_star) {
            L = t1.prod_pos + 1;
            R = t1.last_sink_pos;
            if (dual && live[idx2].prod_pos < t_star) {
                L = std::min(L, live[idx2].prod_pos + 1);
                R = std::max(R, live[idx2].last_sink_pos);
            }
            if (R - L > 350 || L >= R) return false;

            auto add_sinks = [&](int e) {
                for (int s : g.edges[e].sinks) {
                    if (pos[s] >= L && pos[s] <= R && node_stamp[s] != nst) {
                        node_stamp[s] = nst;
                        bfs_q.push_back(s);
                    }
                }
            };
            add_sinks(t1.e);
            if (dual && live[idx2].prod_pos < t_star) add_sinks(live[idx2].e);

            for (size_t qi = 0; qi < bfs_q.size(); ++qi) {
                int v = bfs_q[qi];
                for (int p : g.radj[v]) {
                    if (pos[p] >= L && pos[p] <= R && node_stamp[p] != nst) {
                        node_stamp[p] = nst;
                        bfs_q.push_back(p);
                    }
                }
            }
            if ((int)bfs_q.size() == R - L + 1) return false; // no-op

            sub_buf.clear();
            for (int i = L; i <= R; ++i) if (node_stamp[order[i]] == nst) sub_buf.push_back(order[i]);
            for (int i = L; i <= R; ++i) if (node_stamp[order[i]] != nst) sub_buf.push_back(order[i]);
        } else {
            L = t1.prod_pos;
            R = std::min(g.n - 1, t_star + 1 + (int)(rng() % 32));
            if (dual) L = std::min(L, live[idx2].prod_pos);
            if (R - L > 350 || L >= R) return false;

            int u0 = g.edges[t1.e].src;
            node_stamp[u0] = nst;
            bfs_q.push_back(u0);
            if (dual) {
                int u1 = g.edges[live[idx2].e].src;
                if (node_stamp[u1] != nst) {
                    node_stamp[u1] = nst;
                    bfs_q.push_back(u1);
                }
            }
            for (size_t qi = 0; qi < bfs_q.size(); ++qi) {
                int u = bfs_q[qi];
                for (int v : g.adj[u]) {
                    if (pos[v] >= L && pos[v] <= R && node_stamp[v] != nst) {
                        node_stamp[v] = nst;
                        bfs_q.push_back(v);
                    }
                }
            }
            if ((int)bfs_q.size() == R - L + 1) return false;

            sub_buf.clear();
            for (int i = L; i <= R; ++i) if (node_stamp[order[i]] != nst) sub_buf.push_back(order[i]);
            for (int i = L; i <= R; ++i) if (node_stamp[order[i]] == nst) sub_buf.push_back(order[i]);
        }

        auto se = eval_span(L, R, sub_buf, max_allowed);
        if (should_accept(se, sa_temp, rng)) {
            commit_span(L, R, sub_buf);
            cone_accepts++;
            return true;
        }
        return false;
    }

    // Helper: Build compact local induced DAG + remapped local edges for window [L..R]
    struct LocalWindow {
        int L = 0, R = 0, w = 0;
        i64 init_mem = 0;
        i64 out_peak = 0;
        std::vector<int> l2g;
        std::vector<std::vector<int>> ladj;
        std::vector<int> lindeg;
        std::vector<i64> l_out_size;
        std::vector<i64> le_size;
        std::vector<int> le_init_rs;
        std::vector<int> le_full_rs;
        std::vector<std::vector<int>> l_out_edges;
        std::vector<std::vector<int>> l_in_edges;
    };

    void build_local_window(int L, int R, LocalWindow& lw) {
        lw.L = L;
        lw.R = R;
        lw.w = R - L + 1;
        lw.init_mem = (L > 0) ? mem_after_t[L - 1] : 0;
        lw.out_peak = 0;
        if (L > 0) lw.out_peak = std::max(lw.out_peak, prefix_max[L - 1]);
        if (R + 1 < g.n) lw.out_peak = std::max(lw.out_peak, suffix_max[R + 1]);

        int gst = next_g2l_stamp();
        lw.l2g.resize(lw.w);
        lw.l_out_size.resize(lw.w);
        for (int i = 0; i < lw.w; ++i) {
            int gu = order[L + i];
            lw.l2g[i] = gu;
            lw.l_out_size[i] = g.out_size[gu];
            g2l_stamp[gu] = gst;
            g2l_val[gu] = i;
        }

        lw.ladj.assign(lw.w, {});
        lw.lindeg.assign(lw.w, 0);
        lw.l_out_edges.assign(lw.w, {});
        lw.l_in_edges.assign(lw.w, {});
        lw.le_size.clear();
        lw.le_init_rs.clear();
        lw.le_full_rs.clear();

        int est = next_edge_stamp();
        for (int i = 0; i < lw.w; ++i) {
            int gu = lw.l2g[i];
            for (int gv : g.adj[gu]) {
                if (g2l_stamp[gv] == gst) {
                    int lv = g2l_val[gv];
                    lw.ladj[i].push_back(lv);
                    lw.lindeg[lv]++;
                }
            }
            for (int e : g.out_edges[gu]) {
                if (g.edges[e].size <= 0) continue;
                int le = -1;
                if (edge_stamp[e] != est) {
                    le = (int)lw.le_size.size();
                    edge_stamp[e] = est;
                    edge_rs[e] = le; // reuse edge_rs as g2l edge map
                    lw.le_size.push_back(g.edges[e].size);
                    lw.le_init_rs.push_back(0);
                    lw.le_full_rs.push_back((int)g.edges[e].sinks.size());
                } else {
                    le = edge_rs[e];
                }
                lw.l_out_edges[i].push_back(le);
            }
            for (int e : g.in_edges[gu]) {
                if (g.edges[e].size <= 0) continue;
                int le = -1;
                if (edge_stamp[e] != est) {
                    le = (int)lw.le_size.size();
                    edge_stamp[e] = est;
                    edge_rs[e] = le;
                    lw.le_size.push_back(g.edges[e].size);
                    int init_rs = 0;
                    if (pos[g.edges[e].src] < L) {
                        for (int s : g.edges[e].sinks) {
                            if (pos[s] >= L) init_rs++;
                        }
                    }
                    lw.le_init_rs.push_back(init_rs);
                    lw.le_full_rs.push_back((int)g.edges[e].sinks.size());
                } else {
                    le = edge_rs[e];
                }
                lw.l_in_edges[i].push_back(le);
            }
        }
    }

    // Move 2: Fast Local-Edge-Remapped Windowed Rollout LNS
    bool try_window_rollout(std::mt19937_64& rng, int win_size, double sa_temp) {
        if (cur_eval.peak_steps.empty()) return false;
        win_rollout_tries++;
        int t_star = cur_eval.peak_steps[rng() % cur_eval.peak_steps.size()];
        int w = std::min(win_size, g.n);
        int offset = (int)(rng() % (w + 1));
        int L = std::max(0, std::min(g.n - w, t_star - offset));
        int R = L + w - 1;

        LocalWindow lw;
        build_local_window(L, R, lw);

        i64 max_allowed = (sa_temp > 0.0) ? (cur_eval.peak + cur_eval.peak / 30) : cur_eval.peak;
        if (lw.out_peak > max_allowed) return false;

        std::vector<int> best_loc;
        i64 best_w_peak = max_allowed + 1;
        int best_w_cnt = std::numeric_limits<int>::max();

        std::vector<int> deg(w);
        std::vector<int> rs(lw.le_size.size());
        std::vector<int> ready;
        ready.reserve(w);
        std::vector<int> loc;
        loc.reserve(w);

        for (int trial = 0; trial < 20; ++trial) {
            deg = lw.lindeg;
            rs = lw.le_init_rs;
            ready.clear();
            for (int i = 0; i < w; ++i) if (deg[i] == 0) ready.push_back(i);
            loc.clear();

            i64 mem = lw.init_mem;
            i64 wpeak = 0;
            int wcnt = 0;
            bool aborted = false;

            while (!ready.empty()) {
                int best_i = 0;
                i64 best_sc = std::numeric_limits<i64>::max();
                for (int i = 0; i < (int)ready.size(); ++i) {
                    int lu = ready[i];
                    i64 freed = 0;
                    for (int le : lw.l_in_edges[lu]) {
                        if (rs[le] == 1) freed += lw.le_size[le];
                    }
                    i64 out = lw.l_out_size[lu];
                    i64 delta = out - freed;
                    i64 sc = (trial % 3 == 0) ? delta : (trial % 3 == 1 ? out : -freed);
                    if (trial >= 3) {
                        sc += (i64)(rng() % (uint64_t)(std::max<i64>(1, std::abs(sc) / 3 + 1)));
                    }
                    if (mem + out > best_w_peak) sc += (1LL << 45);
                    if (sc < best_sc) {
                        best_sc = sc;
                        best_i = i;
                    }
                }
                int lu = ready[best_i];
                ready[best_i] = ready.back();
                ready.pop_back();
                loc.push_back(lu);

                for (int le : lw.l_out_edges[lu]) {
                    rs[le] = lw.le_full_rs[le];
                    mem += lw.le_size[le];
                }
                if (mem > wpeak) { wpeak = mem; wcnt = 1; }
                else if (mem == wpeak) wcnt++;

                if (wpeak > max_allowed || (wpeak == best_w_peak && wcnt >= best_w_cnt)) {
                    aborted = true;
                    break;
                }

                for (int le : lw.l_in_edges[lu]) {
                    if (--rs[le] == 0) mem -= lw.le_size[le];
                }
                for (int lv : lw.ladj[lu]) {
                    if (--deg[lv] == 0) ready.push_back(lv);
                }
            }
            if (!aborted && (wpeak < best_w_peak || (wpeak == best_w_peak && wcnt < best_w_cnt))) {
                best_w_peak = wpeak;
                best_w_cnt = wcnt;
                best_loc = loc;
            }
        }

        if (best_loc.empty()) return false;
        sub_buf.resize(w);
        for (int i = 0; i < w; ++i) sub_buf[i] = lw.l2g[best_loc[i]];
        auto se = eval_span(L, R, sub_buf, max_allowed);
        if (should_accept(se, sa_temp, rng)) {
            commit_span(L, R, sub_buf);
            win_rollout_accepts++;
            return true;
        }
        return false;
    }

    // Move 3: Exact Windowed Branch-and-Bound (W <= 22) around peak
    bool try_window_exact(std::mt19937_64& rng, int win_size) {
        if (cur_eval.peak_steps.empty()) return false;
        win_exact_tries++;
        int t_star = cur_eval.peak_steps[rng() % cur_eval.peak_steps.size()];
        int w = std::min(win_size, g.n);
        int offset = (int)(rng() % (w + 1));
        int L = std::max(0, std::min(g.n - w, t_star - offset));
        int R = L + w - 1;

        LocalWindow lw;
        build_local_window(L, R, lw);

        // Compute current span peak inside [L..R]
        i64 orig_span_peak = 0;
        for (int i = 0; i < w; ++i) orig_span_peak = std::max(orig_span_peak, mem_peak_t[L + i]);
        if (orig_span_peak <= g.global_lb) return false;

        // Compact Zobrist hashes for local nodes
        std::vector<u64> lz1(w), lz2(w);
        for (int i = 0; i < w; ++i) {
            lz1[i] = z1[lw.l2g[i]];
            lz2[i] = z2[lw.l2g[i]];
        }

        // Small local transposition table (4096 entries, stack/L1 fast)
        struct LTT { u64 h1 = 0, h2 = 0; i64 peak = 0; uint8_t used = 0; };
        constexpr size_t TT_SZ = 4096;
        constexpr size_t TT_MASK = TT_SZ - 1;
        std::vector<LTT> ltt(TT_SZ);

        i64 best_span_peak = orig_span_peak;
        std::vector<int> best_loc;
        std::vector<int> cur_loc;
        cur_loc.reserve(w);
        std::vector<int> deg = lw.lindeg;
        std::vector<int> rs = lw.le_init_rs;
        std::vector<int> ready;
        ready.reserve(w);
        for (int i = 0; i < w; ++i) if (deg[i] == 0) ready.push_back(i);

        u64 nodes = 0;
        const u64 NODE_LIMIT = 12000;
        bool stop = false;

        auto dfs = [&](auto&& self, int depth, u64 h1, u64 h2, i64 cur_mem, i64 cur_peak) -> void {
            if (stop || cur_peak >= best_span_peak) return;
            if (depth == w) {
                best_span_peak = cur_peak;
                best_loc = cur_loc;
                return;
            }
            if (++nodes >= NODE_LIMIT) { stop = true; return; }

            // TT lookup
            size_t idx = (size_t)h1 & TT_MASK;
            for (int p = 0; p < 4; ++p) {
                auto& e = ltt[(idx + p) & TT_MASK];
                if (!e.used) { e.used = 1; e.h1 = h1; e.h2 = h2; e.peak = cur_peak; break; }
                if (e.h1 == h1 && e.h2 == h2) {
                    if (cur_peak >= e.peak) return;
                    e.peak = cur_peak;
                    break;
                }
            }

            // Safe-firing dominance
            int forced_u = -1, forced_pos = -1;
            for (int i = 0; i < (int)ready.size(); ++i) {
                if (lw.l_out_size[ready[i]] == 0) {
                    forced_u = ready[i];
                    forced_pos = i;
                    break;
                }
            }

            auto branch = [&](int lu, int rpos) {
                ready[rpos] = ready.back();
                ready.pop_back();
                cur_loc.push_back(lu);

                i64 nm = cur_mem + lw.l_out_size[lu];
                i64 np = std::max(cur_peak, nm);
                for (int le : lw.l_out_edges[lu]) rs[le] = lw.le_full_rs[le];
                for (int le : lw.l_in_edges[lu]) {
                    if (--rs[le] == 0) nm -= lw.le_size[le];
                }
                int added = 0;
                for (int lv : lw.ladj[lu]) {
                    if (--deg[lv] == 0) { ready.push_back(lv); added++; }
                }

                if (np < best_span_peak) {
                    self(self, depth + 1, h1 ^ lz1[lu], h2 ^ lz2[lu], nm, np);
                }

                while (added--) ready.pop_back();
                for (int lv : lw.ladj[lu]) deg[lv]++;
                for (int le : lw.l_in_edges[lu]) rs[le]++;
                for (int le : lw.l_out_edges[lu]) rs[le] = 0;
                cur_loc.pop_back();
                ready.push_back(lu);
                std::swap(ready[rpos], ready.back());
            };

            if (forced_u != -1) {
                branch(forced_u, forced_pos);
                return;
            }

            // Order ready by net delta
            int rsz = (int)ready.size();
            std::pair<i64, int> cands[32];
            int nc = 0;
            for (int i = 0; i < rsz && nc < 32; ++i) {
                int lu = ready[i];
                if (cur_mem + lw.l_out_size[lu] >= best_span_peak) continue;
                i64 freed = 0;
                for (int le : lw.l_in_edges[lu]) {
                    if (rs[le] == 1) freed += lw.le_size[le];
                }
                cands[nc++] = {lw.l_out_size[lu] - freed, lu};
            }
            std::sort(cands, cands + nc);
            for (int i = 0; i < nc; ++i) {
                if (stop) break;
                int lu = cands[i].second;
                if (cur_mem + lw.l_out_size[lu] >= best_span_peak) continue;
                int rpos = -1;
                for (int j = 0; j < (int)ready.size(); ++j) {
                    if (ready[j] == lu) { rpos = j; break; }
                }
                if (rpos >= 0) branch(lu, rpos);
            }
        };

        dfs(dfs, 0, 0, 0, lw.init_mem, 0);

        if (!best_loc.empty() && best_span_peak < orig_span_peak) {
            sub_buf.resize(w);
            for (int i = 0; i < w; ++i) sub_buf[i] = lw.l2g[best_loc[i]];
            auto se = eval_span(L, R, sub_buf, cur_eval.peak);
            if (!se.aborted && (se.new_peak < cur_eval.peak ||
                                (se.new_peak == cur_eval.peak && (se.delta_peak_cnt < 0 || (se.delta_peak_cnt == 0 && se.delta_area90 < 0))))) {
                commit_span(L, R, sub_buf);
                win_exact_accepts++;
                return true;
            }
        }
        return false;
    }
};

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0]
                  << " <graph.dag> [--timeout 2.0] [--beam 32] [--mode full|greedy|beam|cone|window|exact] [--out schedule.txt]\n";
        return 1;
    }
    std::string input_path = argv[1];
    double timeout_s = 2.0;
    int beam_width = 32;
    std::string mode = "full";
    std::string out_path;

    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--timeout" && i + 1 < argc) timeout_s = std::atof(argv[++i]);
        else if (arg == "--beam" && i + 1 < argc) beam_width = std::atoi(argv[++i]);
        else if (arg == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    std::ifstream fin(input_path);
    if (!fin) {
        std::cerr << "Cannot open " << input_path << "\n";
        return 1;
    }

    Graph g;
    fin >> g.n >> g.m;
    g.edges.resize(g.m);
    for (int e = 0; e < g.m; ++e) {
        int k = 0;
        fin >> g.edges[e].src >> g.edges[e].size >> k;
        g.edges[e].sinks.resize(k);
        for (int j = 0; j < k; ++j) fin >> g.edges[e].sinks[j];
    }
    g.finalize();

    auto t_start = std::chrono::steady_clock::now();

    std::mt19937_64 rng(0xDEADBEEFCAFEBABEULL);
    std::vector<u64> z1(g.n), z2(g.n);
    for (int u = 0; u < g.n; ++u) {
        z1[u] = rng();
        z2[u] = rng();
    }

    auto ord_input = sched_input_topo(g);
    auto ord_bfs = sched_bfs(g);
    auto ord_dfs = sched_dfs(g);
    auto ord_gpeak = sched_greedy(g, 0);
    auto ord_gdelta = sched_greedy(g, 1);
    auto ord_gfree = sched_greedy(g, 2);

    auto ev_input = evaluate_schedule(g, ord_input);
    auto ev_bfs = evaluate_schedule(g, ord_bfs);
    auto ev_dfs = evaluate_schedule(g, ord_dfs);
    auto ev_gpeak = evaluate_schedule(g, ord_gpeak);
    auto ev_gdelta = evaluate_schedule(g, ord_gdelta);
    auto ev_gfree = evaluate_schedule(g, ord_gfree);

    std::vector<int> best_order = ord_gdelta;
    EvalResult best_eval = evaluate_schedule(g, best_order, true);
    auto consider = [&](const std::vector<int>& ord) {
        auto ev = evaluate_schedule(g, ord, true);
        if (is_better(ev, best_eval)) {
            best_order = ord;
            best_eval = std::move(ev);
        }
    };
    consider(ord_input);
    consider(ord_bfs);
    consider(ord_dfs);
    consider(ord_gpeak);
    consider(ord_gfree);

    bool proven_optimal = (best_eval.peak == g.global_lb);
    u64 exact_nodes = 0;
    u64 lns_iters = 0;
    u64 lns_accepts = 0;

    if (mode != "greedy" && mode != "exact") {
        double beam_budget = std::min(timeout_s * 0.30, 0.7);
        int bw = (g.n <= 1500) ? beam_width : std::min(beam_width, 8);
        if (g.n <= 5500 && bw > 1 && best_eval.peak > g.global_lb) {
            auto ord_beam = sched_beam(g, bw, beam_budget, z1, z2);
            consider(ord_beam);
        }
        proven_optimal = (best_eval.peak == g.global_lb);
    }

    if (!proven_optimal && (mode == "exact" || (mode == "full" && g.n <= 60))) {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        double rem = std::max(0.05, timeout_s - elapsed);
        ExactSolver exact(g, z1, z2, best_eval.peak, best_order, 20);
        exact.solve(rem, (mode == "exact") ? 20000000ULL : 4000000ULL);
        exact_nodes = exact.nodes_visited;
        if (exact.best_peak < best_eval.peak) {
            best_order = exact.best_order;
            best_eval = evaluate_schedule(g, best_order, true);
        }
        proven_optimal = exact.proven_optimal || (best_eval.peak == g.global_lb);
    }

    if (!proven_optimal && (mode == "full" || mode == "cone" || mode == "window")) {
        // Quick multi-start randomized greedy seeds
        for (int s = 1; s <= 10; ++s) {
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            if (elapsed > timeout_s * 0.45) break;
            consider(sched_greedy(g, 3, (uint64_t)s * 1337ULL));
        }

        IncrementalEngine eng(g, z1, z2, best_order);
        int stag = 0;
        const int STAG_RESET = 2500;

        while (true) {
            if ((lns_iters & 63) == 0) {
                double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                if (elapsed >= timeout_s || eng.best_eval.peak <= g.global_lb) break;
            }
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            double progress = std::min(1.0, elapsed / std::max(0.01, timeout_s));
            // SA temperature active only in full mode during middle phase
            double sa_temp = (mode == "full" && stag > 150) ? (0.006 * (1.0 - progress) + 0.0005) : 0.0;

            bool ok = false;
            if (mode == "cone") {
                ok = eng.try_cone_shift(rng, 0.0);
            } else if (mode == "window") {
                if ((lns_iters % 5) == 0) {
                    ok = eng.try_window_exact(rng, 16 + (int)(rng() % 6));
                } else {
                    int ws = 24 + (int)(rng() % 56);
                    ok = eng.try_window_rollout(rng, ws, 0.0);
                }
            } else {
                // full mode: adaptive mix of incremental cone-shift, window-rollout, and exact windowed B&B
                uint64_t r = rng() % 100;
                if (r < 68) {
                    ok = eng.try_cone_shift(rng, sa_temp);
                } else if (r < 92) {
                    int ws = 24 + (int)(rng() % 64);
                    ok = eng.try_window_rollout(rng, ws, sa_temp);
                } else {
                    int ws = 14 + (int)(rng() % 8);
                    ok = eng.try_window_exact(rng, ws);
                }
            }

            lns_iters++;
            if (ok) {
                lns_accepts++;
                if (eng.cur_eval.peak <= eng.best_eval.peak) stag = 0;
            } else {
                stag++;
                if (stag >= STAG_RESET) {
                    eng.reset_to_best();
                    stag = 0;
                }
            }
        }

        best_order = eng.best_order;
        best_eval = evaluate_schedule(g, best_order, true);
        if (best_eval.peak == g.global_lb) proven_optimal = true;
    }

    double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    bool valid = verify_topo(g, best_order);
    if (!valid) {
        std::cerr << "INTERNAL ERROR: invalid topological order!\n";
        return 2;
    }

    if (!out_path.empty()) {
        std::ofstream fout(out_path);
        for (int i = 0; i < g.n; ++i) {
            if (i) fout << ' ';
            fout << best_order[i];
        }
        fout << '\n';
    }

    std::cout << "{"
              << "\"mode\":\"" << mode << "\","
              << "\"n\":" << g.n << ","
              << "\"m\":" << g.m << ","
              << "\"global_lb\":" << g.global_lb << ","
              << "\"input_topo\":" << ev_input.peak << ","
              << "\"bfs\":" << ev_bfs.peak << ","
              << "\"dfs\":" << ev_dfs.peak << ","
              << "\"greedy_peak\":" << ev_gpeak.peak << ","
              << "\"greedy_delta\":" << ev_gdelta.peak << ","
              << "\"greedy_free\":" << ev_gfree.peak << ","
              << "\"minpeak\":" << best_eval.peak << ","
              << "\"proven_optimal\":" << (proven_optimal ? "true" : "false") << ","
              << "\"exact_nodes\":" << exact_nodes << ","
              << "\"lns_iters\":" << lns_iters << ","
              << "\"lns_accepts\":" << lns_accepts << ","
              << "\"time_s\":" << total_s << ","
              << "\"valid\":" << (valid ? "true" : "false")
              << "}\n";
    return 0;
}
