#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace fast_minimalloc {

struct Interval {
  int64_t lower = 0;
  int64_t upper = 0;
  bool operator==(const Interval& o) const {
    return lower == o.lower && upper == o.upper;
  }
  bool operator<(const Interval& o) const {
    if (lower != o.lower) return lower < o.lower;
    return upper < o.upper;
  }
};

struct Gap {
  Interval lifespan;
  std::optional<Interval> window;
};

struct Buffer {
  std::string id;
  Interval lifespan{0, 0};
  int64_t size = 0;
  int64_t alignment = 1;
  std::vector<Gap> gaps;
  std::optional<int64_t> offset;
  std::optional<int64_t> hint;

  __int128 area() const {
    return static_cast<__int128>(size) * (lifespan.upper - lifespan.lower);
  }

  std::optional<int64_t> effective_size(const Buffer& x) const {
    if (lifespan.upper <= x.lifespan.lower) return std::nullopt;
    if (x.lifespan.upper <= lifespan.lower) return std::nullopt;
    if (gaps.empty() && x.gaps.empty()) return size;

    enum PtType { kLeft = 0, kLeftGap = 1, kRightGap = 2, kRight = 3 };
    struct Pt {
      int bidx;
      int64_t t;
      PtType type;
      std::optional<Interval> win;
      bool operator<(const Pt& o) const {
        if (t != o.t) return t < o.t;
        if (type != o.type) return type < o.type;
        return bidx < o.bidx;
      }
    };
    const Interval w0{0, size};
    const Interval w1{0, x.size};
    std::vector<Pt> pts;
    pts.reserve(4 + 2 * (gaps.size() + x.gaps.size()));
    pts.push_back({0, lifespan.lower, kLeft, w0});
    pts.push_back({0, lifespan.upper, kRight, std::nullopt});
    pts.push_back({1, x.lifespan.lower, kLeft, w1});
    pts.push_back({1, x.lifespan.upper, kRight, std::nullopt});
    for (const auto& g : gaps) {
      pts.push_back({0, g.lifespan.lower, kRightGap, g.window});
      pts.push_back({0, g.lifespan.upper, kLeftGap, w0});
    }
    for (const auto& g : x.gaps) {
      pts.push_back({1, g.lifespan.lower, kRightGap, g.window});
      pts.push_back({1, g.lifespan.upper, kLeftGap, w1});
    }
    std::sort(pts.begin(), pts.end());

    std::optional<Interval> wins[2];
    std::optional<int64_t> eff;
    std::optional<int64_t> last_t;
    for (const auto& p : pts) {
      if (last_t && p.t > *last_t) {
        if (wins[0] && wins[1]) {
          int64_t diff = wins[0]->upper - wins[1]->lower;
          if (!eff || *eff < diff) eff = diff;
        }
      }
      last_t = p.t;
      wins[p.bidx] = p.win;
    }
    return eff;
  }
};

struct Problem {
  std::vector<Buffer> buffers;
  int64_t capacity = 0;
};

struct Solution {
  std::vector<int64_t> offsets;
  int64_t height = 0;
};

// ---------------- CSV I/O (100% compatible with google/minimalloc) ----------------

static inline std::string trim_cr(std::string s) {
  while (!s.empty() && (s.back() == '\r' || s.back() == '\n')) s.pop_back();
  return s;
}

static std::vector<std::string> split_char(const std::string& s, char delim,
                                           bool skip_empty = false) {
  std::vector<std::string> out;
  size_t start = 0;
  while (start <= s.size()) {
    size_t pos = s.find(delim, start);
    if (pos == std::string::npos) {
      std::string tok = s.substr(start);
      if (!skip_empty || !tok.empty()) out.push_back(std::move(tok));
      break;
    }
    std::string tok = s.substr(start, pos - start);
    if (!skip_empty || !tok.empty()) out.push_back(std::move(tok));
    start = pos + 1;
  }
  return out;
}

static bool parse_i64(const std::string& s, int64_t& out) {
  if (s.empty()) return false;
  char* end = nullptr;
  errno = 0;
  long long v = std::strtoll(s.c_str(), &end, 10);
  if (errno != 0 || end != s.c_str() + s.size()) return false;
  out = static_cast<int64_t>(v);
  return true;
}

static bool from_csv(const std::string& input, Problem& problem, std::string& err) {
  int64_t addend = 0;
  std::unordered_map<std::string, int> col_map;
  std::istringstream iss(input);
  std::string line;
  while (std::getline(iss, line)) {
    line = trim_cr(line);
    if (line.empty()) break;
    auto fields = split_char(line, ',', false);
    if (col_map.empty()) {
      for (int i = 0; i < static_cast<int>(fields.size()); ++i) {
        std::string c = fields[i];
        if (c == "begin" || c == "start") c = "lower";
        else if (c == "buffer" || c == "buffer_id") c = "id";
        else if (c == "end") {
          c = "upper";
          addend = 1;
        }
        if (col_map.count(c)) {
          err = "Duplicate column name: " + c;
          return false;
        }
        col_map[c] = i;
      }
      if (!col_map.count("id") || !col_map.count("lower") ||
          !col_map.count("upper") || !col_map.count("size")) {
        err = "Required column missing (id, lower, upper, size)";
        return false;
      }
      continue;
    }
    if (fields.size() != col_map.size()) {
      err = "Field count mismatch";
      return false;
    }
    Buffer b;
    b.id = fields[col_map["id"]];
    int64_t lower = 0, upper = 0, size = 0;
    if (!parse_i64(fields[col_map["lower"]], lower) ||
        !parse_i64(fields[col_map["upper"]], upper) ||
        !parse_i64(fields[col_map["size"]], size)) {
      err = "Improperly formed integer";
      return false;
    }
    b.lifespan = {lower, upper + addend};
    b.size = size;
    if (col_map.count("alignment")) {
      int64_t al = 1;
      if (!parse_i64(fields[col_map["alignment"]], al) || al <= 0) {
        err = "Improperly formed alignment";
        return false;
      }
      b.alignment = al;
    }
    if (col_map.count("hint")) {
      int64_t hv = -1;
      if (!parse_i64(fields[col_map["hint"]], hv)) {
        err = "Improperly formed hint";
        return false;
      }
      if (hv >= 0) b.hint = hv;
    }
    if (col_map.count("gaps")) {
      auto gaps_list = split_char(fields[col_map["gaps"]], ' ', true);
      for (const auto& gtok : gaps_list) {
        auto at = split_char(gtok, '@', false);
        if (at.empty()) {
          err = "Improperly formed gap: " + gtok;
          return false;
        }
        auto gp = split_char(at[0], '-', false);
        if (gp.size() != 2) {
          err = "Improperly formed gap range: " + gtok;
          return false;
        }
        int64_t glo = 0, ghi = 0;
        if (!parse_i64(gp[0], glo) || !parse_i64(gp[1], ghi)) {
          err = "Improperly formed gap integers: " + gtok;
          return false;
        }
        std::optional<Interval> win;
        if (at.size() > 1) {
          auto wp = split_char(at[1], ':', false);
          if (wp.size() != 2) {
            err = "Improperly formed gap window: " + gtok;
            return false;
          }
          int64_t wlo = 0, whi = 0;
          if (!parse_i64(wp[0], wlo) || !parse_i64(wp[1], whi)) {
            err = "Improperly formed gap window ints: " + gtok;
            return false;
          }
          win = Interval{wlo, whi};
        }
        b.gaps.push_back({Interval{glo, ghi + addend}, win});
      }
    }
    if (col_map.count("offset")) {
      int64_t ov = -1;
      if (!parse_i64(fields[col_map["offset"]], ov)) {
        err = "Improperly formed offset";
        return false;
      }
      b.offset = ov;
    }
    problem.buffers.push_back(std::move(b));
  }
  return true;
}

static std::string to_csv(const Problem& problem, const Solution* solution) {
  bool inc_align = false, inc_hint = false, inc_gaps = false;
  for (const auto& b : problem.buffers) {
    if (b.alignment != 1) inc_align = true;
    if (b.hint) inc_hint = true;
    if (!b.gaps.empty()) inc_gaps = true;
  }
  std::ostringstream oss;
  oss << "id,lower,upper,size";
  if (inc_align) oss << ",alignment";
  if (inc_hint) oss << ",hint";
  if (inc_gaps) oss << ",gaps";
  if (solution) oss << ",offset";
  oss << "\n";
  for (size_t i = 0; i < problem.buffers.size(); ++i) {
    const auto& b = problem.buffers[i];
    oss << b.id << "," << b.lifespan.lower << "," << b.lifespan.upper << "," << b.size;
    if (inc_align) oss << "," << b.alignment;
    if (inc_hint) oss << "," << b.hint.value_or(-1);
    if (inc_gaps) {
      oss << ",";
      for (size_t g = 0; g < b.gaps.size(); ++g) {
        if (g > 0) oss << " ";
        oss << b.gaps[g].lifespan.lower << "-" << b.gaps[g].lifespan.upper;
        if (b.gaps[g].window) {
          oss << "@" << b.gaps[g].window->lower << ":" << b.gaps[g].window->upper;
        }
      }
    }
    if (solution) oss << "," << solution->offsets[i];
    oss << "\n";
  }
  return oss.str();
}

// ---------------- Exact Validator ----------------

static std::string validate(const Problem& problem, const Solution& sol) {
  const size_t n = problem.buffers.size();
  if (sol.offsets.size() != n) return "BAD_SOLUTION_SIZE";
  int64_t max_h = 0;
  for (size_t i = 0; i < n; ++i) {
    const auto& b = problem.buffers[i];
    int64_t off = sol.offsets[i];
    int64_t h = off + b.size;
    if (h > max_h) max_h = h;
    if (b.offset && *b.offset != off) return "BAD_FIXED";
    if (off < 0) return "BAD_OFFSET_NEG";
    if (h > problem.capacity) return "BAD_OFFSET_CAP";
    if (h > sol.height) return "BAD_HEIGHT";
    if (b.alignment > 1 && (off % b.alignment != 0)) return "BAD_ALIGNMENT";
  }
  if (max_h != sol.height) return "BAD_HEIGHT_MISMATCH";
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = i + 1; j < n; ++j) {
      auto ei = problem.buffers[i].effective_size(problem.buffers[j]);
      auto ej = problem.buffers[j].effective_size(problem.buffers[i]);
      if (!ei || sol.offsets[i] + *ei <= sol.offsets[j]) continue;
      if (!ej || sol.offsets[j] + *ej <= sol.offsets[i]) continue;
      return "BAD_OVERLAP";
    }
  }
  return "GOOD";
}

// ---------------- Hash Table ----------------

static inline uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

struct FastHashSet {
  static constexpr size_t kCap = 1 << 19;
  static constexpr size_t kMask = kCap - 1;
  std::vector<uint64_t> table;
  size_t count = 0;

  FastHashSet() : table(kCap, 0) {}
  void clear() {
    std::fill(table.begin(), table.end(), 0);
    count = 0;
  }
  bool contains(uint64_t key) const {
    if (key == 0) key = 1;
    size_t idx = static_cast<size_t>(key) & kMask;
    while (true) {
      uint64_t cur = table[idx];
      if (cur == 0) return false;
      if (cur == key) return true;
      idx = (idx + 1) & kMask;
    }
  }
  void insert(uint64_t key) {
    if (count >= (kCap * 3) / 4) return;
    if (key == 0) key = 1;
    size_t idx = static_cast<size_t>(key) & kMask;
    while (true) {
      uint64_t cur = table[idx];
      if (cur == 0) {
        table[idx] = key;
        ++count;
        return;
      }
      if (cur == key) return;
      idx = (idx + 1) & kMask;
    }
  }
};

// ---------------- Sweep (full gaps + alignment + fixed offset support) ----------------

struct SectionSpan {
  int lo;
  int hi;
  int64_t w_lo;
  int64_t w_hi;
};

struct OverlapEdge {
  int other;
  int64_t eff_size;
};

struct SweepData {
  int num_sections = 0;
  bool has_gaps = false;
  bool has_zero_size = false;
  std::vector<std::vector<int>> sections;
  std::vector<std::vector<SectionSpan>> buf_spans;
  std::vector<std::pair<int, int>> buf_hull;  // [first_sec, last_sec)
  std::vector<std::vector<OverlapEdge>> overlaps;
  std::vector<int> init_cuts;
  int64_t peak_section_total = 0;
};

static SweepData run_sweep(const Problem& problem) {
  SweepData sd;
  const int n = static_cast<int>(problem.buffers.size());
  sd.buf_spans.resize(n);
  sd.buf_hull.assign(n, {0, 0});
  sd.overlaps.resize(n);
  if (n == 0) return sd;

  for (int i = 0; i < n; ++i) {
    if (!problem.buffers[i].gaps.empty()) sd.has_gaps = true;
    if (problem.buffers[i].size <= 0) sd.has_zero_size = true;
  }

  if (!sd.has_gaps) {
    // Fast maximal-clique sweep (identical to v2, zero redundant sub-sections)
    struct Ev { int64_t t; int type; int idx; };
    std::vector<Ev> evs;
    evs.reserve(2 * n);
    for (int i = 0; i < n; ++i) {
      evs.push_back({problem.buffers[i].lifespan.lower, 1, i});
      evs.push_back({problem.buffers[i].lifespan.upper, 0, i});
    }
    std::sort(evs.begin(), evs.end(), [](const Ev& a, const Ev& b) {
      if (a.t != b.t) return a.t < b.t;
      return a.type < b.type;
    });
    std::vector<int> active_list;
    bool added_since_emit = false;
    size_t i = 0;
    while (i < evs.size()) {
      int64_t t = evs[i].t;
      while (i < evs.size() && evs[i].t == t && evs[i].type == 0) {
        if (added_since_emit) {
          auto sec = active_list;
          std::sort(sec.begin(), sec.end());
          sd.sections.push_back(std::move(sec));
          added_since_emit = false;
        }
        int id = evs[i].idx;
        active_list.erase(std::find(active_list.begin(), active_list.end(), id));
        ++i;
      }
      while (i < evs.size() && evs[i].t == t && evs[i].type == 1) {
        active_list.push_back(evs[i].idx);
        added_since_emit = true;
        ++i;
      }
    }
    if (added_since_emit && !active_list.empty()) {
      auto sec = active_list;
      std::sort(sec.begin(), sec.end());
      sd.sections.push_back(std::move(sec));
    }
    sd.num_sections = static_cast<int>(sd.sections.size());
    std::vector<std::pair<int, int>> range(n, {sd.num_sections, 0});
    for (int s = 0; s < sd.num_sections; ++s) {
      for (int b : sd.sections[s]) {
        if (s < range[b].first) range[b].first = s;
        if (s + 1 > range[b].second) range[b].second = s + 1;
      }
    }
    for (int b = 0; b < n; ++b) {
      if (range[b].first < range[b].second) {
        sd.buf_spans[b].push_back({range[b].first, range[b].second, 0, problem.buffers[b].size});
        sd.buf_hull[b] = range[b];
      }
    }
    for (int u = 0; u < n; ++u) {
      for (int v = u + 1; v < n; ++v) {
        if (problem.buffers[u].lifespan.lower < problem.buffers[v].lifespan.upper &&
            problem.buffers[v].lifespan.lower < problem.buffers[u].lifespan.upper) {
          sd.overlaps[u].push_back({v, problem.buffers[u].size});
          sd.overlaps[v].push_back({u, problem.buffers[v].size});
        }
      }
    }
  } else {
  enum PtType { kRight = 0, kLeft = 1 };
  struct SP {
    int bidx;
    int64_t t;
    PtType type;
    Interval win;
    bool endpoint;
    bool operator<(const SP& o) const {
      if (t != o.t) return t < o.t;
      if (type != o.type) return type < o.type;
      return bidx < o.bidx;
    }
  };

  std::vector<SP> all_pts;
  all_pts.reserve(n * 2);
  for (int i = 0; i < n; ++i) {
    const auto& b = problem.buffers[i];
    const Interval full_w{0, b.size};
    if (b.gaps.empty()) {
      all_pts.push_back({i, b.lifespan.lower, kLeft, full_w, true});
      all_pts.push_back({i, b.lifespan.upper, kRight, full_w, true});
      continue;
    }
    std::vector<SP> pts;
    std::unordered_set<int64_t> left_t, right_t;
    for (const auto& g : b.gaps) {
      if (!g.window) continue;
      pts.push_back({i, g.lifespan.lower, kLeft, *g.window, false});
      pts.push_back({i, g.lifespan.upper, kRight, *g.window, false});
      left_t.insert(g.lifespan.lower);
      right_t.insert(g.lifespan.upper);
    }
    std::sort(pts.begin(), pts.end());
    if (pts.empty() || pts.front().t != b.lifespan.lower) {
      pts.insert(pts.begin(), {i, b.lifespan.lower, kLeft, full_w, true});
    } else {
      pts.front().endpoint = true;
    }
    if (pts.empty() || pts.back().t != b.lifespan.upper) {
      pts.push_back({i, b.lifespan.upper, kRight, full_w, true});
    } else {
      pts.back().endpoint = true;
    }
    right_t.insert(b.lifespan.lower);
    left_t.insert(b.lifespan.upper);
    for (const auto& g : b.gaps) {
      if (g.window) continue;
      if (!right_t.count(g.lifespan.lower)) {
        pts.push_back({i, g.lifespan.lower, kRight, full_w, false});
        right_t.insert(g.lifespan.lower);
      }
      if (!left_t.count(g.lifespan.upper)) {
        pts.push_back({i, g.lifespan.upper, kLeft, full_w, false});
        left_t.insert(g.lifespan.upper);
      }
      left_t.insert(g.lifespan.lower);
      right_t.insert(g.lifespan.upper);
    }
    for (const auto& g : b.gaps) {
      if (!right_t.count(g.lifespan.lower)) {
        pts.push_back({i, g.lifespan.lower, kRight, full_w, false});
      }
      if (!left_t.count(g.lifespan.upper)) {
        pts.push_back({i, g.lifespan.upper, kLeft, full_w, false});
      }
    }
    all_pts.insert(all_pts.end(), pts.begin(), pts.end());
  }
  std::sort(all_pts.begin(), all_pts.end());

  std::vector<int> actives, alive;
  std::vector<int> buf_sec_start(n, -1);
  int64_t last_sec_t = std::numeric_limits<int64_t>::min();
  for (const auto& p : all_pts) {
    if (last_sec_t == std::numeric_limits<int64_t>::min()) last_sec_t = p.t;
    if (p.type == kRight) {
      if (last_sec_t < p.t) {
        last_sec_t = p.t;
        auto sec = actives;
        std::sort(sec.begin(), sec.end());
        sd.sections.push_back(std::move(sec));
      }
      actives.erase(std::find(actives.begin(), actives.end(), p.bidx));
      if (p.endpoint) {
        alive.erase(std::find(alive.begin(), alive.end(), p.bidx));
      }
      int lo = buf_sec_start[p.bidx];
      int hi = static_cast<int>(sd.sections.size());
      sd.buf_spans[p.bidx].push_back({lo, hi, p.win.lower, p.win.upper});
    } else {
      if (p.endpoint) {
        for (int aidx : alive) {
          auto ea = problem.buffers[aidx].effective_size(problem.buffers[p.bidx]);
          if (ea) sd.overlaps[aidx].push_back({p.bidx, *ea});
          auto eb = problem.buffers[p.bidx].effective_size(problem.buffers[aidx]);
          if (eb) sd.overlaps[p.bidx].push_back({aidx, *eb});
        }
        alive.push_back(p.bidx);
      }
      actives.push_back(p.bidx);
      buf_sec_start[p.bidx] = static_cast<int>(sd.sections.size());
    }
  }
  sd.num_sections = static_cast<int>(sd.sections.size());
  for (int i = 0; i < n; ++i) {
    if (!sd.buf_spans[i].empty()) {
      sd.buf_hull[i] = {sd.buf_spans[i].front().lo, sd.buf_spans[i].back().hi};
    }
  }
  }
  sd.init_cuts.assign(std::max(0, sd.num_sections - 1), 0);
  std::vector<int64_t> sec_tot(sd.num_sections, 0);
  for (int i = 0; i < n; ++i) {
    auto [hlo, hhi] = sd.buf_hull[i];
    for (int s = hlo; s + 1 < hhi; ++s) sd.init_cuts[s]++;
    for (const auto& sp : sd.buf_spans[i]) {
      int64_t w = sp.w_hi - sp.w_lo;
      for (int s = sp.lo; s < sp.hi; ++s) sec_tot[s] += w;
    }
  }
  for (int s = 0; s < sd.num_sections; ++s) {
    if (sec_tot[s] > sd.peak_section_total) sd.peak_section_total = sec_tot[s];
  }
  return sd;
}

// ---------------- CanonicalSolverV3 (full feature parity) ----------------

struct CanonicalSolverV3 {
  static constexpr int64_t kNoOffset = -1;

  struct SecData {
    int64_t floor;
    int64_t total;
  };

  int n;
  int num_sections;
  int64_t capacity;
  const Problem& problem;
  const SweepData& sd;

  std::vector<int64_t> buf_size;
  std::vector<int64_t> buf_align;
  std::vector<int64_t> buf_fixed;  // -1 if unfixed
  std::vector<int64_t> buf_width;
  std::vector<__int128> buf_area;

  std::vector<int64_t> assignment;
  std::vector<int64_t> solution;
  std::vector<int64_t> min_offsets;
  std::vector<SecData> sec_data;
  std::vector<int> cuts;
  std::vector<double> sec_fail_weight;

  struct OffChange { int b; int64_t old_min; };
  struct SecChange { int s; int64_t old_floor; };
  std::vector<OffChange> off_trail;
  std::vector<SecChange> sec_trail;
  std::vector<uint32_t> sec_mark;
  uint32_t sec_mark_gen = 1;
  std::vector<int> affected_secs;

  struct OrderItem { int64_t offset; int preorder_idx; };
  std::vector<std::vector<OrderItem>> depth_orderings;

  struct SubPartMeta {
    int plo, phi;
    int buf_begin, buf_end;
    double score;
    uint64_t hash;
  };
  std::vector<std::vector<int>> depth_cutpoints;
  std::vector<std::vector<SubPartMeta>> depth_subparts;
  std::vector<int> sub_buf_pool;
  std::vector<OrderItem> sub_ord_pool;
  std::vector<int> buf_cur_pidx;

  FastHashSet failed_subparts;
  int64_t nogood_hits = 0;
  int64_t zero_slack_prunes = 0;
  int64_t overflow_prunes = 0;
  int64_t nodes_remaining = 0;
  int64_t total_nodes = 0;
  int64_t backtracks = 0;
  int winning_mode = -1;
  int active_mode = 0;
  std::chrono::steady_clock::time_point t0;
  double timeout_s = 5.0;
  bool timed_out = false;
  bool use_zero_slack_cutoff = true;
  bool use_subpart_resort = true;

  CanonicalSolverV3(const Problem& prob, const SweepData& sweep_data, int64_t cap)
      : n(static_cast<int>(prob.buffers.size())),
        num_sections(sweep_data.num_sections),
        capacity(cap),
        problem(prob),
        sd(sweep_data) {
    buf_size.resize(n);
    buf_align.resize(n);
    buf_fixed.resize(n);
    buf_width.resize(n);
    buf_area.resize(n);
    for (int i = 0; i < n; ++i) {
      const auto& b = prob.buffers[i];
      buf_size[i] = b.size;
      buf_align[i] = b.alignment;
      buf_fixed[i] = b.offset ? *b.offset : kNoOffset;
      buf_width[i] = b.lifespan.upper - b.lifespan.lower;
      buf_area[i] = b.area();
    }
    assignment.assign(n, kNoOffset);
    solution.assign(n, kNoOffset);
    min_offsets.assign(n, 0);
    sec_data.assign(num_sections, {0, 0});
    sec_fail_weight.assign(num_sections, 1.0);
    sec_mark.assign(num_sections, 0);
    affected_secs.reserve(num_sections);
    off_trail.reserve(std::max(64, n * 32));
    sec_trail.reserve(std::max(64, num_sections * 32));
    depth_orderings.resize(n + 2);
    depth_cutpoints.resize(n + 2);
    depth_subparts.resize(n + 2);
    // Lazy reservation on depth vectors avoids O(n^2) eager allocation (~89 MB at n=4700).
    sub_buf_pool.reserve(std::max(64, n * 32));
    sub_ord_pool.reserve(std::max(64, n * 32));
    buf_cur_pidx.assign(n, -1);
    if (sd.has_gaps || sd.has_zero_size) {
      use_zero_slack_cutoff = false;
    }
  }

  bool precheck_feasible() const {
    if (sd.peak_section_total > capacity) return false;
    for (int i = 0; i < n; ++i) {
      if (buf_size[i] > capacity) return false;
      if (buf_fixed[i] >= 0) {
        if (buf_fixed[i] + buf_size[i] > capacity) return false;
        if (buf_align[i] > 1 && (buf_fixed[i] % buf_align[i] != 0)) return false;
      } else if (buf_fixed[i] != kNoOffset) {
        return false;  // negative fixed offset
      }
    }
    return true;
  }

  void reset_state() {
    std::fill(assignment.begin(), assignment.end(), kNoOffset);
    for (int i = 0; i < n; ++i) {
      min_offsets[i] = (buf_fixed[i] >= 0) ? buf_fixed[i] : 0;
    }
    for (int s = 0; s < num_sections; ++s) sec_data[s] = {0, 0};
    for (int i = 0; i < n; ++i) {
      for (const auto& sp : sd.buf_spans[i]) {
        int64_t w = sp.w_hi - sp.w_lo;
        for (int s = sp.lo; s < sp.hi; ++s) sec_data[s].total += w;
      }
    }
    cuts = sd.init_cuts;
    off_trail.clear();
    sec_trail.clear();
    sub_buf_pool.clear();
    sub_ord_pool.clear();
  }

  uint64_t hash_subpart(int plo, int phi, const int* sub_pre, int sub_len) const {
    uint64_t h = splitmix64((static_cast<uint64_t>(plo) << 32) ^ static_cast<uint64_t>(phi));
    for (int i = 0; i < sub_len; ++i) {
      int b = sub_pre[i];
      h ^= splitmix64((static_cast<uint64_t>(b) << 40) ^ static_cast<uint64_t>(min_offsets[b]));
    }
    for (int s = plo; s < phi; ++s) {
      h ^= splitmix64((static_cast<uint64_t>(s + 100000) << 40) ^ static_cast<uint64_t>(sec_data[s].floor));
    }
    return h;
  }

  void sort_preordering_slice(int* arr, int len, int mode) const {
    if (len <= 1) return;
    static thread_local std::vector<int64_t> max_tot;
    static thread_local std::vector<double> wdeg;
    if (static_cast<int>(max_tot.size()) < n) {
      max_tot.resize(n);
      wdeg.resize(n);
    }
    for (int i = 0; i < len; ++i) {
      int b = arr[i];
      int64_t mt = 0;
      double wd = 0.0;
      for (const auto& sp : sd.buf_spans[b]) {
        for (int s = sp.lo; s < sp.hi; ++s) {
          if (sec_data[s].total > mt) mt = sec_data[s].total;
          if (mode == 3) {
            if (sec_fail_weight[s] > wd) wd = sec_fail_weight[s];
          } else if (mode == 4) {
            wd += sec_fail_weight[s];
          }
        }
      }
      max_tot[b] = mt;
      wdeg[b] = wd;
    }
    std::sort(arr, arr + len, [&](int a, int b) {
      int64_t wa = buf_width[a], wb = buf_width[b];
      __int128 aa = buf_area[a], bb = buf_area[b];
      int64_t ta = max_tot[a], tb = max_tot[b];
      if (mode == 0) {  // TWA
        if (ta != tb) return ta > tb;
        if (wa != wb) return wa > wb;
        if (aa != bb) return aa > bb;
        return a < b;
      } else if (mode == 1) {  // TAW
        if (ta != tb) return ta > tb;
        if (aa != bb) return aa > bb;
        if (wa != wb) return wa > wb;
        return a < b;
      } else if (mode == 2) {  // WAT
        if (wa != wb) return wa > wb;
        if (aa != bb) return aa > bb;
        if (ta != tb) return ta > tb;
        return a < b;
      } else if (mode == 3) {  // WDEG-max
        if (wdeg[a] != wdeg[b]) return wdeg[a] > wdeg[b];
        if (ta != tb) return ta > tb;
        if (aa != bb) return aa > bb;
        return a < b;
      } else {  // WDEG-sum
        if (wdeg[a] != wdeg[b]) return wdeg[a] > wdeg[b];
        if (wa != wb) return wa > wb;
        if (aa != bb) return aa > bb;
        return a < b;
      }
    });
  }

  // Returns: 0 = OK, 1 = NOT_FOUND, 2 = ABORTED, 3 = TIMEOUT
  int search(int s_lo, int s_hi,
             int pre_begin, int pre_len,
             const OrderItem* orig_ordering, int orig_len,
             int depth,
             int64_t min_offset,
             int min_preorder_idx) {
    if (nodes_remaining <= 0) return 2;
    --nodes_remaining;
    ++total_nodes;
    const uint64_t time_mask = (n >= 512) ? 63ULL : 1023ULL;
    if ((static_cast<uint64_t>(total_nodes) & time_mask) == 0) {
      double el = std::chrono::duration<double>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
      if (el >= timeout_s) {
        timed_out = true;
        return 3;
      }
    }

    auto& ordering = depth_orderings[depth];
    ordering.clear();
    int64_t min_height = std::numeric_limits<int64_t>::max();
    for (int i = 0; i < orig_len; ++i) {
      int pidx = orig_ordering[i].preorder_idx;
      int b = sub_buf_pool[pre_begin + pidx];
      if (assignment[b] != kNoOffset) continue;
      int64_t off = min_offsets[b];
      ordering.push_back({off, pidx});
      int64_t h = off + buf_size[b];
      if (h < min_height) min_height = h;
    }
    if (ordering.empty()) {
      for (int i = 0; i < pre_len; ++i) {
        int b = sub_buf_pool[pre_begin + i];
        if (assignment[b] != kNoOffset) solution[b] = assignment[b];
      }
      return 0;
    }

    // Exact global offset upper bound U = min_{s: total>0} (capacity - total)
    int64_t max_allowed_offset = capacity;
    int tight_sec = -1;
    int64_t tight_sec_floor = -1;
    for (int s = s_lo; s < s_hi; ++s) {
      int64_t tot = sec_data[s].total;
      if (tot > 0) {
        int64_t u = capacity - tot;
        if (u < max_allowed_offset ||
            (u == max_allowed_offset && sec_data[s].floor > tight_sec_floor)) {
          max_allowed_offset = u;
          tight_sec = s;
          tight_sec_floor = sec_data[s].floor;
        }
      }
    }
    if (min_offset > max_allowed_offset) {
      if (tight_sec >= 0) sec_fail_weight[tight_sec] += 1.0;
      ++zero_slack_prunes;
      return 1;
    }

    // Exact Zero-Slack Canonical Cutoff (sound whenever !has_gaps && !has_zero_size)
    int max_pidx_at_u = std::numeric_limits<int>::max();
    if (use_zero_slack_cutoff && tight_sec >= 0 &&
        (min_offset == max_allowed_offset || tight_sec_floor == max_allowed_offset)) {
      int best_pidx = -1;
      for (int u : sd.sections[tight_sec]) {
        if (assignment[u] != kNoOffset) continue;
        if (min_offsets[u] == max_allowed_offset) {
          int upidx = buf_cur_pidx[u];
          if (min_offset == max_allowed_offset && upidx < min_preorder_idx) continue;
          if (upidx > best_pidx) best_pidx = upidx;
        }
      }
      if (best_pidx < 0) {
        sec_fail_weight[tight_sec] += 1.0;
        ++zero_slack_prunes;
        return 1;
      }
      max_pidx_at_u = best_pidx;
    }

    std::sort(ordering.begin(), ordering.end(),
              [](const OrderItem& a, const OrderItem& b) {
                if (a.offset != b.offset) return a.offset < b.offset;
                return a.preorder_idx < b.preorder_idx;
              });

    const int ord_sz = static_cast<int>(ordering.size());
    for (int idx = 0; idx < ord_sz; ++idx) {
      int64_t offset = ordering[idx].offset;
      int pidx = ordering[idx].preorder_idx;
      if (offset >= min_height || offset > max_allowed_offset) break;
      if (offset == max_allowed_offset && pidx > max_pidx_at_u) {
        ++zero_slack_prunes;
        break;
      }
      if (offset < min_offset || (offset == min_offset && pidx < min_preorder_idx)) continue;

      int b = sub_buf_pool[pre_begin + pidx];
      if (buf_fixed[b] >= 0 && offset > buf_fixed[b]) continue;

      int64_t b_size = buf_size[b];
      if (offset + b_size > capacity) continue;

      const auto& b_spans = sd.buf_spans[b];
      bool quick_fail = false;
      int fail_sec = -1;
      for (const auto& sp : b_spans) {
        int64_t new_floor = offset + sp.w_hi;
        int64_t delta = sp.w_hi - sp.w_lo;
        for (int s = sp.lo; s < sp.hi; ++s) {
          if (new_floor + (sec_data[s].total - delta) > capacity) {
            quick_fail = true;
            fail_sec = s;
            break;
          }
        }
        if (quick_fail) break;
      }
      if (quick_fail) {
        sec_fail_weight[fail_sec] += 1.0;
        continue;
      }

      assignment[b] = offset;
      size_t off_mark = off_trail.size();
      size_t sec_mark_pos = sec_trail.size();
      affected_secs.clear();
      ++sec_mark_gen;
      if (sec_mark_gen == 0) {
        std::fill(sec_mark.begin(), sec_mark.end(), 0);
        sec_mark_gen = 1;
      }

      bool hatless = true;
      bool ok = true;
      for (const auto& edge : sd.overlaps[b]) {
        int other = edge.other;
        if (assignment[other] != kNoOffset) continue;
        hatless = false;
        int64_t h = offset + edge.eff_size;
        if (min_offsets[other] < h) {
          int64_t al = buf_align[other];
          if (al > 1) {
            int64_t rem = h % al;
            if (rem > 0) h += (al - rem);
          }
          if (h + buf_size[other] > capacity ||
              (buf_fixed[other] >= 0 && h > buf_fixed[other])) {
            ok = false;
            ++overflow_prunes;
            if (!sd.buf_spans[other].empty()) {
              sec_fail_weight[sd.buf_spans[other].front().lo] += 1.0;
            }
            break;
          }
          off_trail.push_back({other, min_offsets[other]});
          min_offsets[other] = h;
          for (const auto& osp : sd.buf_spans[other]) {
            for (int s = osp.lo; s < osp.hi; ++s) {
              if (sec_mark[s] != sec_mark_gen) {
                sec_mark[s] = sec_mark_gen;
                affected_secs.push_back(s);
              }
            }
          }
        }
      }

      bool sec_updated = false;
      if (ok) {
        sec_updated = true;
        for (const auto& sp : b_spans) {
          int64_t new_floor = offset + sp.w_hi;
          int64_t delta = sp.w_hi - sp.w_lo;
          for (int s = sp.lo; s < sp.hi; ++s) {
            sec_trail.push_back({s, sec_data[s].floor});
            sec_data[s].floor = new_floor;
            sec_data[s].total -= delta;
          }
        }
        for (int s : affected_secs) {
          int64_t m_off = std::numeric_limits<int64_t>::max();
          for (int other : sd.sections[s]) {
            if (assignment[other] == kNoOffset) {
              if (min_offsets[other] < m_off) m_off = min_offsets[other];
            }
          }
          if (m_off != std::numeric_limits<int64_t>::max() && sec_data[s].floor < m_off) {
            sec_trail.push_back({s, sec_data[s].floor});
            sec_data[s].floor = m_off;
          }
          if (sec_data[s].floor + sec_data[s].total > capacity) {
            ok = false;
            sec_fail_weight[s] += 1.0;
            break;
          }
        }
      }

      int status = 1;
      if (ok) {
        solution[b] = offset;
        auto& cutpoints = depth_cutpoints[depth];
        cutpoints.clear();
        auto [hlo, hhi] = sd.buf_hull[b];
        for (int s = hlo; s + 1 < hhi; ++s) {
          if (--cuts[s] == 0) cutpoints.push_back(s + 1);
        }
        if (cutpoints.empty()) {
          status = search(s_lo, s_hi, pre_begin, pre_len,
                          ordering.data(), ord_sz, depth + 1, offset, pidx);
        } else {
          auto& parts = depth_subparts[depth];
          parts.clear();
          size_t buf_pool_mark = sub_buf_pool.size();
          size_t ord_pool_mark = sub_ord_pool.size();
          int prev = s_lo;
          cutpoints.push_back(s_hi);
          bool cached_fail = false;
          for (int cp : cutpoints) {
            int plo = prev, phi = cp;
            prev = cp;
            int b_begin = static_cast<int>(sub_buf_pool.size());
            for (int i = 0; i < pre_len; ++i) {
              int other = sub_buf_pool[pre_begin + i];
              if (assignment[other] != kNoOffset) continue;
              auto [olo, ohi] = sd.buf_hull[other];
              if (!(ohi <= plo || phi <= olo)) sub_buf_pool.push_back(other);
            }
            int b_end = static_cast<int>(sub_buf_pool.size());
            if (b_begin == b_end) continue;
            uint64_t h = hash_subpart(plo, phi, sub_buf_pool.data() + b_begin, b_end - b_begin);
            if (failed_subparts.contains(h)) {
              ++nogood_hits;
              cached_fail = true;
              break;
            }
            double wsum = 0.0;
            for (int s = plo; s < phi; ++s) wsum += sec_fail_weight[s];
            parts.push_back({plo, phi, b_begin, b_end,
                             wsum / static_cast<double>(b_end - b_begin), h});
          }
          if (cached_fail) {
            status = 1;
          } else {
            if (parts.size() > 1) {
              std::sort(parts.begin(), parts.end(),
                        [](const SubPartMeta& a, const SubPartMeta& b) {
                          return a.score > b.score;
                        });
            }
            status = 0;
            for (auto& sp : parts) {
              int sub_len = sp.buf_end - sp.buf_begin;
              if (use_subpart_resort) {
                sort_preordering_slice(sub_buf_pool.data() + sp.buf_begin, sub_len, active_mode);
              }
              int o_begin = static_cast<int>(sub_ord_pool.size());
              for (int k = 0; k < sub_len; ++k) {
                int ub = sub_buf_pool[sp.buf_begin + k];
                sub_ord_pool.push_back({min_offsets[ub], k});
                buf_cur_pidx[ub] = k;
              }
              int sub_st = search(sp.plo, sp.phi,
                                  sp.buf_begin, sub_len,
                                  sub_ord_pool.data() + o_begin, sub_len,
                                  depth + 1, 0, 0);
              sub_ord_pool.resize(o_begin);
              if (sub_st != 0) {
                if (sub_st == 1) failed_subparts.insert(sp.hash);
                status = sub_st;
                break;
              }
            }
            for (int i = 0; i < pre_len; ++i) {
              buf_cur_pidx[sub_buf_pool[pre_begin + i]] = i;
            }
          }
          sub_buf_pool.resize(buf_pool_mark);
          sub_ord_pool.resize(ord_pool_mark);
        }
        for (int s = hlo; s + 1 < hhi; ++s) cuts[s]++;
      }

      if (sec_updated) {
        for (size_t k = sec_trail.size(); k > sec_mark_pos; --k) {
          sec_data[sec_trail[k - 1].s].floor = sec_trail[k - 1].old_floor;
        }
        sec_trail.resize(sec_mark_pos);
        for (const auto& sp : b_spans) {
          int64_t delta = sp.w_hi - sp.w_lo;
          for (int s = sp.lo; s < sp.hi; ++s) sec_data[s].total += delta;
        }
      }
      for (size_t k = off_trail.size(); k > off_mark; --k) {
        min_offsets[off_trail[k - 1].b] = off_trail[k - 1].old_min;
      }
      off_trail.resize(off_mark);
      assignment[b] = kNoOffset;

      if (status != 1) return status;
      if (hatless) break;
    }

    ++backtracks;
    return 1;
  }

  bool run_single_mode(int mode, int64_t budget, int& out_st) {
    active_mode = mode;
    reset_state();
    nodes_remaining = budget;

    std::vector<std::pair<int, int>> init_parts;
    int prev = 0;
    for (int s = 0; s + 1 < num_sections; ++s) {
      if (cuts[s] == 0) {
        init_parts.push_back({prev, s + 1});
        prev = s + 1;
      }
    }
    if (prev < num_sections) {
      init_parts.push_back({prev, num_sections});
    }

    std::vector<std::pair<int64_t, int>> part_order;
    part_order.reserve(init_parts.size());
    for (int pi = 0; pi < static_cast<int>(init_parts.size()); ++pi) {
      int64_t peak = 0;
      for (int s = init_parts[pi].first; s < init_parts[pi].second; ++s) {
        if (sec_data[s].total > peak) peak = sec_data[s].total;
      }
      part_order.push_back({peak, pi});
    }
    std::sort(part_order.begin(), part_order.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    out_st = 0;
    for (const auto& [peak, pi] : part_order) {
      auto [plo, phi] = init_parts[pi];
      sub_buf_pool.clear();
      sub_ord_pool.clear();
      for (int b = 0; b < n; ++b) {
        auto [blo, bhi] = sd.buf_hull[b];
        if (!(bhi <= plo || phi <= blo)) {
          sub_buf_pool.push_back(b);
        }
      }
      int sub_len = static_cast<int>(sub_buf_pool.size());
      if (sub_len == 0) continue;
      sort_preordering_slice(sub_buf_pool.data(), sub_len, mode);
      for (int i = 0; i < sub_len; ++i) buf_cur_pidx[sub_buf_pool[i]] = i;
      std::vector<OrderItem> init_ord(sub_len);
      for (int i = 0; i < sub_len; ++i) {
        init_ord[i] = {min_offsets[sub_buf_pool[i]], i};
      }
      int st = search(plo, phi, 0, sub_len, init_ord.data(), sub_len, 0, 0, 0);
      if (st != 0) {
        out_st = st;
        return false;
      }
    }
    winning_mode = mode;
    return true;
  }

  // Returns: 0 = SOLVED, 1 = INFEASIBLE, 3 = TIMEOUT
  int solve(double time_limit_s, int forced_mode = -1) {
    timeout_s = time_limit_s;
    t0 = std::chrono::steady_clock::now();
    timed_out = false;
    total_nodes = 0;
    backtracks = 0;
    nogood_hits = 0;
    zero_slack_prunes = 0;
    overflow_prunes = 0;
    failed_subparts.clear();

    if (n == 0) return 0;
    if (!precheck_feasible()) return 1;
    if (timeout_s <= 0.0) {
      timed_out = true;
      return 3;
    }

    if (forced_mode >= 0) {
      int st = 1;
      if (run_single_mode(forced_mode, std::numeric_limits<int64_t>::max() / 2, st)) {
        return 0;
      }
      return (st == 3 || timed_out) ? 3 : 1;
    }

    int64_t budget = std::max<int64_t>(256, n * 2);
    for (int round = 0; !timed_out; ++round) {
      int num_modes = (round == 0) ? 3 : 5;
      for (int mode = 0; mode < num_modes && !timed_out; ++mode) {
        int st = 1;
        if (run_single_mode(mode, budget, st)) return 0;
        if (st == 1) return 1;  // proven infeasible
        if (st == 3) return 3;  // timeout
      }
      budget *= 2;
    }
    return 3;
  }

  Solution extract_solution() const {
    Solution sol;
    sol.offsets = solution;
    int64_t h = 0;
    for (int i = 0; i < n; ++i) {
      if (sol.offsets[i] + buf_size[i] > h) h = sol.offsets[i] + buf_size[i];
    }
    sol.height = h;
    return sol;
  }
};

struct SolveReport {
  int status = 1;  // 0 = SOLVED, 1 = INFEASIBLE, 3 = TIMEOUT
  bool optimal = false;
  Solution solution;
  double elapsed_ms = 0.0;
  int64_t total_nodes = 0;
  int64_t zero_slack_prunes = 0;
  int64_t overflow_prunes = 0;
  int64_t nogood_hits = 0;
  int winning_mode = -1;
  int bs_iters = 0;
};

static inline int64_t align_up_val(int64_t x, int64_t a) {
  if (a <= 1) return x;
  int64_t r = x % a;
  return (r == 0) ? x : (x + (a - r));
}

// Fast multi-order 2D strip-packing greedy incumbent (exact overlap adjacency, alignment, fixed offsets).
// Returns best feasible layout with height <= cap_limit, or std::nullopt if none fits or gaps exist.
static std::optional<Solution> solve_greedy_incumbent(const Problem& problem,
                                                      const SweepData& sd,
                                                      int64_t cap_limit,
                                                      int64_t lower_bound,
                                                      double budget_s) {
  if (sd.has_gaps) return std::nullopt;
  const int n = static_cast<int>(problem.buffers.size());
  if (n == 0) {
    Solution s;
    s.height = 0;
    return s;
  }

  auto t_g0 = std::chrono::steady_clock::now();

  // Precompute max section load per buffer for peak-first ordering
  std::vector<int64_t> sec_load(sd.num_sections, 0);
  for (int s = 0; s < sd.num_sections; ++s) {
    int64_t tot = 0;
    for (int b : sd.sections[s]) tot += problem.buffers[b].size;
    sec_load[s] = tot;
  }
  std::vector<int64_t> buf_peak(n, 0);
  for (int s = 0; s < sd.num_sections; ++s) {
    int64_t sl = sec_load[s];
    for (int b : sd.sections[s]) {
      if (sl > buf_peak[b]) buf_peak[b] = sl;
    }
  }

  // Validate fixed-offset buffers once
  std::vector<int> fixed_ids;
  std::vector<int> free_ids;
  fixed_ids.reserve(n);
  free_ids.reserve(n);
  for (int i = 0; i < n; ++i) {
    const auto& b = problem.buffers[i];
    if (b.offset) {
      int64_t off = *b.offset;
      if (off < 0 || off + b.size > cap_limit) return std::nullopt;
      if (b.alignment > 1 && (off % b.alignment != 0)) return std::nullopt;
      fixed_ids.push_back(i);
    } else {
      free_ids.push_back(i);
    }
  }
  // Check pairwise fixed-offset overlaps
  if (!fixed_ids.empty()) {
    std::vector<char> is_fixed(n, 0);
    for (int u : fixed_ids) is_fixed[u] = 1;
    for (int u : fixed_ids) {
      int64_t u_lo = *problem.buffers[u].offset;
      int64_t u_hi = u_lo + problem.buffers[u].size;
      for (const auto& e : sd.overlaps[u]) {
        int v = e.other;
        if (v > u && is_fixed[v]) {
          int64_t v_lo = *problem.buffers[v].offset;
          int64_t v_hi = v_lo + problem.buffers[v].size;
          if (u_lo < v_hi && v_lo < u_hi) return std::nullopt;
        }
      }
    }
  }

  std::optional<Solution> best;
  int64_t best_h = cap_limit + 1;
  std::vector<int64_t> offsets(n, -1);
  std::vector<std::pair<int64_t, int64_t>> ivs;
  ivs.reserve(256);

  // 6 complementary heuristics: (order_kind, best_fit)
  // order_kind: 0=size_desc, 1=area_desc, 2=peak_load_desc, 3=start_asc
  const std::pair<int, bool> strategies[6] = {
      {0, false}, {0, true}, {1, false}, {1, true}, {2, true}, {3, false}};

  std::vector<int> order = free_ids;
  for (int si = 0; si < 6; ++si) {
    if (si > 0) {
      double el = std::chrono::duration<double>(
                      std::chrono::steady_clock::now() - t_g0)
                      .count();
      if (el >= budget_s) break;
    }
    int okind = strategies[si].first;
    bool best_fit = strategies[si].second;

    std::sort(order.begin(), order.end(), [&](int a, int b) {
      const auto& ba = problem.buffers[a];
      const auto& bb = problem.buffers[b];
      if (okind == 0) {
        if (ba.size != bb.size) return ba.size > bb.size;
        int64_t wa = ba.lifespan.upper - ba.lifespan.lower;
        int64_t wb = bb.lifespan.upper - bb.lifespan.lower;
        if (wa != wb) return wa > wb;
      } else if (okind == 1) {
        int64_t aa = ba.area();
        int64_t ab = bb.area();
        if (aa != ab) return aa > ab;
        if (ba.size != bb.size) return ba.size > bb.size;
      } else if (okind == 2) {
        if (buf_peak[a] != buf_peak[b]) return buf_peak[a] > buf_peak[b];
        if (ba.size != bb.size) return ba.size > bb.size;
      } else {
        if (ba.lifespan.lower != bb.lifespan.lower)
          return ba.lifespan.lower < bb.lifespan.lower;
        if (ba.size != bb.size) return ba.size > bb.size;
      }
      return a < b;
    });

    std::fill(offsets.begin(), offsets.end(), -1);
    int64_t cur_h = 0;
    for (int u : fixed_ids) {
      offsets[u] = *problem.buffers[u].offset;
      int64_t top = offsets[u] + problem.buffers[u].size;
      if (top > cur_h) cur_h = top;
    }

    bool ok = true;
    for (int u : order) {
      const auto& bu = problem.buffers[u];
      int64_t sz = bu.size;
      int64_t al = bu.alignment;
      if (sz == 0) {
        offsets[u] = 0;
        continue;
      }
      ivs.clear();
      for (const auto& e : sd.overlaps[u]) {
        int v = e.other;
        if (offsets[v] >= 0 && problem.buffers[v].size > 0) {
          ivs.push_back({offsets[v], offsets[v] + problem.buffers[v].size});
        }
      }
      int64_t chosen = 0;
      if (!ivs.empty()) {
        std::sort(ivs.begin(), ivs.end());
        int64_t cur = 0;
        if (!best_fit) {
          bool placed = false;
          for (const auto& iv : ivs) {
            int64_t cand = align_up_val(cur, al);
            if (cand + sz <= iv.first) {
              chosen = cand;
              placed = true;
              break;
            }
            if (iv.second > cur) cur = iv.second;
          }
          if (!placed) chosen = align_up_val(cur, al);
        } else {
          bool found_gap = false;
          int64_t best_waste = std::numeric_limits<int64_t>::max();
          int64_t best_off = 0;
          for (const auto& iv : ivs) {
            int64_t cand = align_up_val(cur, al);
            if (cand + sz <= iv.first) {
              int64_t waste = iv.first - (cand + sz);
              if (!found_gap || waste < best_waste ||
                  (waste == best_waste && cand < best_off)) {
                found_gap = true;
                best_waste = waste;
                best_off = cand;
              }
            }
            if (iv.second > cur) cur = iv.second;
          }
          chosen = found_gap ? best_off : align_up_val(cur, al);
        }
      }
      int64_t top = chosen + sz;
      if (top >= best_h) {
        ok = false;
        break;
      }
      offsets[u] = chosen;
      if (top > cur_h) cur_h = top;
    }

    if (ok && cur_h < best_h) {
      best_h = cur_h;
      Solution sol;
      sol.offsets = offsets;
      sol.height = cur_h;
      best = std::move(sol);
      if (best_h <= lower_bound) break;  // Proven exact 0% fragmentation optimum!
    }
  }
  return best;
}

static SolveReport solve_problem(const Problem& problem, double timeout_s,
                                 bool minimize_capacity, int forced_mode = -1) {
  auto t_start = std::chrono::steady_clock::now();
  SweepData sd = run_sweep(problem);
  SolveReport rep;

  if (!minimize_capacity) {
    CanonicalSolverV3 solver(problem, sd, problem.capacity);
    rep.status = solver.solve(timeout_s, forced_mode);
    rep.total_nodes = solver.total_nodes;
    rep.zero_slack_prunes = solver.zero_slack_prunes;
    rep.overflow_prunes = solver.overflow_prunes;
    rep.nogood_hits = solver.nogood_hits;
    rep.winning_mode = solver.winning_mode;
    if (rep.status == 0) {
      rep.solution = solver.extract_solution();
    } else if (rep.status == 3 && forced_mode < 0) {
      auto g = solve_greedy_incumbent(problem, sd, problem.capacity,
                                      sd.peak_section_total, 0.25);
      if (g) {
        rep.status = 0;
        rep.solution = std::move(*g);
        rep.winning_mode = -2;
      }
    }
    rep.elapsed_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t_start)
                         .count();
    return rep;
  }

  // Exact lower bound for binary search: max(peak_section_total, max_i(fixed_offset + size), max_i(size))
  int64_t lo = sd.peak_section_total;
  for (const auto& b : problem.buffers) {
    if (b.size > lo) lo = b.size;
    if (b.offset && (*b.offset + b.size > lo)) lo = *b.offset + b.size;
  }
  int64_t hi = problem.capacity;
  if (lo > hi) {
    rep.status = 1;
    rep.elapsed_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t_start)
                         .count();
    return rep;
  }

  auto remaining_s = [&]() -> double {
    double el = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t_start)
                    .count();
    return std::max(0.0, timeout_s - el);
  };

  // Warm-start with fast multi-order greedy incumbent (guarantees anytime feasibility & tightens hi)
  bool have_sol = false;
  if (forced_mode < 0 && !sd.has_gaps) {
    double g_budget = std::min(0.5, std::max(0.05, remaining_s() * 0.25));
    auto g = solve_greedy_incumbent(problem, sd, hi, lo, g_budget);
    if (g) {
      have_sol = true;
      rep.solution = std::move(*g);
      rep.winning_mode = -2;
      hi = rep.solution.height - 1;
      if (rep.solution.height == lo) {
        rep.status = 0;
        rep.optimal = true;
        rep.elapsed_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t_start)
                             .count();
        return rep;
      }
    }
  }

  // If greedy didn't already give a feasible incumbent at <= problem.capacity, probe hi with exact solver
  if (!have_sol) {
    rep.bs_iters++;
    CanonicalSolverV3 solver(problem, sd, hi);
    int st = solver.solve(remaining_s(), forced_mode);
    rep.total_nodes += solver.total_nodes;
    rep.zero_slack_prunes += solver.zero_slack_prunes;
    rep.overflow_prunes += solver.overflow_prunes;
    rep.nogood_hits += solver.nogood_hits;
    if (st == 0) {
      have_sol = true;
      rep.solution = solver.extract_solution();
      rep.winning_mode = solver.winning_mode;
      hi = rep.solution.height - 1;
    } else {
      rep.status = st;
      rep.elapsed_ms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - t_start)
                           .count();
      return rep;
    }
  }

  // Next, try exact lower bound lo with a bounded optimistic slice so an unsolvable/hard lo
  // cannot starve binary search over [lo, hi].
  bool any_timeout = false;
  if (lo <= hi && remaining_s() > 0.02) {
    rep.bs_iters++;
    double lo_budget = std::min(remaining_s() * 0.20, 0.25);
    CanonicalSolverV3 solver(problem, sd, lo);
    int st = solver.solve(lo_budget, forced_mode);
    rep.total_nodes += solver.total_nodes;
    rep.zero_slack_prunes += solver.zero_slack_prunes;
    rep.overflow_prunes += solver.overflow_prunes;
    rep.nogood_hits += solver.nogood_hits;
    if (st == 0) {
      rep.solution = solver.extract_solution();
      rep.winning_mode = solver.winning_mode;
      rep.status = 0;
      rep.optimal = true;
      rep.elapsed_ms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - t_start)
                           .count();
      return rep;
    } else if (st == 1) {
      lo = lo + 1;
    } else {
      // Optimistic lo probe timed out: keep going with binary search over [lo + 1, hi]
      any_timeout = true;
      lo = lo + 1;
    }
  }

  // Time-sliced binary search: if a mid probe times out, treat mid as too tight for the
  // slice budget and search the upper half [mid + 1, hi] while time remains.
  while (lo <= hi && remaining_s() > 0.02) {
    int64_t mid = lo + (hi - lo) / 2;
    rep.bs_iters++;
    double rem = remaining_s();
    double slice = (hi - lo <= 1) ? rem : std::min(rem, std::max(0.15, rem * 0.45));
    CanonicalSolverV3 solver(problem, sd, mid);
    int st = solver.solve(slice, forced_mode);
    rep.total_nodes += solver.total_nodes;
    rep.zero_slack_prunes += solver.zero_slack_prunes;
    rep.overflow_prunes += solver.overflow_prunes;
    rep.nogood_hits += solver.nogood_hits;
    if (st == 0) {
      rep.solution = solver.extract_solution();
      rep.winning_mode = solver.winning_mode;
      hi = rep.solution.height - 1;
    } else if (st == 1) {
      lo = mid + 1;
    } else {
      any_timeout = true;
      lo = mid + 1;
    }
  }

  rep.status = have_sol ? 0 : 3;
  rep.optimal = have_sol && !any_timeout && (lo > hi);
  rep.elapsed_ms = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t_start)
                       .count();
  return rep;
}

}  // namespace fast_minimalloc

static double parse_duration_s(const std::string& s) {
  if (s.empty()) return 5.0;
  if (s.size() >= 2 && s.substr(s.size() - 2) == "ms") {
    return std::stod(s.substr(0, s.size() - 2)) / 1000.0;
  }
  if (s.back() == 's') return std::stod(s.substr(0, s.size() - 1));
  if (s.back() == 'm') return std::stod(s.substr(0, s.size() - 1)) * 60.0;
  return std::stod(s);
}

int main(int argc, char** argv) {
  std::string input_path;
  std::string output_path;
  int64_t capacity = -1;
  double timeout_s = 1e9;
  bool do_validate = false;
  bool minimize_cap = false;
  bool json_out = false;
  int forced_mode = -1;

  std::vector<std::string> pos;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next_val = [&](const std::string& flag) -> std::string {
      auto eq = a.find('=');
      if (eq != std::string::npos) return a.substr(eq + 1);
      if (i + 1 < argc) return argv[++i];
      std::cerr << "Missing value for " << flag << "\n";
      std::exit(1);
    };
    if (a == "--input" || a.rfind("--input=", 0) == 0) input_path = next_val("--input");
    else if (a == "--output" || a.rfind("--output=", 0) == 0) output_path = next_val("--output");
    else if (a == "--capacity" || a.rfind("--capacity=", 0) == 0) capacity = std::stoll(next_val("--capacity"));
    else if (a == "--timeout" || a.rfind("--timeout=", 0) == 0) timeout_s = parse_duration_s(next_val("--timeout"));
    else if (a == "--mode" || a.rfind("--mode=", 0) == 0) forced_mode = std::stoi(next_val("--mode"));
    else if (a == "--validate" || a == "--validate=true") do_validate = true;
    else if (a == "--validate=false") do_validate = false;
    else if (a == "--minimize_capacity" || a == "--minimize_capacity=true") minimize_cap = true;
    else if (a == "--minimize_capacity=false") minimize_cap = false;
    else if (a == "--json") json_out = true;
    else if (a == "-h" || a == "--help") {
      std::cout << "Usage: fast_minimalloc --input <csv> --capacity <bytes> [--output <csv>] "
                   "[--timeout <dur>] [--minimize_capacity] [--validate] [--json]\n";
      return 0;
    } else {
      pos.push_back(a);
    }
  }
  if (input_path.empty() && !pos.empty()) input_path = pos[0];
  if (capacity < 0 && pos.size() >= 2) capacity = std::stoll(pos[1]);
  if (timeout_s >= 1e8 && pos.size() >= 3) timeout_s = parse_duration_s(pos[2]);

  if (input_path.empty() || capacity < 0) {
    std::cerr << "Error: --input and --capacity are required.\n";
    return 1;
  }

  std::ifstream ifs(input_path);
  if (!ifs) {
    std::cerr << "Error: cannot open " << input_path << "\n";
    return 1;
  }
  std::string csv((std::istreambuf_iterator<char>(ifs)),
                  (std::istreambuf_iterator<char>()));

  fast_minimalloc::Problem problem;
  std::string err;
  if (!fast_minimalloc::from_csv(csv, problem, err)) {
    std::cerr << "CSV parse error: " << err << "\n";
    return 1;
  }
  problem.capacity = capacity;

  auto rep = fast_minimalloc::solve_problem(problem, timeout_s, minimize_cap, forced_mode);

  std::string val_status = "SKIP";
  bool ok = (rep.status == 0);
  if (ok && do_validate) {
    val_status = fast_minimalloc::validate(problem, rep.solution);
    if (val_status != "GOOD") ok = false;
  }

  if (ok && !output_path.empty()) {
    std::ofstream ofs(output_path);
    ofs << fast_minimalloc::to_csv(problem, &rep.solution);
  }

  const char* st_str = (rep.status == 0) ? "SOLVED" : (rep.status == 1 ? "INFEASIBLE" : "TIMEOUT");
  if (json_out) {
    std::cout << std::fixed << std::setprecision(3)
              << "{\"status\":\"" << st_str << "\""
              << ",\"optimal\":" << (rep.optimal ? "true" : "false")
              << ",\"height\":" << (rep.status == 0 ? rep.solution.height : -1)
              << ",\"elapsed_ms\":" << rep.elapsed_ms
              << ",\"nodes\":" << rep.total_nodes
              << ",\"mode\":" << rep.winning_mode
              << ",\"bs_iters\":" << rep.bs_iters
              << ",\"zs_prunes\":" << rep.zero_slack_prunes
              << ",\"nogood_hits\":" << rep.nogood_hits
              << ",\"validate\":\"" << val_status << "\"}\n";
  } else {
    std::cout << std::fixed << std::setprecision(2)
              << st_str
              << " height=" << (rep.status == 0 ? rep.solution.height : -1)
              << " time=" << rep.elapsed_ms << "ms"
              << " mode=" << rep.winning_mode
              << " nodes=" << rep.total_nodes
              << " bs_iters=" << rep.bs_iters
              << " opt=" << (rep.optimal ? "1" : "0")
              << " val=" << val_status
              << "\n";
  }
  return ok ? 0 : (rep.status == 1 ? 3 : 2);
}
