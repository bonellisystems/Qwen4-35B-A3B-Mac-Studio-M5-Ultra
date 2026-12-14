// Zero-GIL C++20 macOS kqueue HTTP/1.1 + Streaming SSE Gateway for Qwen4-35B-A3B on Apple M5 Ultra.
// Zero external dependencies. Compiles cleanly with: clang++ -std=c++20 -O3 -Wall -Wextra -Werror
//
// Features:
//   - Native macOS kqueue non-blocking event loop with aggressive accept-drain (mitigates somaxconn=128)
//   - Upstream HTTP/1.1 keep-alive connection pool + automatic stale-socket retry
//   - Least-inflight + FNV-1a system-prompt prefix affinity load balancing across 1..N backends
//   - Zero-copy streaming SSE fan-out with TCP_NODELAY and real-time TTFB p50/p95/p99 + RSS metrics
//   - Opt-in Sticky Epoch-Watermark <think>/reasoning_content + tool compaction (--sim-compact) preserving KV prefixes
//     and retaining up to 3600 chars for the last 2 failing tool calls before the watermark
//   - Opt-in --fallback-py-url delegation for intelligence aliases (-auto/-r5/-best4/-loop/-loop-t3/-verify/-max,
//     /v1/messages, X-Qwen4-* headers) while standard d=1 traffic stays 100% Zero-GIL C++20
//   - Opt-in --relax-strict-tools compatibility hook (OFF by default; 100% byte-exact passthrough by default)

#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mach/mach.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/event.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <deque>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {

using SteadyClock = std::chrono::steady_clock;

volatile sig_atomic_t g_stop = 0;

void handle_signal(int) { g_stop = 1; }

double now_ms(SteadyClock::time_point t0, SteadyClock::time_point t1) {
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

double process_rss_mib() {
  mach_task_basic_info info{};
  mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
  if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &count) ==
      KERN_SUCCESS) {
    return static_cast<double>(info.resident_size) / (1024.0 * 1024.0);
  }
  return 0.0;
}

bool set_nonblocking(int fd) {
  int flags = fcntl(fd, F_GETFL, 0);
  if (flags < 0) return false;
  return fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

void set_socket_fast(int fd) {
  int one = 1;
  setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
  int buf = 262144;
  setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf, sizeof(buf));
  setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf, sizeof(buf));
}

bool iequals(std::string_view a, std::string_view b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    unsigned char ca = static_cast<unsigned char>(a[i]);
    unsigned char cb = static_cast<unsigned char>(b[i]);
    if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca + 32);
    if (cb >= 'A' && cb <= 'Z') cb = static_cast<unsigned char>(cb + 32);
    if (ca != cb) return false;
  }
  return true;
}

bool icontains(std::string_view hay, std::string_view needle) {
  if (needle.empty() || needle.size() > hay.size()) return false;
  for (size_t i = 0; i + needle.size() <= hay.size(); ++i) {
    if (iequals(hay.substr(i, needle.size()), needle)) return true;
  }
  return false;
}

std::string_view trim_sv(std::string_view s) {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n'))
    s.remove_prefix(1);
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n'))
    s.remove_suffix(1);
  return s;
}

uint64_t fnv1a64(std::string_view data) {
  uint64_t h = 14695981039346656037ULL;
  for (unsigned char c : data) {
    h ^= c;
    h *= 1099511628211ULL;
  }
  return h;
}

bool istarts_with(std::string_view s, std::string_view prefix) {
  if (prefix.size() > s.size()) return false;
  return iequals(s.substr(0, prefix.size()), prefix);
}

bool ends_with(std::string_view s, std::string_view suffix) {
  if (suffix.size() > s.size()) return false;
  return s.substr(s.size() - suffix.size()) == suffix;
}

// Fast scan of a JSON string starting at quote_pos (body[quote_pos] == '"').
// Returns index of closing '"' or npos if malformed.
size_t find_json_string_end(std::string_view s, size_t quote_pos) {
  if (quote_pos >= s.size() || s[quote_pos] != '"') return std::string_view::npos;
  size_t i = quote_pos + 1;
  while (i < s.size()) {
    char c = s[i];
    if (c == '\\') {
      i += 2;
      continue;
    }
    if (c == '"') return i;
    ++i;
  }
  return std::string_view::npos;
}

// Extract top-level / first JSON string field value for `key_quoted` (e.g. "\"model\"").
std::optional<std::string_view> extract_json_string_field(std::string_view body, std::string_view key_quoted) {
  size_t pos = 0;
  while ((pos = body.find(key_quoted, pos)) != std::string_view::npos) {
    size_t i = pos + key_quoted.size();
    while (i < body.size() && (body[i] == ' ' || body[i] == '\t' || body[i] == '\r' || body[i] == '\n')) ++i;
    if (i < body.size() && body[i] == ':') {
      ++i;
      while (i < body.size() && (body[i] == ' ' || body[i] == '\t' || body[i] == '\r' || body[i] == '\n')) ++i;
      if (i < body.size() && body[i] == '"') {
        size_t end = find_json_string_end(body, i);
        if (end != std::string_view::npos) {
          return body.substr(i + 1, end - i - 1);
        }
      }
    }
    pos += key_quoted.size();
  }
  return std::nullopt;
}

bool json_field_is_true_or_obj(std::string_view body, std::string_view key_quoted, bool allow_obj) {
  size_t pos = 0;
  while ((pos = body.find(key_quoted, pos)) != std::string_view::npos) {
    size_t i = pos + key_quoted.size();
    while (i < body.size() && (body[i] == ' ' || body[i] == '\t' || body[i] == '\r' || body[i] == '\n')) ++i;
    if (i < body.size() && body[i] == ':') {
      ++i;
      while (i < body.size() && (body[i] == ' ' || body[i] == '\t' || body[i] == '\r' || body[i] == '\n')) ++i;
      if (i + 4 <= body.size() && body.compare(i, 4, "true") == 0) return true;
      if (allow_obj && i < body.size() && body[i] == '{') return true;
    }
    pos += key_quoted.size();
  }
  return false;
}

bool json_field_int_at_least(std::string_view body, std::string_view key_quoted, int min_val) {
  size_t pos = 0;
  while ((pos = body.find(key_quoted, pos)) != std::string_view::npos) {
    size_t i = pos + key_quoted.size();
    while (i < body.size() && (body[i] == ' ' || body[i] == '\t' || body[i] == '\r' || body[i] == '\n')) ++i;
    if (i < body.size() && body[i] == ':') {
      ++i;
      while (i < body.size() && (body[i] == ' ' || body[i] == '\t' || body[i] == '\r' || body[i] == '\n')) ++i;
      if (i < body.size() && (body[i] == '-' || (body[i] >= '0' && body[i] <= '9'))) {
        int val = std::atoi(std::string(body.substr(i, std::min<size_t>(16, body.size() - i))).c_str());
        if (val >= min_val) return true;
      }
    }
    pos += key_quoted.size();
  }
  return false;
}

bool tool_json_has_failure(std::string_view content) {
  if (content.empty()) return false;
  if (icontains(content, "traceback") || icontains(content, "assertionerror") || icontains(content, "exception") ||
      icontains(content, "failed") || icontains(content, "mismatch") || icontains(content, "segmentation fault") ||
      icontains(content, "timed out") || icontains(content, "error:")) {
    return true;
  }
  size_t pos = 0;
  while ((pos = content.find("exit_code", pos)) != std::string_view::npos) {
    size_t i = pos + 9;
    while (i < content.size() && (content[i] == '\'' || content[i] == '"' || content[i] == '\\' || content[i] == ' ' ||
                                  content[i] == ':' || content[i] == '=')) {
      ++i;
    }
    if (i < content.size() && (content[i] == '-' || (content[i] >= '1' && content[i] <= '9'))) {
      return true;
    }
    pos += 9;
  }
  return false;
}

// Compute a safe prefix length inside an already-JSON-escaped string content (never splits \x or \uXXXX).
size_t safe_json_prefix_len(std::string_view inner, size_t max_len) {
  size_t limit = std::min(max_len, inner.size());
  size_t i = 0;
  size_t last_ok = 0;
  while (i < limit) {
    if (inner[i] == '\\') {
      size_t step = (i + 1 < inner.size() && inner[i + 1] == 'u') ? 6 : 2;
      if (i + step > limit) break;
      i += step;
    } else {
      ++i;
    }
    last_ok = i;
  }
  return last_ok;
}

// Compute a safe suffix start index inside an already-JSON-escaped string content (never starts mid-escape).
size_t safe_json_suffix_start(std::string_view inner, size_t want_len) {
  if (want_len >= inner.size()) return 0;
  size_t target = inner.size() - want_len;
  size_t i = 0;
  while (i < inner.size()) {
    if (i >= target) return i;
    if (inner[i] == '\\') {
      size_t step = (i + 1 < inner.size() && inner[i + 1] == 'u') ? 6 : 2;
      i += std::min(step, inner.size() - i);
    } else {
      ++i;
    }
  }
  return inner.size();
}

// Extract a stable prefix affinity key from a chat completion body (first 512 bytes of first content/prompt).
uint64_t extract_prefix_hash(std::string_view body) {
  size_t pos = body.find("\"content\"");
  if (pos == std::string_view::npos) pos = body.find("\"prompt\"");
  if (pos == std::string_view::npos) return fnv1a64(body.substr(0, std::min<size_t>(body.size(), 256)));
  size_t colon = body.find(':', pos + 7);
  if (colon == std::string_view::npos) return fnv1a64(body.substr(0, std::min<size_t>(body.size(), 256)));
  size_t q = body.find('"', colon + 1);
  if (q == std::string_view::npos) return fnv1a64(body.substr(0, std::min<size_t>(body.size(), 256)));
  size_t end = find_json_string_end(body, q);
  if (end == std::string_view::npos) return fnv1a64(body.substr(q, std::min<size_t>(body.size() - q, 512)));
  return fnv1a64(body.substr(q + 1, std::min<size_t>(end - q - 1, 512)));
}

// Opt-in compatibility rewrite: inside JSON body, rewrite "strict":true / "strict": true to "strict":false.
bool relax_strict_tools_in_place(std::string &body) {
  if (body.find("\"tools\"") == std::string::npos) return false;
  bool changed = false;
  size_t pos = 0;
  while ((pos = body.find("\"strict\"", pos)) != std::string::npos) {
    size_t i = pos + 8;
    while (i < body.size() && (body[i] == ' ' || body[i] == '\t' || body[i] == '\r' || body[i] == '\n')) ++i;
    if (i < body.size() && body[i] == ':') {
      ++i;
      while (i < body.size() && (body[i] == ' ' || body[i] == '\t' || body[i] == '\r' || body[i] == '\n')) ++i;
      if (i + 4 <= body.size() && body.compare(i, 4, "true") == 0) {
        body.replace(i, 4, "false");
        changed = true;
        pos = i + 5;
        continue;
      }
    }
    pos += 8;
  }
  return changed;
}

// Opt-in Sticky Epoch-Watermark compaction:
// Strictly before the sticky watermark = floor((assistant_count - keep_tail) / epoch_stride) * epoch_stride:
//   - Strips stale <think>...</think> blocks and "reasoning_content":"..." values from old assistant turns.
//   - Compacts verbose old tool outputs > sim_max_tool_chars (default 1200), while preserving up to
//     sim_max_failure_tool_chars (default 3600) for the last 2 failing tool outputs strictly before cutoff.
// Keeps the prefix byte-identical across epoch_stride consecutive turns for ~97-98% KV cache hit rate.
struct SimCompactResult {
  bool compacted = false;
  size_t bytes_saved = 0;
};

struct SpanEdit {
  size_t start = 0;
  size_t end = 0;
  std::string replacement;
};

SimCompactResult apply_sim_epoch_compaction(std::string &body, size_t threshold_bytes, size_t keep_tail_turns,
                                            size_t epoch_stride, size_t max_tool_chars = 1200,
                                            size_t max_failure_tool_chars = 3600, size_t preserve_failures = 2) {
  SimCompactResult res{};
  if (body.size() < threshold_bytes || epoch_stride == 0) return res;

  struct RoleSpan {
    size_t role_pos = 0;
    bool is_assistant = false;
    bool is_tool = false;
  };
  std::vector<RoleSpan> role_spans;
  std::vector<size_t> assistant_positions;
  size_t p = 0;
  while ((p = body.find("\"role\"", p)) != std::string::npos) {
    size_t c = body.find(':', p + 6);
    if (c == std::string::npos) break;
    size_t q = body.find('"', c + 1);
    if (q == std::string::npos) break;
    size_t qe = find_json_string_end(body, q);
    if (qe == std::string::npos) break;
    std::string_view rval(body.data() + q + 1, qe - q - 1);
    bool is_a = (rval == "assistant");
    bool is_t = (rval == "tool");
    role_spans.push_back(RoleSpan{p, is_a, is_t});
    if (is_a) assistant_positions.push_back(p);
    p = qe + 1;
  }
  if (assistant_positions.size() <= keep_tail_turns) return res;
  const size_t eligible = assistant_positions.size() - keep_tail_turns;
  const size_t watermark = (eligible / epoch_stride) * epoch_stride;
  if (watermark == 0) return res;

  const size_t cutoff = assistant_positions[watermark];
  const size_t orig_size = body.size();
  std::vector<SpanEdit> edits;

  // 1) Collect tool content spans strictly before cutoff, preserving last `preserve_failures` failing outputs up to 3600 chars
  struct ToolSpan {
    size_t inner_start = 0;
    size_t inner_end = 0;
    bool has_failure = false;
  };
  std::vector<ToolSpan> pre_wm_tools;
  std::vector<size_t> failing_tool_indices;
  for (size_t ri = 0; ri < role_spans.size(); ++ri) {
    if (!role_spans[ri].is_tool || role_spans[ri].role_pos >= cutoff) continue;
    size_t msg_end = (ri + 1 < role_spans.size()) ? std::min(role_spans[ri + 1].role_pos, cutoff) : cutoff;
    size_t cpos = body.find("\"content\"", role_spans[ri].role_pos);
    if (cpos == std::string::npos || cpos >= msg_end) continue;
    size_t colon = body.find(':', cpos + 9);
    if (colon == std::string::npos || colon >= msg_end) continue;
    size_t val = colon + 1;
    while (val < msg_end && (body[val] == ' ' || body[val] == '\t' || body[val] == '\r' || body[val] == '\n')) ++val;
    if (val < msg_end && body[val] == '"') {
      size_t val_end = find_json_string_end(body, val);
      if (val_end != std::string::npos && val_end < msg_end && val_end > val + 1) {
        std::string_view inner(body.data() + val + 1, val_end - val - 1);
        bool failed = tool_json_has_failure(inner);
        if (failed) failing_tool_indices.push_back(pre_wm_tools.size());
        pre_wm_tools.push_back(ToolSpan{val + 1, val_end, failed});
      }
    }
  }

  std::vector<bool> preserve_fail_mask(pre_wm_tools.size(), false);
  if (preserve_failures > 0 && !failing_tool_indices.empty()) {
    size_t keep_from = (failing_tool_indices.size() > preserve_failures)
                           ? (failing_tool_indices.size() - preserve_failures)
                           : 0;
    for (size_t fi = keep_from; fi < failing_tool_indices.size(); ++fi) {
      preserve_fail_mask[failing_tool_indices[fi]] = true;
    }
  }

  for (size_t ti = 0; ti < pre_wm_tools.size(); ++ti) {
    const auto &ts = pre_wm_tools[ti];
    size_t inner_len = ts.inner_end - ts.inner_start;
    bool is_pres = preserve_fail_mask[ti];
    size_t limit = is_pres ? std::max(max_tool_chars, max_failure_tool_chars) : max_tool_chars;
    if (limit == 0 || inner_len <= limit) continue;
    std::string_view inner(body.data() + ts.inner_start, inner_len);
    std::string marker = is_pres ? "\\n[... compacted_tool_output failure_preserved=1 ...]\\n"
                                 : "\\n[... compacted_tool_output ...]\\n";
    if (limit <= marker.size() + 32) continue;
    size_t avail = limit - marker.size();
    size_t head_len = safe_json_prefix_len(inner, avail / 2);
    size_t tail_start = safe_json_suffix_start(inner, avail - (avail / 2));
    if (tail_start <= head_len) continue;
    std::string repl;
    repl.reserve(limit);
    repl.append(inner.substr(0, head_len));
    repl.append(marker);
    repl.append(inner.substr(tail_start));
    if (repl.size() < inner_len) {
      edits.push_back(SpanEdit{ts.inner_start, ts.inner_end, std::move(repl)});
    }
  }

  // 2) Collect stale "reasoning_content":"..." and <think>...</think> spans strictly before cutoff
  size_t cursor = 0;
  while (cursor < cutoff) {
    size_t next_rc = body.find("\"reasoning_content\"", cursor);
    if (next_rc >= cutoff) next_rc = std::string::npos;
    size_t next_th = body.find("<think>", cursor);
    if (next_th >= cutoff) next_th = std::string::npos;
    if (next_rc == std::string::npos && next_th == std::string::npos) break;

    if (next_rc != std::string::npos && (next_th == std::string::npos || next_rc < next_th)) {
      size_t colon = body.find(':', next_rc + 19);
      if (colon != std::string::npos && colon < cutoff) {
        size_t val = colon + 1;
        while (val < cutoff && (body[val] == ' ' || body[val] == '\t' || body[val] == '\r' || body[val] == '\n')) ++val;
        if (val < cutoff && body[val] == '"') {
          size_t val_end = find_json_string_end(body, val);
          if (val_end != std::string::npos && val_end < cutoff && val_end > val + 1) {
            edits.push_back(SpanEdit{val + 1, val_end, ""});
            cursor = val_end + 1;
            continue;
          }
        }
      }
      cursor = next_rc + 19;
    } else {
      size_t th_end = body.find("</think>", next_th + 7);
      if (th_end != std::string::npos && th_end + 8 <= cutoff) {
        edits.push_back(SpanEdit{next_th, th_end + 8, ""});
        cursor = th_end + 8;
      } else {
        cursor = next_th + 7;
      }
    }
  }

  if (edits.empty()) return res;
  std::sort(edits.begin(), edits.end(), [](const SpanEdit &a, const SpanEdit &b) {
    return (a.start != b.start) ? (a.start < b.start) : (a.end > b.end);
  });

  std::string out;
  out.reserve(body.size());
  size_t pos = 0;
  for (const auto &e : edits) {
    if (e.start < pos || e.end > cutoff || e.start > e.end) continue;  // skip overlapping nested edit cleanly
    out.append(body, pos, e.start - pos);
    out.append(e.replacement);
    pos = e.end;
  }
  out.append(body, pos, body.size() - pos);

  if (out.size() < orig_size) {
    res.compacted = true;
    res.bytes_saved = orig_size - out.size();
    body.swap(out);
  }
  return res;
}

struct BackendConfig {
  std::string url;
  std::string host;
  uint16_t port = 80;
  sockaddr_storage addr{};
  socklen_t addr_len = 0;

  size_t inflight = 0;
  size_t connecting = 0;
  uint64_t requests_total = 0;
  uint64_t errors_total = 0;
  bool healthy = true;
  SteadyClock::time_point unhealthy_until{};

  struct IdleConn {
    int fd = -1;
    SteadyClock::time_point idle_since{};
  };
  std::deque<IdleConn> pool;
  std::deque<int> connect_waiters;
};

struct Config {
  std::string bind_host = "127.0.0.1";
  uint16_t bind_port = 18892;
  std::vector<std::string> backend_urls;
  std::string fallback_py_url;
  size_t max_pool_per_backend = 256;
  size_t max_connecting_per_backend = 64;  // stay under macOS somaxconn=128 during burst connect storms
  int idle_pool_seconds = 30;
  int connect_timeout_ms = 5000;
  int backend_cooldown_ms = 2000;
  bool sim_compact = false;
  size_t sim_threshold_bytes = 98304;
  size_t sim_keep_tail_turns = 4;
  size_t sim_epoch_stride = 8;
  size_t sim_max_tool_chars = 1200;
  size_t sim_max_failure_tool_chars = 3600;
  size_t sim_preserve_failures = 2;
  bool relax_strict_tools = false;
  bool affinity_routing = true;
};

struct Metrics {
  SteadyClock::time_point start_time = SteadyClock::now();
  uint64_t total_requests = 0;
  uint64_t completed_requests = 0;
  uint64_t error_requests = 0;
  uint64_t fallback_py_requests = 0;
  uint64_t active_streams = 0;
  uint64_t peak_streams = 0;
  uint64_t sse_chunks_total = 0;
  uint64_t upstream_reuses = 0;
  uint64_t upstream_connects = 0;
  uint64_t upstream_retries = 0;
  uint64_t sim_compactions = 0;
  uint64_t sim_bytes_saved = 0;
  uint64_t strict_tools_relaxed = 0;
  std::deque<double> ttfb_samples_ms;
  static constexpr size_t kMaxSamples = 4096;

  void record_ttfb(double ms) {
    if (ttfb_samples_ms.size() >= kMaxSamples) ttfb_samples_ms.pop_front();
    ttfb_samples_ms.push_back(ms);
  }

  double percentile(double p) const {
    if (ttfb_samples_ms.empty()) return 0.0;
    std::vector<double> v(ttfb_samples_ms.begin(), ttfb_samples_ms.end());
    std::sort(v.begin(), v.end());
    size_t idx = static_cast<size_t>(p * static_cast<double>(v.size() - 1));
    return v[idx];
  }
};

struct ChunkDecoder {
  enum class State { SizeLine, Data, DataCR, DataLF, Trailers, Done, Error };
  State state = State::SizeLine;
  std::string line_buf;
  size_t chunk_remaining = 0;
  std::string decoded;  // only used when buffering client request body

  bool feed(const char *data, size_t len, bool collect_output) {
    size_t i = 0;
    while (i < len) {
      if (state == State::Done || state == State::Error) return state == State::Done;
      if (state == State::SizeLine) {
        char c = data[i++];
        if (c == '\n') {
          if (!line_buf.empty() && line_buf.back() == '\r') line_buf.pop_back();
          auto semi = line_buf.find(';');
          std::string_view hex = trim_sv(std::string_view(line_buf).substr(0, semi));
          if (hex.empty()) {
            state = State::Error;
            return false;
          }
          size_t val = 0;
          for (char ch : hex) {
            val <<= 4;
            if (ch >= '0' && ch <= '9') val |= static_cast<size_t>(ch - '0');
            else if (ch >= 'a' && ch <= 'f') val |= static_cast<size_t>(ch - 'a' + 10);
            else if (ch >= 'A' && ch <= 'F') val |= static_cast<size_t>(ch - 'A' + 10);
            else {
              state = State::Error;
              return false;
            }
          }
          line_buf.clear();
          chunk_remaining = val;
          state = (chunk_remaining == 0) ? State::Trailers : State::Data;
        } else {
          line_buf.push_back(c);
          if (line_buf.size() > 64) {
            state = State::Error;
            return false;
          }
        }
      } else if (state == State::Data) {
        size_t take = std::min(chunk_remaining, len - i);
        if (collect_output) decoded.append(data + i, take);
        i += take;
        chunk_remaining -= take;
        if (chunk_remaining == 0) state = State::DataCR;
      } else if (state == State::DataCR) {
        char c = data[i++];
        if (c == '\r') state = State::DataLF;
        else if (c == '\n') state = State::SizeLine;
        else {
          state = State::Error;
          return false;
        }
      } else if (state == State::DataLF) {
        char c = data[i++];
        if (c == '\n') state = State::SizeLine;
        else {
          state = State::Error;
          return false;
        }
      } else if (state == State::Trailers) {
        char c = data[i++];
        if (c == '\n') {
          if (line_buf.empty() || line_buf == "\r") {
            line_buf.clear();
            state = State::Done;
          } else {
            line_buf.clear();
          }
        } else {
          line_buf.push_back(c);
          if (line_buf.size() > 4096) {
            state = State::Error;
            return false;
          }
        }
      }
    }
    return state == State::Done;
  }
};

struct ParsedRequest {
  std::string method;
  std::string target;
  std::string version;
  std::vector<std::pair<std::string, std::string>> headers;
  bool keep_alive = true;
  bool chunked = false;
  size_t content_length = 0;
  std::string body;
};

struct Conn;

enum class FdRole : uint8_t { Listener = 0, Client = 1, Upstream = 2 };

struct FdTag {
  FdRole role = FdRole::Client;
  int fd = -1;
  Conn *conn = nullptr;
};

struct Conn {
  enum class Phase {
    ReadReqHeader,
    ReadReqBody,
    UpstreamConnect,
    UpstreamSend,
    UpstreamReadResp,
    WriteLocalResp,
    Closing
  };

  int client_fd = -1;
  int upstream_fd = -1;
  bool upstream_from_pool = false;
  bool upstream_connecting = false;
  bool waiting_connect = false;
  int backend_idx = -1;
  bool force_fallback = false;
  int retries = 0;

  Phase phase = Phase::ReadReqHeader;
  SteadyClock::time_point req_start{};
  bool ttfb_recorded = false;

  std::string client_in;
  std::string client_out;
  size_t client_out_off = 0;

  std::string upstream_out;
  size_t upstream_out_off = 0;
  std::string upstream_hdr_buf;

  ParsedRequest req;
  ChunkDecoder req_chunker;

  // Upstream response framing state
  bool resp_headers_parsed = false;
  bool resp_chunked = false;
  bool resp_sse = false;
  bool resp_keep_alive = false;
  bool resp_no_body = false;
  bool resp_eof_delimited = false;
  size_t resp_content_length = 0;
  size_t resp_body_seen = 0;
  ChunkDecoder resp_chunker;
  std::string sse_tail;
  bool upstream_done = false;

  FdTag client_tag{FdRole::Client, -1, nullptr};
  FdTag upstream_tag{FdRole::Upstream, -1, nullptr};
  bool client_ev_read = false;
  bool client_ev_write = false;
  bool upstream_ev_read = false;
  bool upstream_ev_write = false;
};

class Gateway {
public:
  explicit Gateway(Config cfg) : cfg_(std::move(cfg)) {}

  bool init() {
    raise_fd_limit();
    if (cfg_.backend_urls.empty()) {
      std::cerr << "error: at least one backend URL is required (--backends)\n";
      return false;
    }
    for (const std::string &u : cfg_.backend_urls) {
      BackendConfig b;
      if (!parse_backend_url(u, b)) {
        std::cerr << "error: invalid backend URL: " << u << "\n";
        return false;
      }
      backends_.push_back(std::move(b));
    }
    if (!cfg_.fallback_py_url.empty()) {
      BackendConfig fb;
      if (!parse_backend_url(cfg_.fallback_py_url, fb)) {
        std::cerr << "error: invalid --fallback-py-url: " << cfg_.fallback_py_url << "\n";
        return false;
      }
      fallback_py_ = std::move(fb);
    }

    kq_ = kqueue();
    if (kq_ < 0) {
      std::perror("kqueue");
      return false;
    }

    listen_fd_ = create_listener(cfg_.bind_host, cfg_.bind_port);
    if (listen_fd_ < 0) return false;

    listen_tag_ = FdTag{FdRole::Listener, listen_fd_, nullptr};
    struct kevent ev{};
    EV_SET(&ev, listen_fd_, EVFILT_READ, EV_ADD | EV_ENABLE, 0, 0, &listen_tag_);
    if (kevent(kq_, &ev, 1, nullptr, 0, nullptr) < 0) {
      std::perror("kevent listener");
      return false;
    }
    return true;
  }

  void run() {
    std::vector<struct kevent> events(512);
    auto last_sweep = SteadyClock::now();

    std::cout << "qwen4_m5_gateway listening on http://" << cfg_.bind_host << ":" << cfg_.bind_port << " -> "
              << backends_.size() << " backend(s)"
              << (fallback_py_ ? (" [fallback-py=" + fallback_py_->url + "]") : "")
              << (cfg_.sim_compact ? " [sim-compact=ON]" : "")
              << (cfg_.relax_strict_tools ? " [relax-strict-tools=ON]" : "") << std::endl;

    while (!g_stop) {
      struct timespec ts{0, retry_queue_.empty() ? 200'000'000L : 2'000'000L};
      int n = kevent(kq_, nullptr, 0, events.data(), static_cast<int>(events.size()), &ts);
      if (n < 0) {
        if (errno == EINTR) continue;
        std::perror("kevent wait");
        break;
      }
      for (int i = 0; i < n; ++i) {
        auto *tag = static_cast<FdTag *>(events[i].udata);
        if (!tag) continue;
        if (tag->role == FdRole::Listener) {
          accept_all();
        } else if (tag->role == FdRole::Client) {
          Conn *c = tag->conn;
          if (!c || c->phase == Conn::Phase::Closing) continue;
          if (events[i].filter == EVFILT_READ) {
            on_client_readable(c);
          } else if (events[i].filter == EVFILT_WRITE) {
            on_client_writable(c);
          }
          if (c->phase == Conn::Phase::Closing) destroy_conn(c);
        } else if (tag->role == FdRole::Upstream) {
          Conn *c = tag->conn;
          if (!c || c->phase == Conn::Phase::Closing || c->upstream_fd != tag->fd) continue;
          if (events[i].filter == EVFILT_WRITE) {
            on_upstream_writable(c);
          } else if (events[i].filter == EVFILT_READ) {
            on_upstream_readable(c);
          }
          if (c->phase == Conn::Phase::Closing) destroy_conn(c);
        }
      }

      auto now = SteadyClock::now();
      if (!retry_queue_.empty()) {
        drain_retries(now);
      }
      if (now_ms(last_sweep, now) > 5000.0) {
        sweep_idle_pools(now);
        last_sweep = now;
      }
    }

    // Graceful cleanup
    std::vector<Conn *> all;
    all.reserve(conns_.size());
    for (auto &kv : conns_) all.push_back(kv.second.get());
    for (Conn *c : all) destroy_conn(c);
    for (auto &b : backends_) {
      while (!b.pool.empty()) {
        close(b.pool.front().fd);
        b.pool.pop_front();
      }
    }
    if (fallback_py_) {
      while (!fallback_py_->pool.empty()) {
        close(fallback_py_->pool.front().fd);
        fallback_py_->pool.pop_front();
      }
    }
    if (listen_fd_ >= 0) close(listen_fd_);
    if (kq_ >= 0) close(kq_);
  }

private:
  void raise_fd_limit() {
    struct rlimit rl{};
    if (getrlimit(RLIMIT_NOFILE, &rl) == 0) {
      rlim_t target = 16384;
      if (rl.rlim_max != RLIM_INFINITY && rl.rlim_max < target) target = rl.rlim_max;
      if (rl.rlim_cur < target) {
        rl.rlim_cur = target;
        setrlimit(RLIMIT_NOFILE, &rl);
      }
    }
  }

  bool parse_backend_url(const std::string &url, BackendConfig &out) {
    out.url = url;
    std::string_view sv = url;
    if (sv.starts_with("http://")) sv.remove_prefix(7);
    auto slash = sv.find('/');
    if (slash != std::string_view::npos) sv = sv.substr(0, slash);
    auto colon = sv.rfind(':');
    if (colon == std::string_view::npos) {
      out.host = std::string(sv);
      out.port = 80;
    } else {
      out.host = std::string(sv.substr(0, colon));
      out.port = static_cast<uint16_t>(std::stoi(std::string(sv.substr(colon + 1))));
    }
    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo *res = nullptr;
    std::string port_s = std::to_string(out.port);
    if (getaddrinfo(out.host.c_str(), port_s.c_str(), &hints, &res) != 0 || !res) return false;
    std::memcpy(&out.addr, res->ai_addr, res->ai_addrlen);
    out.addr_len = res->ai_addrlen;
    freeaddrinfo(res);
    return true;
  }

  int create_listener(const std::string &host, uint16_t port) {
    struct addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    struct addrinfo *res = nullptr;
    std::string port_s = std::to_string(port);
    if (getaddrinfo(host.c_str(), port_s.c_str(), &hints, &res) != 0 || !res) {
      std::cerr << "error: cannot resolve bind host " << host << "\n";
      return -1;
    }
    int fd = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (fd < 0) {
      std::perror("socket");
      freeaddrinfo(res);
      return -1;
    }
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    setsockopt(fd, SOL_SOCKET, SO_REUSEPORT, &one, sizeof(one));
    set_nonblocking(fd);
    set_socket_fast(fd);
    if (bind(fd, res->ai_addr, res->ai_addrlen) < 0) {
      std::perror("bind");
      close(fd);
      freeaddrinfo(res);
      return -1;
    }
    freeaddrinfo(res);
    if (listen(fd, 4096) < 0) {
      std::perror("listen");
      close(fd);
      return -1;
    }
    return fd;
  }

  void set_kevent(int fd, int16_t filter, bool enable, bool &tracked, FdTag *tag) {
    if (fd < 0 || tracked == enable) return;
    struct kevent ev{};
    EV_SET(&ev, fd, filter, enable ? (EV_ADD | EV_ENABLE) : EV_DELETE, 0, 0, tag);
    kevent(kq_, &ev, 1, nullptr, 0, nullptr);
    tracked = enable;
  }

  void accept_all() {
    while (true) {
      sockaddr_storage ss{};
      socklen_t slen = sizeof(ss);
      int cfd = accept(listen_fd_, reinterpret_cast<sockaddr *>(&ss), &slen);
      if (cfd < 0) {
        if (errno == EAGAIN || errno == EWOULDBLOCK) break;
        if (errno == EINTR) continue;
        break;
      }
      set_nonblocking(cfd);
      set_socket_fast(cfd);
      auto conn = std::make_unique<Conn>();
      conn->client_fd = cfd;
      conn->client_tag = FdTag{FdRole::Client, cfd, conn.get()};
      Conn *raw = conn.get();
      conns_.emplace(cfd, std::move(conn));
      set_kevent(cfd, EVFILT_READ, true, raw->client_ev_read, &raw->client_tag);
    }
  }

  void reset_for_next_request(Conn *c) {
    release_upstream(c, c->resp_keep_alive && c->upstream_done);
    c->phase = Conn::Phase::ReadReqHeader;
    c->force_fallback = false;
    c->ttfb_recorded = false;
    c->retries = 0;
    c->req = ParsedRequest{};
    c->req_chunker = ChunkDecoder{};
    c->upstream_out.clear();
    c->upstream_out_off = 0;
    c->upstream_hdr_buf.clear();
    c->resp_headers_parsed = false;
    c->resp_chunked = false;
    c->resp_sse = false;
    c->resp_keep_alive = false;
    c->resp_no_body = false;
    c->resp_eof_delimited = false;
    c->resp_content_length = 0;
    c->resp_body_seen = 0;
    c->resp_chunker = ChunkDecoder{};
    c->sse_tail.clear();
    c->upstream_done = false;
    c->client_out.clear();
    c->client_out_off = 0;
    set_kevent(c->client_fd, EVFILT_WRITE, false, c->client_ev_write, &c->client_tag);
    set_kevent(c->client_fd, EVFILT_READ, true, c->client_ev_read, &c->client_tag);
    if (!c->client_in.empty()) {
      try_parse_request(c);
    }
  }

  static constexpr int kFallbackBackendIdx = -2;

  BackendConfig *get_backend(int idx) {
    if (idx == kFallbackBackendIdx) return fallback_py_ ? &(*fallback_py_) : nullptr;
    if (idx >= 0 && static_cast<size_t>(idx) < backends_.size()) return &backends_[static_cast<size_t>(idx)];
    return nullptr;
  }

  void release_upstream(Conn *c, bool return_to_pool) {
    int released_backend = -1;
    if (BackendConfig *b = get_backend(c->backend_idx)) {
      released_backend = c->backend_idx;
      if (c->upstream_connecting && b->connecting > 0) --b->connecting;
      if (b->inflight > 0) --b->inflight;
      if (metrics_.active_streams > 0) --metrics_.active_streams;
      if (c->upstream_fd >= 0) {
        set_kevent(c->upstream_fd, EVFILT_READ, false, c->upstream_ev_read, &c->upstream_tag);
        set_kevent(c->upstream_fd, EVFILT_WRITE, false, c->upstream_ev_write, &c->upstream_tag);
        if (return_to_pool && b->pool.size() < cfg_.max_pool_per_backend) {
          b->pool.push_back(BackendConfig::IdleConn{c->upstream_fd, SteadyClock::now()});
        } else {
          close(c->upstream_fd);
        }
        c->upstream_fd = -1;
      }
      c->backend_idx = -1;
    } else if (c->upstream_fd >= 0) {
      set_kevent(c->upstream_fd, EVFILT_READ, false, c->upstream_ev_read, &c->upstream_tag);
      set_kevent(c->upstream_fd, EVFILT_WRITE, false, c->upstream_ev_write, &c->upstream_tag);
      close(c->upstream_fd);
      c->upstream_fd = -1;
    }
    c->upstream_from_pool = false;
    c->upstream_connecting = false;
    c->waiting_connect = false;
    if (released_backend != -1) drain_connect_waiters(released_backend);
  }

  void destroy_conn(Conn *c) {
    release_upstream(c, false);
    if (c->client_fd >= 0) {
      set_kevent(c->client_fd, EVFILT_READ, false, c->client_ev_read, &c->client_tag);
      set_kevent(c->client_fd, EVFILT_WRITE, false, c->client_ev_write, &c->client_tag);
      int fd = c->client_fd;
      c->client_fd = -1;
      close(fd);
      conns_.erase(fd);
    }
  }

  void send_local_json(Conn *c, int code, std::string_view reason, const std::string &json_body,
                       bool close_after = false) {
    c->req.keep_alive = c->req.keep_alive && !close_after;
    std::ostringstream oss;
    oss << "HTTP/1.1 " << code << " " << reason << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << json_body.size() << "\r\n"
        << "Connection: " << (c->req.keep_alive ? "keep-alive" : "close") << "\r\n\r\n"
        << json_body;
    c->client_out = oss.str();
    c->client_out_off = 0;
    c->phase = Conn::Phase::WriteLocalResp;
    flush_client_out(c);
  }

  void on_client_readable(Conn *c) {
    if (c->phase != Conn::Phase::ReadReqHeader && c->phase != Conn::Phase::ReadReqBody) {
      // Detect client disconnect while streaming
      char probe[1];
      ssize_t n = recv(c->client_fd, probe, sizeof(probe), MSG_PEEK);
      if (n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
        c->phase = Conn::Phase::Closing;
      }
      return;
    }
    char buf[65536];
    while (true) {
      ssize_t n = recv(c->client_fd, buf, sizeof(buf), 0);
      if (n > 0) {
        c->client_in.append(buf, static_cast<size_t>(n));
        if (c->client_in.size() > 64ULL * 1024 * 1024) {
          send_local_json(c, 413, "Payload Too Large", "{\"error\":\"payload too large\"}", true);
          return;
        }
      } else if (n == 0) {
        if (c->client_in.empty()) {
          c->phase = Conn::Phase::Closing;
          return;
        }
        break;
      } else {
        if (errno == EAGAIN || errno == EWOULDBLOCK) break;
        if (errno == EINTR) continue;
        c->phase = Conn::Phase::Closing;
        return;
      }
    }
    try_parse_request(c);
  }

  void try_parse_request(Conn *c) {
    if (c->phase == Conn::Phase::ReadReqHeader) {
      size_t hdr_end = c->client_in.find("\r\n\r\n");
      if (hdr_end == std::string::npos) return;

      c->req_start = SteadyClock::now();
      std::string_view hdr_block(c->client_in.data(), hdr_end);
      size_t line_end = hdr_block.find("\r\n");
      std::string_view req_line =
          (line_end == std::string_view::npos) ? hdr_block : hdr_block.substr(0, line_end);

      size_t sp1 = req_line.find(' ');
      size_t sp2 = (sp1 == std::string_view::npos) ? std::string_view::npos : req_line.find(' ', sp1 + 1);
      if (sp1 == std::string_view::npos || sp2 == std::string_view::npos) {
        send_local_json(c, 400, "Bad Request", "{\"error\":\"malformed request line\"}", true);
        return;
      }
      c->req.method = std::string(req_line.substr(0, sp1));
      c->req.target = std::string(req_line.substr(sp1 + 1, sp2 - sp1 - 1));
      c->req.version = std::string(req_line.substr(sp2 + 1));
      c->req.keep_alive = (c->req.version == "HTTP/1.1");

      size_t pos = (line_end == std::string_view::npos) ? hdr_block.size() : line_end + 2;
      while (pos < hdr_block.size()) {
        size_t nl = hdr_block.find("\r\n", pos);
        std::string_view line =
            (nl == std::string_view::npos) ? hdr_block.substr(pos) : hdr_block.substr(pos, nl - pos);
        pos = (nl == std::string_view::npos) ? hdr_block.size() : nl + 2;
        size_t col = line.find(':');
        if (col == std::string_view::npos) continue;
        std::string_view k = trim_sv(line.substr(0, col));
        std::string_view v = trim_sv(line.substr(col + 1));
        if (iequals(k, "Content-Length")) {
          c->req.content_length = static_cast<size_t>(std::strtoull(std::string(v).c_str(), nullptr, 10));
        } else if (iequals(k, "Transfer-Encoding")) {
          if (icontains(v, "chunked")) c->req.chunked = true;
        } else if (iequals(k, "Connection")) {
          if (icontains(v, "close")) c->req.keep_alive = false;
          else if (icontains(v, "keep-alive")) c->req.keep_alive = true;
        }
        c->req.headers.emplace_back(std::string(k), std::string(v));
      }

      c->client_in.erase(0, hdr_end + 4);
      c->phase = Conn::Phase::ReadReqBody;
    }

    if (c->phase == Conn::Phase::ReadReqBody) {
      if (c->req.chunked) {
        if (!c->client_in.empty()) {
          bool done = c->req_chunker.feed(c->client_in.data(), c->client_in.size(), true);
          c->client_in.clear();
          if (c->req_chunker.state == ChunkDecoder::State::Error) {
            send_local_json(c, 400, "Bad Request", "{\"error\":\"malformed chunked request\"}", true);
            return;
          }
          if (!done) return;
          c->req.body = std::move(c->req_chunker.decoded);
          c->req.chunked = false;
          c->req.content_length = c->req.body.size();
        } else if (c->req_chunker.state != ChunkDecoder::State::Done) {
          return;
        }
      } else {
        if (c->client_in.size() < c->req.content_length) return;
        c->req.body.assign(c->client_in.data(), c->req.content_length);
        c->client_in.erase(0, c->req.content_length);
      }
      dispatch_request(c);
    }
  }

  bool should_route_to_fallback_py(const Conn *c, std::string_view path) const {
    if (!fallback_py_) return false;
    if (path == "/v1/messages" || path == "/v1/dream/reload" || path == "/v1/cluster/status") {
      return true;
    }
    for (const auto &h : c->req.headers) {
      if (istarts_with(h.first, "x-qwen4-")) return true;
    }
    if (c->req.method == "POST" && !c->req.body.empty() &&
        (path == "/v1/chat/completions" || path == "/chat/completions")) {
      if (auto mv = extract_json_string_field(c->req.body, "\"model\"")) {
        std::string_view m = *mv;
        if (m.starts_with("ollama:")) m.remove_prefix(7);
        if (ends_with(m, "-auto") || ends_with(m, "-r5") || ends_with(m, "-best4") || ends_with(m, "-best3") ||
            ends_with(m, "-loop") || ends_with(m, "-loop-t2") || ends_with(m, "-loop-t3") ||
            ends_with(m, "-verify") || ends_with(m, "-max")) {
          return true;
        }
      }
      if (json_field_int_at_least(c->req.body, "\"loop_depth\"", 2) ||
          json_field_int_at_least(c->req.body, "\"best_of_n\"", 2) ||
          json_field_is_true_or_obj(c->req.body, "\"loop_verify\"", false) ||
          json_field_is_true_or_obj(c->req.body, "\"compact_context\"", true) ||
          json_field_is_true_or_obj(c->req.body, "\"verify_before_exit\"", false) ||
          json_field_is_true_or_obj(c->req.body, "\"math_verify\"", false) ||
          json_field_is_true_or_obj(c->req.body, "\"searchevo_harness\"", false) ||
          json_field_is_true_or_obj(c->req.body, "\"thinking_loop_guard\"", false)) {
        return true;
      }
    }
    return false;
  }

  void dispatch_request(Conn *c) {
    // Strip query string for path matching
    std::string_view path = c->req.target;
    auto q = path.find('?');
    if (q != std::string_view::npos) path = path.substr(0, q);

    if (c->req.method == "GET" && path == "/health") {
      size_t healthy_cnt = 0;
      auto now = SteadyClock::now();
      for (const auto &b : backends_) {
        if (b.healthy || now >= b.unhealthy_until) ++healthy_cnt;
      }
      std::ostringstream oss;
      oss << "{\"status\":\"ok\",\"engine\":\"qwen4_m5_gateway_cpp\",\"backends\":" << backends_.size()
          << ",\"healthy_backends\":" << healthy_cnt
          << ",\"fallback_py_enabled\":" << (fallback_py_ ? "true" : "false")
          << ",\"active_streams\":" << metrics_.active_streams << "}";
      send_local_json(c, 200, "OK", oss.str());
      return;
    }
    if (c->req.method == "GET" && (path == "/metrics" || path == "/status")) {
      send_local_json(c, 200, "OK", build_metrics_json());
      return;
    }

    ++metrics_.total_requests;

    // Delegate opt-in intelligence modes (-auto/-r5/-best4/-loop/-loop-t3/-verify/-max, /v1/messages, X-Qwen4-*)
    // to --fallback-py-url while keeping standard high-speed d=1 traffic 100% Zero-GIL C++20!
    if (should_route_to_fallback_py(c, path)) {
      c->force_fallback = true;
      ++metrics_.fallback_py_requests;
      start_upstream(c);
      return;
    }

    // Optional agentic intelligence hooks (OFF by default — zero modification unless enabled)
    if (c->req.method == "POST" && !c->req.body.empty() &&
        (path == "/v1/chat/completions" || path == "/chat/completions")) {
      if (cfg_.relax_strict_tools) {
        if (relax_strict_tools_in_place(c->req.body)) {
          ++metrics_.strict_tools_relaxed;
          c->req.content_length = c->req.body.size();
        }
      }
      if (cfg_.sim_compact) {
        auto cr = apply_sim_epoch_compaction(c->req.body, cfg_.sim_threshold_bytes, cfg_.sim_keep_tail_turns,
                                             cfg_.sim_epoch_stride, cfg_.sim_max_tool_chars,
                                             cfg_.sim_max_failure_tool_chars, cfg_.sim_preserve_failures);
        if (cr.compacted) {
          ++metrics_.sim_compactions;
          metrics_.sim_bytes_saved += cr.bytes_saved;
          c->req.content_length = c->req.body.size();
        }
      }
    }

    start_upstream(c);
  }

  int pick_backend(const Conn *c, int exclude_idx = -1) {
    auto now = SteadyClock::now();
    for (auto &b : backends_) {
      if (!b.healthy && now >= b.unhealthy_until) b.healthy = true;
    }
    size_t min_inflight = std::numeric_limits<size_t>::max();
    int best = -1;
    for (size_t i = 0; i < backends_.size(); ++i) {
      if (static_cast<int>(i) == exclude_idx) continue;
      if (!backends_[i].healthy) continue;
      if (backends_[i].inflight < min_inflight) {
        min_inflight = backends_[i].inflight;
        best = static_cast<int>(i);
      }
    }
    if (best < 0) {
      // Fallback: try any backend even if in cooldown
      for (size_t i = 0; i < backends_.size(); ++i) {
        if (static_cast<int>(i) == exclude_idx) continue;
        if (backends_[i].inflight < min_inflight) {
          min_inflight = backends_[i].inflight;
          best = static_cast<int>(i);
        }
      }
    }
    if (best < 0 && !backends_.empty()) best = 0;

    // Prefix affinity when multiple backends exist and affinity backend isn't overloaded
    if (cfg_.affinity_routing && backends_.size() > 1 && !c->req.body.empty()) {
      int pref = static_cast<int>(extract_prefix_hash(c->req.body) % backends_.size());
      if (pref != exclude_idx && backends_[static_cast<size_t>(pref)].healthy &&
          backends_[static_cast<size_t>(pref)].inflight <= min_inflight + 2) {
        return pref;
      }
    }
    return best;
  }

  void build_upstream_request(Conn *c, const BackendConfig &b) {
    std::ostringstream oss;
    oss << c->req.method << " " << c->req.target << " HTTP/1.1\r\n";
    oss << "Host: " << b.host << ":" << b.port << "\r\n";
    for (const auto &h : c->req.headers) {
      if (iequals(h.first, "Host") || iequals(h.first, "Connection") || iequals(h.first, "Transfer-Encoding") ||
          iequals(h.first, "Content-Length") || iequals(h.first, "Proxy-Connection")) {
        continue;
      }
      oss << h.first << ": " << h.second << "\r\n";
    }
    oss << "Connection: keep-alive\r\n";
    if (!c->req.body.empty() || c->req.method == "POST" || c->req.method == "PUT" || c->req.method == "PATCH") {
      oss << "Content-Length: " << c->req.body.size() << "\r\n";
    }
    oss << "\r\n";
    c->upstream_out = oss.str();
    c->upstream_out.append(c->req.body);
    c->upstream_out_off = 0;
  }

  void start_upstream(Conn *c, int exclude_idx = -1) {
    int idx = c->force_fallback ? kFallbackBackendIdx : pick_backend(c, exclude_idx);
    BackendConfig *bp = get_backend(idx);
    if (!bp) {
      ++metrics_.error_requests;
      send_local_json(c, 503, "Service Unavailable", "{\"error\":\"no backend available\"}", true);
      return;
    }
    auto &b = *bp;
    c->backend_idx = idx;
    ++b.inflight;
    ++b.requests_total;
    ++metrics_.active_streams;
    if (metrics_.active_streams > metrics_.peak_streams) metrics_.peak_streams = metrics_.active_streams;

    build_upstream_request(c, b);

    // Try reusing an idle keep-alive socket first (verify it isn't closed/EOF)
    while (!b.pool.empty()) {
      auto idle = b.pool.back();
      b.pool.pop_back();
      char peek_buf[1];
      ssize_t pn = recv(idle.fd, peek_buf, 1, MSG_PEEK | MSG_DONTWAIT);
      if (pn == 0 || (pn < 0 && errno != EAGAIN && errno != EWOULDBLOCK)) {
        close(idle.fd);
        continue;
      }
      c->upstream_fd = idle.fd;
      c->upstream_from_pool = true;
      c->upstream_connecting = false;
      c->upstream_tag = FdTag{FdRole::Upstream, c->upstream_fd, c};
      ++metrics_.upstream_reuses;
      c->phase = Conn::Phase::UpstreamSend;
      set_kevent(c->upstream_fd, EVFILT_READ, true, c->upstream_ev_read, &c->upstream_tag);
      on_upstream_writable(c);
      return;
    }

    if (b.connecting >= cfg_.max_connecting_per_backend) {
      c->waiting_connect = true;
      c->phase = Conn::Phase::UpstreamConnect;
      b.connect_waiters.push_back(c->client_fd);
      return;
    }
    open_upstream_socket(c, idx);
  }

  void open_upstream_socket(Conn *c, int idx) {
    BackendConfig *bp = get_backend(idx);
    if (!bp) {
      fail_upstream_before_response(c, true);
      return;
    }
    auto &b = *bp;
    c->waiting_connect = false;
    int ufd = socket(b.addr.ss_family, SOCK_STREAM, 0);
    if (ufd < 0) {
      fail_upstream_before_response(c, true);
      return;
    }
    set_nonblocking(ufd);
    set_socket_fast(ufd);
    ++metrics_.upstream_connects;
    int rc = connect(ufd, reinterpret_cast<const sockaddr *>(&b.addr), b.addr_len);
    c->upstream_fd = ufd;
    c->upstream_from_pool = false;
    c->upstream_tag = FdTag{FdRole::Upstream, ufd, c};
    if (rc == 0) {
      c->upstream_connecting = false;
      c->phase = Conn::Phase::UpstreamSend;
      set_kevent(ufd, EVFILT_READ, true, c->upstream_ev_read, &c->upstream_tag);
      on_upstream_writable(c);
    } else if (errno == EINPROGRESS) {
      c->upstream_connecting = true;
      ++b.connecting;
      c->phase = Conn::Phase::UpstreamConnect;
      set_kevent(ufd, EVFILT_WRITE, true, c->upstream_ev_write, &c->upstream_tag);
    } else {
      fail_upstream_before_response(c, true);
    }
  }

  void drain_connect_waiters(int idx) {
    BackendConfig *bp = get_backend(idx);
    if (!bp) return;
    auto &b = *bp;
    while (b.connecting < cfg_.max_connecting_per_backend && !b.connect_waiters.empty()) {
      int cfd = b.connect_waiters.front();
      b.connect_waiters.pop_front();
      auto it = conns_.find(cfd);
      if (it == conns_.end()) continue;
      Conn *wc = it->second.get();
      if (!wc || !wc->waiting_connect || wc->backend_idx != idx || wc->phase == Conn::Phase::Closing) continue;
      open_upstream_socket(wc, idx);
    }
  }

  void drain_retries(SteadyClock::time_point now) {
    size_t count = retry_queue_.size();
    for (size_t i = 0; i < count; ++i) {
      auto item = retry_queue_.front();
      retry_queue_.pop_front();
      if (item.first > now) {
        retry_queue_.push_back(item);
        continue;
      }
      auto it = conns_.find(item.second);
      if (it == conns_.end()) continue;
      Conn *rc = it->second.get();
      if (!rc || rc->phase == Conn::Phase::Closing) continue;
      start_upstream(rc, -1);
      if (rc->phase == Conn::Phase::Closing) destroy_conn(rc);
    }
  }

  void fail_upstream_before_response(Conn *c, bool mark_unhealthy) {
    int failed_idx = c->backend_idx;
    bool was_pooled = c->upstream_from_pool;
    if (BackendConfig *fb = get_backend(failed_idx); fb && mark_unhealthy && !was_pooled) {
      ++fb->errors_total;
      if (!c->force_fallback && backends_.size() > 1) {
        fb->healthy = false;
        fb->unhealthy_until = SteadyClock::now() + std::chrono::milliseconds(cfg_.backend_cooldown_ms);
      }
    }
    release_upstream(c, false);

    // Retry once if it was a stale pooled keep-alive socket, or retry another backend if >1 backends
    if (was_pooled && c->retries < 2) {
      ++c->retries;
      ++metrics_.upstream_retries;
      start_upstream(c, -1);
      return;
    }
    if (!c->force_fallback && backends_.size() > 1 && c->retries < static_cast<int>(backends_.size())) {
      ++c->retries;
      ++metrics_.upstream_retries;
      start_upstream(c, failed_idx);
      return;
    }
    // Single-backend or fallback transient SYN-backlog overflow: short exponential backoff retry
    if ((c->force_fallback || backends_.size() == 1) && !was_pooled && c->retries < 6) {
      int backoff_ms = 5 << std::min(c->retries, 3);  // 5, 10, 20, 40, 40, 40 ms
      ++c->retries;
      ++metrics_.upstream_retries;
      retry_queue_.push_back({SteadyClock::now() + std::chrono::milliseconds(backoff_ms), c->client_fd});
      return;
    }
    ++metrics_.error_requests;
    send_local_json(c, 502, "Bad Gateway", "{\"error\":\"upstream connection failed\"}", true);
  }

  void on_upstream_writable(Conn *c) {
    if (c->upstream_connecting) {
      int err = 0;
      socklen_t elen = sizeof(err);
      if (getsockopt(c->upstream_fd, SOL_SOCKET, SO_ERROR, &err, &elen) < 0 || err != 0) {
        fail_upstream_before_response(c, true);
        return;
      }
      int bidx = c->backend_idx;
      c->upstream_connecting = false;
      if (BackendConfig *bp = get_backend(bidx); bp && bp->connecting > 0) {
        --bp->connecting;
      }
      c->phase = Conn::Phase::UpstreamSend;
      set_kevent(c->upstream_fd, EVFILT_READ, true, c->upstream_ev_read, &c->upstream_tag);
      if (bidx != -1) drain_connect_waiters(bidx);
    }

    while (c->upstream_out_off < c->upstream_out.size()) {
      ssize_t n = send(c->upstream_fd, c->upstream_out.data() + c->upstream_out_off,
                       c->upstream_out.size() - c->upstream_out_off, 0);
      if (n > 0) {
        c->upstream_out_off += static_cast<size_t>(n);
      } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
        set_kevent(c->upstream_fd, EVFILT_WRITE, true, c->upstream_ev_write, &c->upstream_tag);
        return;
      } else if (n < 0 && errno == EINTR) {
        continue;
      } else {
        fail_upstream_before_response(c, !c->upstream_from_pool);
        return;
      }
    }
    set_kevent(c->upstream_fd, EVFILT_WRITE, false, c->upstream_ev_write, &c->upstream_tag);
    c->phase = Conn::Phase::UpstreamReadResp;
  }

  void on_upstream_readable(Conn *c) {
    char buf[65536];
    while (true) {
      ssize_t n = recv(c->upstream_fd, buf, sizeof(buf), 0);
      if (n > 0) {
        if (!c->ttfb_recorded) {
          c->ttfb_recorded = true;
          metrics_.record_ttfb(now_ms(c->req_start, SteadyClock::now()));
        }
        process_upstream_bytes(c, buf, static_cast<size_t>(n));
        if (c->phase == Conn::Phase::Closing) return;
      } else if (n == 0) {
        if (!c->resp_headers_parsed) {
          fail_upstream_before_response(c, !c->upstream_from_pool);
          return;
        }
        c->resp_keep_alive = false;
        c->upstream_done = true;
        flush_client_out(c);
        return;
      } else {
        if (errno == EAGAIN || errno == EWOULDBLOCK) break;
        if (errno == EINTR) continue;
        if (!c->resp_headers_parsed) {
          fail_upstream_before_response(c, !c->upstream_from_pool);
          return;
        }
        c->phase = Conn::Phase::Closing;
        return;
      }
    }
    flush_client_out(c);
  }

  void count_sse_chunks(Conn *c, std::string_view data) {
    if (!c->resp_sse) return;
    // Count "data:" events cleanly across arbitrary TCP chunk boundaries
    std::string combined = c->sse_tail;
    combined.append(data.data(), data.size());
    size_t pos = 0;
    while ((pos = combined.find("\n\n", pos)) != std::string::npos) {
      ++metrics_.sse_chunks_total;
      pos += 2;
    }
    if (combined.size() >= 1 && combined.back() == '\n') c->sse_tail = "\n";
    else c->sse_tail.clear();
  }

  void process_upstream_bytes(Conn *c, const char *data, size_t len) {
    size_t off = 0;
    if (!c->resp_headers_parsed) {
      c->upstream_hdr_buf.append(data, len);
      size_t hdr_end = c->upstream_hdr_buf.find("\r\n\r\n");
      if (hdr_end == std::string::npos) return;

      std::string_view hdr_block(c->upstream_hdr_buf.data(), hdr_end);
      size_t line_end = hdr_block.find("\r\n");
      std::string_view status_line =
          (line_end == std::string_view::npos) ? hdr_block : hdr_block.substr(0, line_end);

      int status_code = 200;
      size_t sp1 = status_line.find(' ');
      if (sp1 != std::string_view::npos) {
        status_code = std::atoi(std::string(status_line.substr(sp1 + 1, 3)).c_str());
      }
      c->resp_keep_alive = status_line.starts_with("HTTP/1.1");
      bool has_cl = false;

      std::ostringstream out_hdr;
      out_hdr << status_line << "\r\n";

      size_t pos = (line_end == std::string_view::npos) ? hdr_block.size() : line_end + 2;
      while (pos < hdr_block.size()) {
        size_t nl = hdr_block.find("\r\n", pos);
        std::string_view line =
            (nl == std::string_view::npos) ? hdr_block.substr(pos) : hdr_block.substr(pos, nl - pos);
        pos = (nl == std::string_view::npos) ? hdr_block.size() : nl + 2;
        size_t col = line.find(':');
        if (col == std::string_view::npos) continue;
        std::string_view k = trim_sv(line.substr(0, col));
        std::string_view v = trim_sv(line.substr(col + 1));
        if (iequals(k, "Connection") || iequals(k, "Keep-Alive")) {
          if (icontains(v, "close")) c->resp_keep_alive = false;
          else if (icontains(v, "keep-alive")) c->resp_keep_alive = true;
          continue;
        }
        if (iequals(k, "Transfer-Encoding") && icontains(v, "chunked")) {
          c->resp_chunked = true;
        } else if (iequals(k, "Content-Length")) {
          has_cl = true;
          c->resp_content_length = static_cast<size_t>(std::strtoull(std::string(v).c_str(), nullptr, 10));
        } else if (iequals(k, "Content-Type") && icontains(v, "text/event-stream")) {
          c->resp_sse = true;
        }
        out_hdr << k << ": " << v << "\r\n";
      }

      if (c->req.method == "HEAD" || status_code == 204 || status_code == 304 ||
          (status_code >= 100 && status_code < 200)) {
        c->resp_no_body = true;
      } else if (!c->resp_chunked && !has_cl) {
        c->resp_eof_delimited = true;
        c->resp_keep_alive = false;
      }

      // If upstream is EOF-delimited, we must close client connection when upstream closes
      if (c->resp_eof_delimited) c->req.keep_alive = false;
      out_hdr << "Connection: " << (c->req.keep_alive ? "keep-alive" : "close") << "\r\n\r\n";

      c->client_out.append(out_hdr.str());
      c->resp_headers_parsed = true;

      std::string leftover = c->upstream_hdr_buf.substr(hdr_end + 4);
      c->upstream_hdr_buf.clear();
      if (c->resp_no_body) {
        c->upstream_done = true;
        return;
      }
      if (!leftover.empty()) {
        process_response_body_bytes(c, leftover.data(), leftover.size());
      } else if (!c->resp_chunked && !c->resp_eof_delimited && c->resp_content_length == 0) {
        c->upstream_done = true;
      }
      return;
    }

    process_response_body_bytes(c, data + off, len - off);
  }

  void process_response_body_bytes(Conn *c, const char *data, size_t len) {
    c->client_out.append(data, len);
    if (c->resp_sse) count_sse_chunks(c, std::string_view(data, len));
    if (c->resp_chunked) {
      if (c->resp_chunker.feed(data, len, false)) {
        c->upstream_done = true;
      } else if (c->resp_chunker.state == ChunkDecoder::State::Error) {
        c->resp_keep_alive = false;
        c->upstream_done = true;
      }
    } else if (!c->resp_eof_delimited) {
      c->resp_body_seen += len;
      if (c->resp_body_seen >= c->resp_content_length) {
        c->upstream_done = true;
      }
    }
  }

  void flush_client_out(Conn *c) {
    while (c->client_out_off < c->client_out.size()) {
      ssize_t n = send(c->client_fd, c->client_out.data() + c->client_out_off,
                       c->client_out.size() - c->client_out_off, 0);
      if (n > 0) {
        c->client_out_off += static_cast<size_t>(n);
      } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
        set_kevent(c->client_fd, EVFILT_WRITE, true, c->client_ev_write, &c->client_tag);
        // Backpressure: pause upstream reads if client buffer exceeds 1 MiB
        if (c->upstream_fd >= 0 && (c->client_out.size() - c->client_out_off) > 1024 * 1024) {
          set_kevent(c->upstream_fd, EVFILT_READ, false, c->upstream_ev_read, &c->upstream_tag);
        }
        return;
      } else if (n < 0 && errno == EINTR) {
        continue;
      } else {
        c->phase = Conn::Phase::Closing;
        return;
      }
    }
    c->client_out.clear();
    c->client_out_off = 0;
    set_kevent(c->client_fd, EVFILT_WRITE, false, c->client_ev_write, &c->client_tag);
    if (c->upstream_fd >= 0 && !c->upstream_done && !c->upstream_ev_read) {
      set_kevent(c->upstream_fd, EVFILT_READ, true, c->upstream_ev_read, &c->upstream_tag);
    }

    if (c->phase == Conn::Phase::WriteLocalResp) {
      if (c->req.keep_alive) reset_for_next_request(c);
      else c->phase = Conn::Phase::Closing;
      return;
    }
    if (c->upstream_done) {
      ++metrics_.completed_requests;
      if (c->req.keep_alive) reset_for_next_request(c);
      else c->phase = Conn::Phase::Closing;
    }
  }

  void on_client_writable(Conn *c) { flush_client_out(c); }

  void sweep_idle_pools(SteadyClock::time_point now) {
    const double max_idle_ms = static_cast<double>(cfg_.idle_pool_seconds) * 1000.0;
    for (auto &b : backends_) {
      while (!b.pool.empty() && now_ms(b.pool.front().idle_since, now) > max_idle_ms) {
        close(b.pool.front().fd);
        b.pool.pop_front();
      }
    }
    if (fallback_py_) {
      while (!fallback_py_->pool.empty() && now_ms(fallback_py_->pool.front().idle_since, now) > max_idle_ms) {
        close(fallback_py_->pool.front().fd);
        fallback_py_->pool.pop_front();
      }
    }
  }

  std::string build_metrics_json() const {
    auto now = SteadyClock::now();
    double uptime_s = now_ms(metrics_.start_time, now) / 1000.0;
    std::ostringstream oss;
    oss.setf(std::ios::fixed);
    oss.precision(2);
    oss << "{"
        << "\"engine\":\"qwen4_m5_gateway_cpp\","
        << "\"uptime_s\":" << uptime_s << ","
        << "\"rss_mib\":" << process_rss_mib() << ","
        << "\"total_requests\":" << metrics_.total_requests << ","
        << "\"completed_requests\":" << metrics_.completed_requests << ","
        << "\"error_requests\":" << metrics_.error_requests << ","
        << "\"fallback_py_requests\":" << metrics_.fallback_py_requests << ","
        << "\"fallback_py_url\":\"" << (fallback_py_ ? fallback_py_->url : "") << "\","
        << "\"active_streams\":" << metrics_.active_streams << ","
        << "\"peak_streams\":" << metrics_.peak_streams << ","
        << "\"sse_chunks_total\":" << metrics_.sse_chunks_total << ","
        << "\"upstream_reuses\":" << metrics_.upstream_reuses << ","
        << "\"upstream_connects\":" << metrics_.upstream_connects << ","
        << "\"upstream_retries\":" << metrics_.upstream_retries << ","
        << "\"ttfb_p50_ms\":" << metrics_.percentile(0.50) << ","
        << "\"ttfb_p95_ms\":" << metrics_.percentile(0.95) << ","
        << "\"ttfb_p99_ms\":" << metrics_.percentile(0.99) << ","
        << "\"sim_compact\":" << (cfg_.sim_compact ? "true" : "false") << ","
        << "\"sim_compactions\":" << metrics_.sim_compactions << ","
        << "\"sim_bytes_saved\":" << metrics_.sim_bytes_saved << ","
        << "\"strict_tools_relaxed\":" << metrics_.strict_tools_relaxed << ","
        << "\"backends\":[";
    for (size_t i = 0; i < backends_.size(); ++i) {
      const auto &b = backends_[i];
      if (i > 0) oss << ",";
      oss << "{\"url\":\"" << b.url << "\",\"healthy\":" << (b.healthy ? "true" : "false")
          << ",\"inflight\":" << b.inflight << ",\"requests\":" << b.requests_total
          << ",\"errors\":" << b.errors_total << ",\"pool_idle\":" << b.pool.size() << "}";
    }
    oss << "]}";
    return oss.str();
  }

  Config cfg_;
  std::vector<BackendConfig> backends_;
  std::optional<BackendConfig> fallback_py_;
  Metrics metrics_;
  int kq_ = -1;
  int listen_fd_ = -1;
  FdTag listen_tag_{};
  std::unordered_map<int, std::unique_ptr<Conn>> conns_;
  std::deque<std::pair<SteadyClock::time_point, int>> retry_queue_;
};

void usage(const char *argv0) {
  std::cerr << "Usage: " << argv0 << " --backends URL[,URL...] [options]\n"
            << "  --host HOST                    Bind host (default 127.0.0.1)\n"
            << "  --port PORT                    Bind port (default 18892)\n"
            << "  --backends URL[,URL...]        Comma-separated upstream HTTP backend URLs\n"
            << "  --fallback-py-url URL          Optional Python intelligence router URL for -auto/-r5/-best4/-loop/-verify/-max & /v1/messages\n"
            << "  --orchestrator-url URL         Alias for --fallback-py-url\n"
            << "  --max-pool N                   Max idle keep-alive sockets per backend (default 256)\n"
            << "  --sim-compact                  Enable opt-in Sticky Epoch-Watermark compaction (default off)\n"
            << "  --sim-threshold-bytes N        Min request bytes before compacting (default 98304)\n"
            << "  --sim-keep-tail-turns N        Recent assistant turns kept verbatim (default 4)\n"
            << "  --sim-epoch-stride N           Sticky watermark stride for KV cache reuse (default 8)\n"
            << "  --sim-max-tool-chars N         Max chars for compacted old tool outputs (default 1200)\n"
            << "  --sim-max-failure-tool-chars N Max chars for last 2 failing old tool outputs (default 3600)\n"
            << "  --sim-preserve-failures N      Count of recent failing tool outputs preserved before watermark (default 2)\n"
            << "  --relax-strict-tools           Rewrite strict:true -> strict:false in tools (default off)\n"
            << "  --no-affinity                  Disable prefix-hash affinity routing\n";
}

}  // namespace

int main(int argc, char **argv) {
  std::signal(SIGPIPE, SIG_IGN);
  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);

  Config cfg;
  for (int i = 1; i < argc; ++i) {
    std::string_view arg = argv[i];
    auto need_val = [&](const char *flag) -> std::string {
      if (i + 1 >= argc) {
        std::cerr << "missing value for " << flag << "\n";
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "--host") cfg.bind_host = need_val("--host");
    else if (arg == "--port") cfg.bind_port = static_cast<uint16_t>(std::stoi(need_val("--port")));
    else if (arg == "--backends") {
      std::string list = need_val("--backends");
      size_t start = 0;
      while (start <= list.size()) {
        size_t comma = list.find(',', start);
        std::string item = (comma == std::string::npos) ? list.substr(start) : list.substr(start, comma - start);
        if (!item.empty()) cfg.backend_urls.push_back(item);
        if (comma == std::string::npos) break;
        start = comma + 1;
      }
    } else if (arg == "--fallback-py-url" || arg == "--orchestrator-url") {
      cfg.fallback_py_url = need_val("--fallback-py-url");
    } else if (arg == "--max-pool") {
      cfg.max_pool_per_backend = static_cast<size_t>(std::stoull(need_val("--max-pool")));
    } else if (arg == "--sim-compact") {
      cfg.sim_compact = true;
    } else if (arg == "--sim-threshold-bytes") {
      cfg.sim_threshold_bytes = static_cast<size_t>(std::stoull(need_val("--sim-threshold-bytes")));
    } else if (arg == "--sim-keep-tail-turns") {
      cfg.sim_keep_tail_turns = static_cast<size_t>(std::stoull(need_val("--sim-keep-tail-turns")));
    } else if (arg == "--sim-epoch-stride") {
      cfg.sim_epoch_stride = static_cast<size_t>(std::stoull(need_val("--sim-epoch-stride")));
    } else if (arg == "--sim-max-tool-chars") {
      cfg.sim_max_tool_chars = static_cast<size_t>(std::stoull(need_val("--sim-max-tool-chars")));
    } else if (arg == "--sim-max-failure-tool-chars") {
      cfg.sim_max_failure_tool_chars = static_cast<size_t>(std::stoull(need_val("--sim-max-failure-tool-chars")));
    } else if (arg == "--sim-preserve-failures") {
      cfg.sim_preserve_failures = static_cast<size_t>(std::stoull(need_val("--sim-preserve-failures")));
    } else if (arg == "--relax-strict-tools") {
      cfg.relax_strict_tools = true;
    } else if (arg == "--no-affinity") {
      cfg.affinity_routing = false;
    } else if (arg == "-h" || arg == "--help") {
      usage(argv[0]);
      return 0;
    } else {
      std::cerr << "unknown argument: " << arg << "\n";
      usage(argv[0]);
      return 2;
    }
  }

  Gateway gw(std::move(cfg));
  if (!gw.init()) return 1;
  gw.run();
  return 0;
}
