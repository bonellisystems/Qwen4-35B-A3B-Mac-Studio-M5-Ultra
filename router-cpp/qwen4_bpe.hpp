#pragma once
// Zero-dependency C++20 Qwen4 Byte-Level BPE Tokenizer, Incremental UTF-8 Streaming
// Detokenizer, and Qwen4 ChatML / Thinking Prompt Renderer.
//
// Features:
//   - Loads standard HuggingFace `tokenizer.json` (248K vocab, 247K merges, added_tokens,
//     `ignore_merges`) into flat open-addressing hash tables (~100 ms load, ~30 MiB RAM).
//   - Exact hand-written UTF-8 DFA for Qwen2/4 pre-tokenization regex:
//       (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|
//       ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
//   - Pre-decodes GPT-2 ByteLevel vocab/merges directly to raw bytes at load time ->
//     zero byte-to-unicode conversion and zero string allocations during BPE encoding!
//   - RFC-3629 incremental streaming UTF-8 detokenizer holding incomplete multi-byte
//     sequences cleanly across 1-token-at-a-time streaming steps.
//   - Qwen4 ChatML prompt renderer with exact `reasoning_effort` (`xhigh`/`high`/`low`/`off`),
//     `generation_prompt_tokens`, `head_tokens`, and `<think>...</think>` stream splitter.

#include "qwen4_unicode_tables.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <optional>
#include <queue>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace qwen4_bpe {

inline constexpr uint32_t kInvalidId = 0xFFFFFFFFU;
inline constexpr uint32_t kDefaultEosTokenId = 248046U;      // <|im_end|>
inline constexpr uint32_t kDefaultEotTokenId = 248044U;      // <|endoftext|>
inline constexpr uint32_t kDefaultImStartId = 248045U;       // <|im_start|>
inline constexpr uint32_t kDefaultImEndId = 248046U;         // <|im_end|>
inline constexpr uint32_t kDefaultThinkStartId = 248068U;    // <think>
inline constexpr uint32_t kDefaultThinkEndId = 248069U;      // </think>
inline constexpr uint32_t kDefaultToolCallStartId = 248058U; // <tool_call>
inline constexpr uint32_t kDefaultToolCallEndId = 248059U;   // </tool_call>

namespace detail {

[[nodiscard]] inline uint64_t hash_bytes(std::string_view sv) noexcept {
  // Fast FNV-1a + avalanche mix
  uint64_t h = 14695981039346656037ULL;
  for (unsigned char c : sv) {
    h ^= c;
    h *= 1099511628211ULL;
  }
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdULL;
  h ^= h >> 33;
  return h ? h : 1ULL;
}

[[nodiscard]] inline uint64_t hash_u64(uint64_t x) noexcept {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

// Decode one UTF-8 codepoint at s[pos..end). Advances pos by 1..4 bytes.
[[nodiscard]] inline uint32_t decode_utf8(std::string_view s, size_t &pos) noexcept {
  const unsigned char b0 = static_cast<unsigned char>(s[pos]);
  if (b0 < 0x80) {
    ++pos;
    return b0;
  }
  const size_t rem = s.size() - pos;
  if ((b0 & 0xE0) == 0xC0 && rem >= 2) {
    const unsigned char b1 = static_cast<unsigned char>(s[pos + 1]);
    if ((b1 & 0xC0) == 0x80) {
      const uint32_t cp = (static_cast<uint32_t>(b0 & 0x1F) << 6) | static_cast<uint32_t>(b1 & 0x3F);
      if (cp >= 0x80) {
        pos += 2;
        return cp;
      }
    }
  } else if ((b0 & 0xF0) == 0xE0 && rem >= 3) {
    const unsigned char b1 = static_cast<unsigned char>(s[pos + 1]);
    const unsigned char b2 = static_cast<unsigned char>(s[pos + 2]);
    if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80) {
      const uint32_t cp = (static_cast<uint32_t>(b0 & 0x0F) << 12) |
                          (static_cast<uint32_t>(b1 & 0x3F) << 6) | static_cast<uint32_t>(b2 & 0x3F);
      if (cp >= 0x800 && !(cp >= 0xD800 && cp <= 0xDFFF)) {
        pos += 3;
        return cp;
      }
    }
  } else if ((b0 & 0xF8) == 0xF0 && rem >= 4) {
    const unsigned char b1 = static_cast<unsigned char>(s[pos + 1]);
    const unsigned char b2 = static_cast<unsigned char>(s[pos + 2]);
    const unsigned char b3 = static_cast<unsigned char>(s[pos + 3]);
    if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80) {
      const uint32_t cp = (static_cast<uint32_t>(b0 & 0x07) << 18) |
                          (static_cast<uint32_t>(b1 & 0x3F) << 12) |
                          (static_cast<uint32_t>(b2 & 0x3F) << 6) | static_cast<uint32_t>(b3 & 0x3F);
      if (cp >= 0x10000 && cp <= 0x10FFFF) {
        pos += 4;
        return cp;
      }
    }
  }
  ++pos;
  return 0xFFFDu;
}

inline void append_utf8(std::string &out, uint32_t cp) {
  if (cp < 0x80) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

// Build GPT-2 ByteLevel reverse lookup table: unicode codepoint (0..511) -> byte (0..255), or -1.
inline std::array<int16_t, 512> make_gpt2_unicode_to_byte() noexcept {
  std::array<int16_t, 512> tbl{};
  tbl.fill(-1);
  std::array<bool, 256> direct{};
  auto mark = [&](int lo, int hi) {
    for (int b = lo; b <= hi; ++b) {
      direct[static_cast<size_t>(b)] = true;
      tbl[static_cast<size_t>(b)] = static_cast<int16_t>(b);
    }
  };
  mark(0x21, 0x7E);
  mark(0xA1, 0xAC);
  mark(0xAE, 0xFF);
  int next_cp = 256;
  for (int b = 0; b < 256; ++b) {
    if (!direct[static_cast<size_t>(b)]) {
      tbl[static_cast<size_t>(next_cp++)] = static_cast<int16_t>(b);
    }
  }
  return tbl;
}

inline bool decode_bytelevel_token(std::string_view bl_utf8, const std::array<int16_t, 512> &u2b,
                                   std::string &raw_out) {
  raw_out.clear();
  raw_out.reserve(bl_utf8.size());
  size_t pos = 0;
  while (pos < bl_utf8.size()) {
    const uint32_t cp = decode_utf8(bl_utf8, pos);
    if (cp >= 512 || u2b[cp] < 0) return false;
    raw_out.push_back(static_cast<char>(static_cast<uint8_t>(u2b[cp])));
  }
  return true;
}

// Fast minimal JSON streaming scanner for HuggingFace tokenizer.json
struct JsonScanner {
  std::string_view s;
  size_t p = 0;

  void skip_ws() noexcept {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p;
  }

  bool consume(char c) noexcept {
    skip_ws();
    if (p < s.size() && s[p] == c) {
      ++p;
      return true;
    }
    return false;
  }

  static int hex_val(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  }

  bool parse_hex4(uint32_t &out) noexcept {
    if (p + 4 > s.size()) return false;
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
      const int d = hex_val(s[p++]);
      if (d < 0) return false;
      v = (v << 4) | static_cast<uint32_t>(d);
    }
    out = v;
    return true;
  }

  bool parse_string(std::string &out) {
    skip_ws();
    if (p >= s.size() || s[p] != '"') return false;
    ++p;
    out.clear();
    const size_t start = p;
    // Fast scan when there are no escapes
    while (p < s.size() && s[p] != '"' && s[p] != '\\') ++p;
    if (p < s.size() && s[p] == '"') {
      out.assign(s.data() + start, p - start);
      ++p;
      return true;
    }
    out.append(s.data() + start, p - start);
    while (p < s.size()) {
      const char c = s[p++];
      if (c == '"') return true;
      if (c == '\\') {
        if (p >= s.size()) return false;
        const char e = s[p++];
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            uint32_t u1 = 0;
            if (!parse_hex4(u1)) return false;
            if (u1 >= 0xD800 && u1 <= 0xDBFF && p + 6 <= s.size() && s[p] == '\\' && s[p + 1] == 'u') {
              p += 2;
              uint32_t u2 = 0;
              if (!parse_hex4(u2)) return false;
              if (u2 >= 0xDC00 && u2 <= 0xDFFF) {
                const uint32_t cp = 0x10000u + (((u1 - 0xD800u) << 10) | (u2 - 0xDC00u));
                append_utf8(out, cp);
              } else {
                append_utf8(out, 0xFFFDu);
              }
            } else {
              append_utf8(out, u1);
            }
            break;
          }
          default: return false;
        }
      } else {
        out.push_back(c);
      }
    }
    return false;
  }

  bool parse_uint64(uint64_t &out) noexcept {
    skip_ws();
    if (p >= s.size() || s[p] < '0' || s[p] > '9') return false;
    uint64_t v = 0;
    while (p < s.size() && s[p] >= '0' && s[p] <= '9') {
      v = v * 10 + static_cast<uint64_t>(s[p++] - '0');
    }
    out = v;
    return true;
  }

  bool parse_bool(bool &out) noexcept {
    skip_ws();
    if (s.substr(p, 4) == "true") {
      p += 4;
      out = true;
      return true;
    }
    if (s.substr(p, 5) == "false") {
      p += 5;
      out = false;
      return true;
    }
    return false;
  }

  bool skip_value() {
    skip_ws();
    if (p >= s.size()) return false;
    const char c = s[p];
    if (c == '"') {
      ++p;
      while (p < s.size()) {
        if (s[p] == '\\') {
          p += 2;
        } else if (s[p] == '"') {
          ++p;
          return true;
        } else {
          ++p;
        }
      }
      return false;
    }
    if (c == '{') {
      ++p;
      skip_ws();
      if (p < s.size() && s[p] == '}') {
        ++p;
        return true;
      }
      while (p < s.size()) {
        if (!skip_value()) return false;
        if (!consume(':')) return false;
        if (!skip_value()) return false;
        skip_ws();
        if (p < s.size() && s[p] == ',') {
          ++p;
          continue;
        }
        if (p < s.size() && s[p] == '}') {
          ++p;
          return true;
        }
        return false;
      }
      return false;
    }
    if (c == '[') {
      ++p;
      skip_ws();
      if (p < s.size() && s[p] == ']') {
        ++p;
        return true;
      }
      while (p < s.size()) {
        if (!skip_value()) return false;
        skip_ws();
        if (p < s.size() && s[p] == ',') {
          ++p;
          continue;
        }
        if (p < s.size() && s[p] == ']') {
          ++p;
          return true;
        }
        return false;
      }
      return false;
    }
    // primitive: number, true, false, null
    const size_t start = p;
    while (p < s.size() && s[p] != ',' && s[p] != '}' && s[p] != ']' && s[p] != ' ' &&
           s[p] != '\t' && s[p] != '\r' && s[p] != '\n') {
      ++p;
    }
    return p > start;
  }
};

// Open-addressing flat hash map: (left_id, right_id) -> (rank, merged_id)
class FlatMergeTable {
 public:
  struct Entry {
    uint64_t key = kEmptyKey;
    uint32_t rank = 0;
    uint32_t merged_id = kInvalidId;
  };
  static constexpr uint64_t kEmptyKey = ~0ULL;

  void init(size_t expected_items) {
    size_t cap = 16;
    while (cap < expected_items * 2 + 16) cap <<= 1;
    mask_ = cap - 1;
    table_.assign(cap, Entry{});
  }

  void insert(uint32_t a, uint32_t b, uint32_t rank, uint32_t merged_id) noexcept {
    const uint64_t key = (uint64_t{a} << 32) | b;
    size_t idx = static_cast<size_t>(hash_u64(key)) & mask_;
    while (true) {
      if (table_[idx].key == kEmptyKey) {
        table_[idx] = Entry{key, rank, merged_id};
        return;
      }
      if (table_[idx].key == key) return;  // keep first (lowest rank)
      idx = (idx + 1) & mask_;
    }
  }

  [[nodiscard]] const Entry *find(uint32_t a, uint32_t b) const noexcept {
    if (table_.empty()) return nullptr;
    const uint64_t key = (uint64_t{a} << 32) | b;
    size_t idx = static_cast<size_t>(hash_u64(key)) & mask_;
    while (true) {
      const Entry &e = table_[idx];
      if (e.key == key) return &e;
      if (e.key == kEmptyKey) return nullptr;
      idx = (idx + 1) & mask_;
    }
  }

 private:
  std::vector<Entry> table_;
  size_t mask_ = 0;
};

// Open-addressing flat hash map: raw byte piece -> token id (references id_to_raw directly!)
class FlatVocabTable {
 public:
  struct Slot {
    uint64_t hash = 0;  // 0 = empty
    uint32_t id = kInvalidId;
  };

  void init(size_t expected_items) {
    size_t cap = 16;
    while (cap < expected_items * 2 + 16) cap <<= 1;
    mask_ = cap - 1;
    slots_.assign(cap, Slot{});
  }

  void insert(uint32_t id, const std::vector<std::string> &id_to_raw) noexcept {
    const std::string_view key = id_to_raw[id];
    const uint64_t h = hash_bytes(key);
    size_t idx = static_cast<size_t>(h) & mask_;
    while (true) {
      if (slots_[idx].hash == 0) {
        slots_[idx] = Slot{h, id};
        return;
      }
      if (slots_[idx].hash == h && id_to_raw[slots_[idx].id] == key) return;
      idx = (idx + 1) & mask_;
    }
  }

  [[nodiscard]] uint32_t find(std::string_view key, const std::vector<std::string> &id_to_raw) const noexcept {
    if (slots_.empty()) return kInvalidId;
    const uint64_t h = hash_bytes(key);
    size_t idx = static_cast<size_t>(h) & mask_;
    while (true) {
      const Slot &sl = slots_[idx];
      if (sl.hash == 0) return kInvalidId;
      if (sl.hash == h && id_to_raw[sl.id] == key) return sl.id;
      idx = (idx + 1) & mask_;
    }
  }

 private:
  std::vector<Slot> slots_;
  size_t mask_ = 0;
};

// Exact Qwen2/4 UTF-8 Pre-tokenizer emitting byte spans [start, end) into callback `fn`.
// Matches:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|
//    ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
template <typename Callback>
inline void pretokenize_qwen4(std::string_view text, Callback &&cb) {
  using namespace unicode;
  const size_t n = text.size();
  size_t pos = 0;

  auto peek_cp = [&](size_t at, size_t &next_at) noexcept -> uint32_t {
    next_at = at;
    return decode_utf8(text, next_at);
  };
  auto is_rn = [](uint32_t cp) noexcept { return cp == '\r' || cp == '\n'; };
  auto is_lm = [](uint32_t cp) noexcept { return is_letter(cp) || is_mark(cp); };
  auto is_punct_other = [](uint32_t cp) noexcept {
    return !is_whitespace(cp) && !is_letter(cp) && !is_mark(cp) && !is_number(cp);
  };
  auto to_lower_ascii = [](char c) noexcept -> char {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + 32) : c;
  };

  while (pos < n) {
    // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (text[pos] == '\'' && pos + 1 < n) {
      const char c1 = to_lower_ascii(text[pos + 1]);
      if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
        cb(text.substr(pos, 2));
        pos += 2;
        continue;
      }
      if (pos + 2 < n) {
        const char c2 = to_lower_ascii(text[pos + 2]);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
          cb(text.substr(pos, 3));
          pos += 3;
          continue;
        }
      }
    }

    size_t p1 = pos;
    const uint32_t cp0 = decode_utf8(text, p1);

    // Branch 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    if (is_lm(cp0)) {
      size_t end = p1;
      while (end < n) {
        size_t nxt = end;
        const uint32_t c = decode_utf8(text, nxt);
        if (!is_lm(c)) break;
        end = nxt;
      }
      cb(text.substr(pos, end - pos));
      pos = end;
      continue;
    }
    if (!is_rn(cp0) && !is_number(cp0) && p1 < n) {
      size_t p2 = p1;
      const uint32_t cp1 = decode_utf8(text, p2);
      if (is_lm(cp1)) {
        size_t end = p2;
        while (end < n) {
          size_t nxt = end;
          const uint32_t c = decode_utf8(text, nxt);
          if (!is_lm(c)) break;
          end = nxt;
        }
        cb(text.substr(pos, end - pos));
        pos = end;
        continue;
      }
    }

    // Branch 3: \p{N}
    if (is_number(cp0)) {
      cb(text.substr(pos, p1 - pos));
      pos = p1;
      continue;
    }

    // Branch 4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    {
      size_t scan = pos;
      bool matched = false;
      if (is_punct_other(cp0)) {
        scan = p1;
        matched = true;
      } else if (cp0 == ' ' && p1 < n) {
        size_t p2 = p1;
        const uint32_t cp1 = decode_utf8(text, p2);
        if (is_punct_other(cp1)) {
          scan = p2;
          matched = true;
        }
      }
      if (matched) {
        while (scan < n) {
          size_t nxt = scan;
          const uint32_t c = decode_utf8(text, nxt);
          if (!is_punct_other(c)) break;
          scan = nxt;
        }
        while (scan < n && (text[scan] == '\r' || text[scan] == '\n')) ++scan;
        cb(text.substr(pos, scan - pos));
        pos = scan;
        continue;
      }
    }

    // Branches 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+
    if (is_whitespace(cp0)) {
      size_t scan = p1;
      size_t last_rn_end = is_rn(cp0) ? p1 : 0;
      size_t prev_ws_end = pos;
      size_t ws_count = 1;
      while (scan < n) {
        size_t nxt = scan;
        const uint32_t c = peek_cp(scan, nxt);
        if (!is_whitespace(c)) break;
        prev_ws_end = scan;
        scan = nxt;
        ++ws_count;
        if (is_rn(c)) last_rn_end = scan;
      }
      // Branch 5: \s*[\r\n]+
      if (last_rn_end > 0) {
        cb(text.substr(pos, last_rn_end - pos));
        pos = last_rn_end;
        continue;
      }
      // Branch 6: \s+(?!\S)
      if (scan == n) {
        cb(text.substr(pos, scan - pos));
        pos = scan;
        continue;
      }
      if (ws_count >= 2) {
        cb(text.substr(pos, prev_ws_end - pos));
        pos = prev_ws_end;
        continue;
      }
      // Branch 7: \s+ (single whitespace followed by \S)
      cb(text.substr(pos, p1 - pos));
      pos = p1;
      continue;
    }

    // Fallback (unreachable for valid UTF-8, ensures guaranteed forward progress)
    cb(text.substr(pos, p1 - pos));
    pos = p1;
  }
}

}  // namespace detail

struct AddedToken {
  uint32_t id = kInvalidId;
  std::string content;
  bool special = false;
  bool lstrip = false;
  bool rstrip = false;
};

struct ChatMessage {
  std::string role;
  std::string content;
  std::string reasoning_content;
};

class Qwen4Tokenizer {
 public:
  bool load_from_file(const std::string &path, std::string *err_out = nullptr) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
      if (err_out) *err_out = "cannot open tokenizer file: " + path;
      return false;
    }
    const auto sz = f.tellg();
    if (sz <= 0) {
      if (err_out) *err_out = "empty tokenizer file: " + path;
      return false;
    }
    std::string buf(static_cast<size_t>(sz), '\0');
    f.seekg(0, std::ios::beg);
    if (!f.read(buf.data(), sz)) {
      if (err_out) *err_out = "failed reading tokenizer file: " + path;
      return false;
    }
    return load_from_json(buf, err_out);
  }

  bool load_from_json(std::string_view json_text, std::string *err_out = nullptr) {
    reset();
    const auto u2b = detail::make_gpt2_unicode_to_byte();
    detail::JsonScanner sc{json_text, 0};
    if (!sc.consume('{')) {
      if (err_out) *err_out = "tokenizer.json does not start with '{'";
      return false;
    }

    std::vector<std::pair<std::string, uint32_t>> raw_vocab_entries;
    raw_vocab_entries.reserve(262144);
    std::vector<std::pair<std::string, std::string>> raw_merges;
    raw_merges.reserve(262144);
    uint32_t max_id = 0;

    std::string key;
    bool first = true;
    while (true) {
      sc.skip_ws();
      if (sc.p < sc.s.size() && sc.s[sc.p] == '}') {
        ++sc.p;
        break;
      }
      if (!first && !sc.consume(',')) {
        if (err_out) *err_out = "expected ',' in root tokenizer.json object";
        return false;
      }
      first = false;
      if (!sc.parse_string(key) || !sc.consume(':')) {
        if (err_out) *err_out = "malformed key in root tokenizer.json";
        return false;
      }
      if (key == "added_tokens") {
        if (!parse_added_tokens(sc, max_id)) {
          if (err_out) *err_out = "failed parsing added_tokens";
          return false;
        }
      } else if (key == "model") {
        if (!parse_model(sc, u2b, raw_vocab_entries, raw_merges, max_id)) {
          if (err_out) *err_out = "failed parsing model section";
          return false;
        }
      } else {
        if (!sc.skip_value()) {
          if (err_out) *err_out = "failed skipping field: " + key;
          return false;
        }
      }
    }

    if (raw_vocab_entries.empty()) {
      if (err_out) *err_out = "tokenizer.json had empty vocab";
      return false;
    }

    const size_t total_size = static_cast<size_t>(max_id) + 1;
    id_to_raw_.assign(total_size, {});
    id_is_special_.assign(total_size, 0);
    byte_to_id_.fill(kInvalidId);

    // Populate base vocab raw bytes + raw_vocab_ flat table
    raw_vocab_.init(raw_vocab_entries.size());
    for (auto &[raw, tid] : raw_vocab_entries) {
      if (raw.size() == 1) {
        byte_to_id_[static_cast<unsigned char>(raw[0])] = tid;
      }
      id_to_raw_[tid] = std::move(raw);
      raw_vocab_.insert(tid, id_to_raw_);
    }

    // Populate added tokens (override id_to_raw_ & special flags, index by first byte longest-first)
    added_first_byte_.fill(false);
    for (auto &b : added_buckets_) b.clear();
    for (const auto &at : added_tokens_) {
      if (at.id < id_to_raw_.size()) {
        id_to_raw_[at.id] = at.content;
        id_is_special_[at.id] = at.special ? 1 : 0;
      }
      if (!at.content.empty()) {
        const unsigned char fb = static_cast<unsigned char>(at.content[0]);
        added_first_byte_[fb] = true;
        added_buckets_[fb].push_back(&at);
      }
      // Resolve key control token IDs dynamically from tokenizer.json
      if (at.content == "<|im_start|>") im_start_id_ = at.id;
      else if (at.content == "<|im_end|>") im_end_id_ = at.id;
      else if (at.content == "<|endoftext|>") eot_id_ = at.id;
      else if (at.content == "<think>") think_start_id_ = at.id;
      else if (at.content == "</think>") think_end_id_ = at.id;
      else if (at.content == "<tool_call>") tool_call_start_id_ = at.id;
      else if (at.content == "</tool_call>") tool_call_end_id_ = at.id;
    }
    for (auto &bucket : added_buckets_) {
      std::sort(bucket.begin(), bucket.end(), [](const AddedToken *a, const AddedToken *b) {
        return a->content.size() > b->content.size();
      });
    }

    // Populate integer-ID BPE merge table
    merges_.init(raw_merges.size());
    std::string combined;
    std::string raw_a, raw_b;
    for (uint32_t rank = 0; rank < raw_merges.size(); ++rank) {
      if (!detail::decode_bytelevel_token(raw_merges[rank].first, u2b, raw_a)) continue;
      if (!detail::decode_bytelevel_token(raw_merges[rank].second, u2b, raw_b)) continue;
      const uint32_t id_a = raw_vocab_.find(raw_a, id_to_raw_);
      const uint32_t id_b = raw_vocab_.find(raw_b, id_to_raw_);
      if (id_a == kInvalidId || id_b == kInvalidId) continue;
      combined.assign(raw_a);
      combined.append(raw_b);
      const uint32_t id_ab = raw_vocab_.find(combined, id_to_raw_);
      if (id_ab == kInvalidId) continue;
      merges_.insert(id_a, id_b, rank, id_ab);
    }

    // Verify all 256 byte tokens exist
    for (int b = 0; b < 256; ++b) {
      if (byte_to_id_[static_cast<size_t>(b)] == kInvalidId) {
        if (err_out) *err_out = "missing single-byte token in vocab";
        return false;
      }
    }
    loaded_ = true;
    return true;
  }

  [[nodiscard]] bool loaded() const noexcept { return loaded_; }
  [[nodiscard]] size_t vocab_size() const noexcept { return id_to_raw_.size(); }
  [[nodiscard]] uint32_t im_start_id() const noexcept { return im_start_id_; }
  [[nodiscard]] uint32_t im_end_id() const noexcept { return im_end_id_; }
  [[nodiscard]] uint32_t eot_id() const noexcept { return eot_id_; }
  [[nodiscard]] uint32_t think_start_id() const noexcept { return think_start_id_; }
  [[nodiscard]] uint32_t think_end_id() const noexcept { return think_end_id_; }
  [[nodiscard]] uint32_t tool_call_start_id() const noexcept { return tool_call_start_id_; }
  [[nodiscard]] uint32_t tool_call_end_id() const noexcept { return tool_call_end_id_; }

  [[nodiscard]] std::string_view token_bytes(uint32_t id) const noexcept {
    if (id < id_to_raw_.size()) return id_to_raw_[id];
    return {};
  }

  [[nodiscard]] bool is_special(uint32_t id) const noexcept {
    return id < id_is_special_.size() && id_is_special_[id] != 0;
  }

  // Encode text into token IDs (appends to `out`).
  // When `parse_added_tokens == true`, matches HuggingFace `encode(text, add_special_tokens=False)`.
  void encode(std::string_view text, std::vector<uint32_t> &out, bool parse_added_tokens = true) const {
    if (!loaded_ || text.empty()) return;
    if (!parse_added_tokens) {
      encode_ordinary(text, out);
      return;
    }

    size_t seg_start = 0;
    size_t pos = 0;
    while (pos < text.size()) {
      const unsigned char c = static_cast<unsigned char>(text[pos]);
      if (added_first_byte_[c]) {
        const AddedToken *hit = nullptr;
        for (const AddedToken *cand : added_buckets_[c]) {
          const size_t clen = cand->content.size();
          if (pos + clen <= text.size() &&
              std::memcmp(text.data() + pos, cand->content.data(), clen) == 0) {
            hit = cand;
            break;
          }
        }
        if (hit) {
          if (pos > seg_start) encode_ordinary(text.substr(seg_start, pos - seg_start), out);
          out.push_back(hit->id);
          pos += hit->content.size();
          seg_start = pos;
          continue;
        }
      }
      ++pos;
    }
    if (seg_start < text.size()) {
      encode_ordinary(text.substr(seg_start), out);
    }
  }

  [[nodiscard]] std::vector<uint32_t> encode(std::string_view text, bool parse_added_tokens = true) const {
    std::vector<uint32_t> out;
    out.reserve(text.size() / 3 + 8);
    encode(text, out, parse_added_tokens);
    return out;
  }

  // Batch decode token IDs to UTF-8 string (exact RFC-3629 replacement on invalid bytes).
  [[nodiscard]] std::string decode(std::span<const uint32_t> ids, bool skip_special = false) const {
    std::string raw;
    raw.reserve(ids.size() * 4);
    for (uint32_t id : ids) {
      if (skip_special && is_special(id)) continue;
      raw.append(token_bytes(id));
    }
    std::string out;
    out.reserve(raw.size());
    size_t pos = 0;
    while (pos < raw.size()) {
      const uint32_t cp = detail::decode_utf8(raw, pos);
      detail::append_utf8(out, cp);
    }
    return out;
  }

  // Normalize reasoning_effort aliases to Qwen4's exact template strings ("xhigh", "high", "low", "off").
  [[nodiscard]] static std::string normalize_effort(std::string_view raw_effort,
                                                    std::optional<bool> enable_thinking = std::nullopt) {
    if (enable_thinking.has_value() && !(*enable_thinking)) return "off";
    std::string low;
    low.reserve(raw_effort.size());
    for (char c : raw_effort) low.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c + 32) : c);
    if (low == "off" || low == "none" || low == "disabled") return "off";
    if (low == "low") return "low";
    if (low == "xhigh" || low == "extra-high" || low == "max") return "xhigh";
    if (low == "high" || low == "medium" || low.empty()) return "high";
    return "high";
  }

  // Render & tokenize Qwen4 ChatML messages directly into token IDs (matching chat_template.jinja!).
  // Also reports `generation_prompt_tokens` and `head_tokens` for Splash KV prefix caching.
  void encode_chat(const std::vector<ChatMessage> &messages, std::string_view effort_in,
                   std::vector<uint32_t> &out, uint32_t *generation_prompt_tokens_out = nullptr,
                   uint32_t *head_tokens_out = nullptr, bool add_generation_prompt = true,
                   bool preserve_thinking = true, bool parse_special_in_content = false) const {
    const std::string effort = normalize_effort(effort_in);

    auto trim_ws = [](std::string_view sv) noexcept -> std::string_view {
      while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n'))
        sv.remove_prefix(1);
      while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n'))
        sv.remove_suffix(1);
      return sv;
    };

    const uint32_t nl_id = byte_to_id_[static_cast<unsigned char>('\n')];

    // 1. Control header: <|im_start|>system\nReasoning effort is set to <effort>.<|im_end|>\n
    out.push_back(im_start_id_);
    std::string hdr = "system\nReasoning effort is set to ";
    hdr.append(effort);
    hdr.push_back('.');
    encode_ordinary(hdr, out);
    out.push_back(im_end_id_);
    out.push_back(nl_id);

    size_t head_end = out.size();
    bool in_head = true;

    int last_user = -1;
    if (!preserve_thinking) {
      for (size_t i = 0; i < messages.size(); ++i) {
        if (messages[i].role == "user") last_user = static_cast<int>(i);
      }
    }

    for (size_t i = 0; i < messages.size(); ++i) {
      const auto &m = messages[i];
      const std::string_view role = (m.role == "developer") ? std::string_view("system") : std::string_view(m.role);
      if (role == "system" || role == "user") {
        out.push_back(im_start_id_);
        encode_ordinary(role, out);
        out.push_back(nl_id);
        encode(m.content, out, parse_special_in_content);
        out.push_back(im_end_id_);
        out.push_back(nl_id);
        if (role == "system" && in_head) {
          head_end = out.size();
        } else {
          in_head = false;
        }
      } else if (role == "assistant") {
        in_head = false;
        std::string_view rc = (!preserve_thinking && static_cast<int>(i) < last_user)
                                  ? std::string_view{}
                                  : trim_ws(m.reasoning_content);
        std::string_view body = trim_ws(m.content);
        out.push_back(im_start_id_);
        encode_ordinary("assistant\n", out);
        out.push_back(think_start_id_);
        if (!(effort == "off" && rc.empty()) && !rc.empty()) {
          encode(rc, out, parse_special_in_content);
        }
        out.push_back(think_end_id_);
        if (!body.empty()) encode(body, out, parse_special_in_content);
        out.push_back(im_end_id_);
        out.push_back(nl_id);
      } else if (role == "tool") {
        in_head = false;
        out.push_back(im_start_id_);
        encode_ordinary("tool\n", out);
        encode(m.content, out, parse_special_in_content);
        out.push_back(nl_id);
        out.push_back(im_end_id_);
        out.push_back(nl_id);
      }
    }

    uint32_t gen_prompt_toks = 0;
    if (add_generation_prompt) {
      const size_t before_gen = out.size();
      out.push_back(im_start_id_);
      encode_ordinary("assistant\n", out);
      out.push_back(think_start_id_);
      if (effort == "off") out.push_back(think_end_id_);
      gen_prompt_toks = static_cast<uint32_t>(out.size() - before_gen);
    }

    if (generation_prompt_tokens_out) {
      *generation_prompt_tokens_out = (gen_prompt_toks < out.size()) ? gen_prompt_toks : 0U;
    }
    if (head_tokens_out) {
      *head_tokens_out = (head_end > 0 && head_end < out.size()) ? static_cast<uint32_t>(head_end) : 0U;
    }
  }

 private:
  void reset() {
    loaded_ = false;
    ignore_merges_ = true;
    id_to_raw_.clear();
    id_is_special_.clear();
    added_tokens_.clear();
    added_first_byte_.fill(false);
    for (auto &b : added_buckets_) b.clear();
    byte_to_id_.fill(kInvalidId);
    im_start_id_ = kDefaultImStartId;
    im_end_id_ = kDefaultImEndId;
    eot_id_ = kDefaultEotTokenId;
    think_start_id_ = kDefaultThinkStartId;
    think_end_id_ = kDefaultThinkEndId;
    tool_call_start_id_ = kDefaultToolCallStartId;
    tool_call_end_id_ = kDefaultToolCallEndId;
  }

  bool parse_added_tokens(detail::JsonScanner &sc, uint32_t &max_id) {
    if (!sc.consume('[')) return false;
    sc.skip_ws();
    if (sc.p < sc.s.size() && sc.s[sc.p] == ']') {
      ++sc.p;
      return true;
    }
    std::string k, sv;
    while (true) {
      if (!sc.consume('{')) return false;
      AddedToken at;
      bool first = true;
      while (true) {
        sc.skip_ws();
        if (sc.p < sc.s.size() && sc.s[sc.p] == '}') {
          ++sc.p;
          break;
        }
        if (!first && !sc.consume(',')) return false;
        first = false;
        if (!sc.parse_string(k) || !sc.consume(':')) return false;
        if (k == "id") {
          uint64_t v = 0;
          if (!sc.parse_uint64(v)) return false;
          at.id = static_cast<uint32_t>(v);
          if (at.id > max_id) max_id = at.id;
        } else if (k == "content") {
          if (!sc.parse_string(at.content)) return false;
        } else if (k == "special") {
          if (!sc.parse_bool(at.special)) return false;
        } else if (k == "lstrip") {
          if (!sc.parse_bool(at.lstrip)) return false;
        } else if (k == "rstrip") {
          if (!sc.parse_bool(at.rstrip)) return false;
        } else {
          if (!sc.skip_value()) return false;
        }
      }
      if (at.id != kInvalidId) added_tokens_.push_back(std::move(at));
      sc.skip_ws();
      if (sc.p < sc.s.size() && sc.s[sc.p] == ',') {
        ++sc.p;
        continue;
      }
      if (sc.p < sc.s.size() && sc.s[sc.p] == ']') {
        ++sc.p;
        return true;
      }
      return false;
    }
  }

  bool parse_model(detail::JsonScanner &sc, const std::array<int16_t, 512> &u2b,
                   std::vector<std::pair<std::string, uint32_t>> &raw_vocab_entries,
                   std::vector<std::pair<std::string, std::string>> &raw_merges, uint32_t &max_id) {
    if (!sc.consume('{')) return false;
    std::string k, tok_str, raw_buf;
    bool first = true;
    while (true) {
      sc.skip_ws();
      if (sc.p < sc.s.size() && sc.s[sc.p] == '}') {
        ++sc.p;
        return true;
      }
      if (!first && !sc.consume(',')) return false;
      first = false;
      if (!sc.parse_string(k) || !sc.consume(':')) return false;
      if (k == "ignore_merges") {
        sc.skip_ws();
        if (sc.s.substr(sc.p, 4) == "null") {
          sc.p += 4;
          ignore_merges_ = false;
        } else if (!sc.parse_bool(ignore_merges_)) {
          return false;
        }
      } else if (k == "vocab") {
        if (!sc.consume('{')) return false;
        sc.skip_ws();
        if (sc.p < sc.s.size() && sc.s[sc.p] == '}') {
          ++sc.p;
          continue;
        }
        bool vf = true;
        while (true) {
          sc.skip_ws();
          if (sc.p < sc.s.size() && sc.s[sc.p] == '}') {
            ++sc.p;
            break;
          }
          if (!vf && !sc.consume(',')) return false;
          vf = false;
          uint64_t tid = 0;
          if (!sc.parse_string(tok_str) || !sc.consume(':') || !sc.parse_uint64(tid)) return false;
          if (detail::decode_bytelevel_token(tok_str, u2b, raw_buf)) {
            const uint32_t id32 = static_cast<uint32_t>(tid);
            if (id32 > max_id) max_id = id32;
            raw_vocab_entries.emplace_back(raw_buf, id32);
          }
        }
      } else if (k == "merges") {
        if (!sc.consume('[')) return false;
        sc.skip_ws();
        if (sc.p < sc.s.size() && sc.s[sc.p] == ']') {
          ++sc.p;
          continue;
        }
        std::string ma, mb, line;
        bool mf = true;
        while (true) {
          sc.skip_ws();
          if (sc.p < sc.s.size() && sc.s[sc.p] == ']') {
            ++sc.p;
            break;
          }
          if (!mf && !sc.consume(',')) return false;
          mf = false;
          sc.skip_ws();
          if (sc.p < sc.s.size() && sc.s[sc.p] == '[') {
            ++sc.p;
            if (!sc.parse_string(ma) || !sc.consume(',') || !sc.parse_string(mb) || !sc.consume(']'))
              return false;
            raw_merges.emplace_back(ma, mb);
          } else {
            if (!sc.parse_string(line)) return false;
            const size_t sp = line.find(' ');
            if (sp != std::string::npos) {
              raw_merges.emplace_back(line.substr(0, sp), line.substr(sp + 1));
            }
          }
        }
      } else {
        if (!sc.skip_value()) return false;
      }
    }
  }

  void encode_ordinary(std::string_view text, std::vector<uint32_t> &out) const {
    detail::pretokenize_qwen4(text, [&](std::string_view piece) { encode_piece(piece, out); });
  }

  void encode_piece(std::string_view piece, std::vector<uint32_t> &out) const {
    if (piece.empty()) return;
    if (piece.size() == 1) {
      out.push_back(byte_to_id_[static_cast<unsigned char>(piece[0])]);
      return;
    }
    if (ignore_merges_) {
      const uint32_t direct = raw_vocab_.find(piece, id_to_raw_);
      if (direct != kInvalidId) {
        out.push_back(direct);
        return;
      }
    }

    const size_t len = piece.size();
    if (len <= 64) {
      // Zero-heap-allocation fast path for 99.9% of BPE pieces!
      std::array<uint32_t, 64> ids{};
      for (size_t i = 0; i < len; ++i) ids[i] = byte_to_id_[static_cast<unsigned char>(piece[i])];
      size_t cur_len = len;
      while (cur_len >= 2) {
        uint32_t best_rank = std::numeric_limits<uint32_t>::max();
        uint32_t best_merged = kInvalidId;
        size_t best_pos = 0;
        for (size_t i = 0; i + 1 < cur_len; ++i) {
          if (const auto *e = merges_.find(ids[i], ids[i + 1])) {
            if (e->rank < best_rank) {
              best_rank = e->rank;
              best_merged = e->merged_id;
              best_pos = i;
            }
          }
        }
        if (best_merged == kInvalidId) break;
        // Merge all non-overlapping occurrences of the exact winning pair left-to-right (standard HF BPE)
        const uint32_t win_a = ids[best_pos];
        const uint32_t win_b = ids[best_pos + 1];
        size_t w = 0;
        size_t i = 0;
        while (i < cur_len) {
          if (i + 1 < cur_len && ids[i] == win_a && ids[i + 1] == win_b) {
            ids[w++] = best_merged;
            i += 2;
          } else {
            ids[w++] = ids[i++];
          }
        }
        cur_len = w;
      }
      for (size_t i = 0; i < cur_len; ++i) out.push_back(ids[i]);
      return;
    }

    // O(N log N) linked-list + min-heap BPE for long unbroken pieces (>64 bytes)
    struct Node {
      uint32_t id = 0;
      int32_t prev = -1;
      int32_t next = -1;
      bool alive = true;
    };
    std::vector<Node> nodes(len);
    for (size_t i = 0; i < len; ++i) {
      nodes[i] = Node{
          byte_to_id_[static_cast<unsigned char>(piece[i])],
          static_cast<int32_t>(i) - 1,
          (i + 1 < len) ? static_cast<int32_t>(i) + 1 : -1,
          true,
      };
    }

    struct Cand {
      uint32_t rank;
      int32_t pos;
      uint32_t left_id;
      uint32_t right_id;
      uint32_t merged_id;
      bool operator>(const Cand &o) const noexcept {
        return (rank != o.rank) ? (rank > o.rank) : (pos > o.pos);
      }
    };
    std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;
    auto push_pair = [&](int32_t i) {
      if (i < 0 || !nodes[static_cast<size_t>(i)].alive) return;
      const int32_t nxt = nodes[static_cast<size_t>(i)].next;
      if (nxt < 0 || !nodes[static_cast<size_t>(nxt)].alive) return;
      const uint32_t a = nodes[static_cast<size_t>(i)].id;
      const uint32_t b = nodes[static_cast<size_t>(nxt)].id;
      if (const auto *e = merges_.find(a, b)) {
        pq.push(Cand{e->rank, i, a, b, e->merged_id});
      }
    };

    for (size_t i = 0; i + 1 < len; ++i) push_pair(static_cast<int32_t>(i));

    while (!pq.empty()) {
      const Cand top = pq.top();
      pq.pop();
      auto &ln = nodes[static_cast<size_t>(top.pos)];
      if (!ln.alive || ln.id != top.left_id || ln.next < 0) continue;
      const int32_t rpos = ln.next;
      auto &rn = nodes[static_cast<size_t>(rpos)];
      if (!rn.alive || rn.id != top.right_id) continue;

      ln.id = top.merged_id;
      ln.next = rn.next;
      rn.alive = false;
      if (ln.next >= 0) nodes[static_cast<size_t>(ln.next)].prev = top.pos;
      push_pair(ln.prev);
      push_pair(top.pos);
    }

    for (int32_t cur = 0; cur >= 0; cur = nodes[static_cast<size_t>(cur)].next) {
      if (nodes[static_cast<size_t>(cur)].alive) out.push_back(nodes[static_cast<size_t>(cur)].id);
    }
  }

  bool loaded_ = false;
  bool ignore_merges_ = true;
  std::vector<std::string> id_to_raw_;
  std::vector<uint8_t> id_is_special_;
  std::vector<AddedToken> added_tokens_;
  std::array<bool, 256> added_first_byte_{};
  std::array<std::vector<const AddedToken *>, 256> added_buckets_{};
  std::array<uint32_t, 256> byte_to_id_{};
  detail::FlatVocabTable raw_vocab_;
  detail::FlatMergeTable merges_;

  uint32_t im_start_id_ = kDefaultImStartId;
  uint32_t im_end_id_ = kDefaultImEndId;
  uint32_t eot_id_ = kDefaultEotTokenId;
  uint32_t think_start_id_ = kDefaultThinkStartId;
  uint32_t think_end_id_ = kDefaultThinkEndId;
  uint32_t tool_call_start_id_ = kDefaultToolCallStartId;
  uint32_t tool_call_end_id_ = kDefaultToolCallEndId;
};

// ============================================================================
// Incremental RFC-3629 Streaming UTF-8 Detokenizer
//   Holds incomplete trailing 2/3/4-byte UTF-8 sequences cleanly across tokens!
// ============================================================================
class Utf8StreamDecoder {
 public:
  void reset() noexcept { pending_.clear(); }

  void push_bytes(std::string_view raw, std::string &out) {
    if (raw.empty()) return;
    pending_.append(raw);
    drain_valid(out);
  }

  void push_token(const Qwen4Tokenizer &tok, uint32_t id, std::string &out, bool skip_special = false) {
    if (skip_special && tok.is_special(id)) return;
    push_bytes(tok.token_bytes(id), out);
  }

  void flush(std::string &out) {
    if (pending_.empty()) return;
    // Emit U+FFFD for any trailing incomplete UTF-8 fragment at end of stream
    out.append("\xEF\xBF\xBD", 3);
    pending_.clear();
  }

 private:
  void drain_valid(std::string &out) {
    size_t i = 0;
    const size_t n = pending_.size();
    while (i < n) {
      const unsigned char b0 = static_cast<unsigned char>(pending_[i]);
      if (b0 < 0x80) {
        out.push_back(static_cast<char>(b0));
        ++i;
        continue;
      }
      size_t need = 0;
      if ((b0 & 0xE0) == 0xC0) {
        if (b0 < 0xC2) {
          out.append("\xEF\xBF\xBD", 3);
          ++i;
          continue;
        }
        need = 2;
      } else if ((b0 & 0xF0) == 0xE0) {
        need = 3;
      } else if ((b0 & 0xF8) == 0xF0) {
        if (b0 > 0xF4) {
          out.append("\xEF\xBF\xBD", 3);
          ++i;
          continue;
        }
        need = 4;
      } else {
        out.append("\xEF\xBF\xBD", 3);
        ++i;
        continue;
      }

      // Check already-available continuation bytes before waiting on incomplete tail
      bool bad = false;
      const size_t avail = n - i;
      const size_t check = std::min(avail, need);
      for (size_t k = 1; k < check; ++k) {
        const unsigned char bk = static_cast<unsigned char>(pending_[i + k]);
        if ((bk & 0xC0) != 0x80) {
          bad = true;
          break;
        }
        if (k == 1) {
          if (b0 == 0xE0 && bk < 0xA0) bad = true;
          else if (b0 == 0xED && bk >= 0xA0) bad = true;  // surrogate
          else if (b0 == 0xF0 && bk < 0x90) bad = true;
          else if (b0 == 0xF4 && bk >= 0x90) bad = true;  // > U+10FFFF
          if (bad) break;
        }
      }
      if (bad) {
        out.append("\xEF\xBF\xBD", 3);
        ++i;
        continue;
      }
      if (avail < need) {
        // Valid incomplete multi-byte UTF-8 prefix at tail: hold until next token!
        break;
      }
      out.append(pending_.data() + i, need);
      i += need;
    }
    if (i > 0) pending_.erase(0, i);
  }

  std::string pending_;
};

// ============================================================================
// Streaming <think>...</think> Splitter for Direct-SPLH OpenAI SSE Output
// ============================================================================
class ThinkStreamSplitter {
 public:
  explicit ThinkStreamSplitter(bool start_in_thinking = true,
                               uint32_t think_start_id = kDefaultThinkStartId,
                               uint32_t think_end_id = kDefaultThinkEndId) noexcept
      : in_thinking_(start_in_thinking),
        think_start_id_(think_start_id),
        think_end_id_(think_end_id) {}

  void reset(bool start_in_thinking) noexcept {
    in_thinking_ = start_in_thinking;
    reasoning_dec_.reset();
    content_dec_.reset();
    reasoning_tokens_ = 0;
  }

  // Feed one generated token ID; appends decoded UTF-8 delta to either `delta_reasoning` or `delta_content`.
  void push_token(const Qwen4Tokenizer &tok, uint32_t id, std::string &delta_reasoning,
                  std::string &delta_content) {
    if (id == tok.im_end_id() || id == tok.eot_id()) return;
    if (id == think_end_id_) {
      if (in_thinking_) {
        reasoning_dec_.flush(delta_reasoning);
        in_thinking_ = false;
      }
      return;
    }
    if (id == think_start_id_) {
      if (!in_thinking_) {
        content_dec_.flush(delta_content);
        in_thinking_ = true;
      }
      return;
    }
    if (in_thinking_) {
      ++reasoning_tokens_;
      reasoning_dec_.push_token(tok, id, delta_reasoning, /*skip_special=*/true);
    } else {
      content_dec_.push_token(tok, id, delta_content, /*skip_special=*/true);
    }
  }

  void flush(std::string &delta_reasoning, std::string &delta_content) {
    reasoning_dec_.flush(delta_reasoning);
    content_dec_.flush(delta_content);
  }

  [[nodiscard]] bool in_thinking() const noexcept { return in_thinking_; }
  [[nodiscard]] uint32_t reasoning_tokens() const noexcept { return reasoning_tokens_; }

 private:
  bool in_thinking_ = true;
  uint32_t think_start_id_ = kDefaultThinkStartId;
  uint32_t think_end_id_ = kDefaultThinkEndId;
  Utf8StreamDecoder reasoning_dec_;
  Utf8StreamDecoder content_dec_;
  uint32_t reasoning_tokens_ = 0;
};

}  // namespace qwen4_bpe
