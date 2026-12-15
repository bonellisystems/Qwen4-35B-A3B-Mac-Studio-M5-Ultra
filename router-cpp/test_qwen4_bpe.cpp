// Unit tests, HuggingFace 50-prompt parity verifier, and encode/decode throughput benchmark
// for router-cpp/qwen4_bpe.hpp (Zero-dependency C++20 Qwen4 BPE tokenizer).
//
// Compile: clang++ -std=c++20 -O3 -Wall -Wextra -Werror -pthread test_qwen4_bpe.cpp -o test_qwen4_bpe

#include "qwen4_bpe.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace qwen4_bpe;

int g_failures = 0;

void check_impl(bool cond, const char *expr, const char *test, int line) {
  if (cond) return;
  ++g_failures;
  std::cerr << "FAIL [" << test << ":" << line << "] " << expr << "\n";
}

#define CHECK(test, expr) check_impl(static_cast<bool>(expr), #expr, test, __LINE__)

// Self-contained synthetic ByteLevel tokenizer.json (all 256 bytes + sample merges + Qwen4 specials)
// so unit tests can run cleanly on any machine without external model weights.
std::string build_synthetic_tokenizer_json() {
  // Build standard GPT-2 byte -> unicode map
  std::array<uint32_t, 256> b2u{};
  std::array<bool, 256> direct{};
  auto mark = [&](int lo, int hi) {
    for (int b = lo; b <= hi; ++b) {
      direct[static_cast<size_t>(b)] = true;
      b2u[static_cast<size_t>(b)] = static_cast<uint32_t>(b);
    }
  };
  mark(0x21, 0x7E);
  mark(0xA1, 0xAC);
  mark(0xAE, 0xFF);
  uint32_t nxt = 256;
  for (int b = 0; b < 256; ++b) {
    if (!direct[static_cast<size_t>(b)]) b2u[static_cast<size_t>(b)] = nxt++;
  }

  auto cp_to_json_escaped = [](uint32_t cp) -> std::string {
    if (cp == '"') return "\\\"";
    if (cp == '\\') return "\\\\";
    std::string s;
    detail::append_utf8(s, cp);
    return s;
  };

  std::ostringstream oss;
  oss << "{\"version\":\"1.0\",\"added_tokens\":["
      << "{\"id\":300,\"content\":\"<|endoftext|>\",\"special\":true,\"lstrip\":false,\"rstrip\":false},"
      << "{\"id\":301,\"content\":\"<|im_start|>\",\"special\":true,\"lstrip\":false,\"rstrip\":false},"
      << "{\"id\":302,\"content\":\"<|im_end|>\",\"special\":true,\"lstrip\":false,\"rstrip\":false},"
      << "{\"id\":303,\"content\":\"<think>\",\"special\":true,\"lstrip\":false,\"rstrip\":false},"
      << "{\"id\":304,\"content\":\"</think>\",\"special\":true,\"lstrip\":false,\"rstrip\":false}"
      << "],\"model\":{\"type\":\"BPE\",\"ignore_merges\":true,\"vocab\":{";
  for (int b = 0; b < 256; ++b) {
    if (b > 0) oss << ",";
    oss << "\"" << cp_to_json_escaped(b2u[static_cast<size_t>(b)]) << "\":" << b;
  }
  oss << ",\"he\":256,\"ll\":257,\"hel\":258,\"hell\":259,\"hello\":260,\"\\u0120w\":261";
  oss << "},\"merges\":[\"h e\",\"l l\",\"he l\",\"hel l\",\"hell o\",\"\\u0120 w\"]}}";
  return oss.str();
}

void test_synthetic_bpe_utf8_streaming_and_think_splitter() {
  constexpr const char *T = "synthetic_bpe";
  Qwen4Tokenizer tok;
  std::string err;
  CHECK(T, tok.load_from_json(build_synthetic_tokenizer_json(), &err));
  CHECK(T, tok.loaded() && tok.im_start_id() == 301 && tok.think_start_id() == 303 && tok.think_end_id() == 304);

  // 1. BPE merge check: "hello" -> single merged token 260
  auto ids = tok.encode("hello", true);
  CHECK(T, ids.size() == 1 && ids[0] == 260);
  CHECK(T, tok.decode(ids) == "hello");

  // 2. Multi-byte UTF-8 emoji split 1 byte/token at a time -> streaming decoder holds until complete!
  const std::string emoji_text = "🚀日本語👨‍👩‍👧‍👦";
  auto e_ids = tok.encode(emoji_text, true);
  CHECK(T, e_ids.size() == emoji_text.size());  // 1 token per byte in synthetic vocab
  Utf8StreamDecoder sdec;
  std::string streamed;
  for (uint32_t tid : e_ids) {
    std::string delta;
    sdec.push_token(tok, tid, delta);
    // Every emitted chunk must NOT contain premature U+FFFD replacement bytes!
    CHECK(T, delta.find("\xEF\xBF\xBD") == std::string::npos);
    streamed.append(delta);
  }
  sdec.flush(streamed);
  CHECK(T, streamed == emoji_text);

  // 3. ThinkStreamSplitter separates <think>...</think> into reasoning vs content cleanly
  std::vector<uint32_t> gen_stream;
  tok.encode("step 1", gen_stream, false);
  gen_stream.push_back(tok.think_end_id());
  tok.encode("hello 🚀", gen_stream, false);
  gen_stream.push_back(tok.im_end_id());

  ThinkStreamSplitter splitter(/*start_in_thinking=*/true, tok.think_start_id(), tok.think_end_id());
  std::string full_rc, full_ans;
  for (uint32_t tid : gen_stream) {
    splitter.push_token(tok, tid, full_rc, full_ans);
  }
  splitter.flush(full_rc, full_ans);
  CHECK(T, full_rc == "step 1");
  CHECK(T, full_ans == "hello 🚀");
  CHECK(T, !splitter.in_thinking());
  CHECK(T, splitter.reasoning_tokens() == 6);
}

std::string unhex_str(std::string_view hex) {
  std::string out;
  out.reserve(hex.size() / 2);
  auto nib = [](char c) -> uint8_t {
    if (c >= '0' && c <= '9') return static_cast<uint8_t>(c - '0');
    if (c >= 'a' && c <= 'f') return static_cast<uint8_t>(c - 'a' + 10);
    if (c >= 'A' && c <= 'F') return static_cast<uint8_t>(c - 'A' + 10);
    return 0;
  };
  for (size_t i = 0; i + 1 < hex.size(); i += 2) {
    out.push_back(static_cast<char>((nib(hex[i]) << 4) | nib(hex[i + 1])));
  }
  return out;
}

void run_parity_tsv(const Qwen4Tokenizer &tok, const std::string &tsv_path) {
  constexpr const char *T = "hf_parity";
  std::ifstream in(tsv_path);
  CHECK(T, static_cast<bool>(in));
  std::string line;
  size_t total = 0;
  size_t exact = 0;
  size_t decode_exact = 0;
  size_t stream_decode_exact = 0;

  while (std::getline(in, line)) {
    if (line.empty()) continue;
    // Format: <name>\t<hex_utf8_prompt>\t<comma_separated_expected_ids>
    const size_t t1 = line.find('\t');
    const size_t t2 = (t1 == std::string::npos) ? std::string::npos : line.find('\t', t1 + 1);
    if (t1 == std::string::npos || t2 == std::string::npos) continue;

    const std::string name = line.substr(0, t1);
    const std::string text = unhex_str(std::string_view(line).substr(t1 + 1, t2 - t1 - 1));
    const std::string ids_str = line.substr(t2 + 1);

    std::vector<uint32_t> expected;
    if (!ids_str.empty()) {
      std::istringstream iss(ids_str);
      std::string tok_s;
      while (std::getline(iss, tok_s, ',')) {
        if (!tok_s.empty()) expected.push_back(static_cast<uint32_t>(std::stoul(tok_s)));
      }
    }

    ++total;
    const auto got = tok.encode(text, /*parse_added_tokens=*/true);
    if (got == expected) {
      ++exact;
    } else {
      ++g_failures;
      std::cerr << "PARITY MISMATCH on [" << name << "]: got_len=" << got.size()
                << " expected_len=" << expected.size() << "\n";
      const size_t lim = std::min(got.size(), expected.size());
      for (size_t i = 0; i < lim; ++i) {
        if (got[i] != expected[i]) {
          std::cerr << "  first diff at idx=" << i << ": got=" << got[i]
                    << " (" << tok.token_bytes(got[i]) << ") vs expected=" << expected[i]
                    << " (" << tok.token_bytes(expected[i]) << ")\n";
          break;
        }
      }
    }

    // Batch decode parity
    const std::string dec = tok.decode(got, false);
    if (dec == text) {
      ++decode_exact;
    } else {
      ++g_failures;
      std::cerr << "BATCH DECODE MISMATCH on [" << name << "]\n";
    }

    // 1-token-at-a-time streaming UTF-8 decode parity
    Utf8StreamDecoder sdec;
    std::string streamed;
    for (uint32_t tid : got) {
      std::string delta;
      sdec.push_token(tok, tid, delta, false);
      streamed.append(delta);
    }
    sdec.flush(streamed);
    if (streamed == text) {
      ++stream_decode_exact;
    } else {
      ++g_failures;
      std::cerr << "STREAM DECODE MISMATCH on [" << name << "]\n";
    }
  }
  std::printf("  [%s] HF AutoTokenizer Parity: encode=%zu/%zu, batch_decode=%zu/%zu, stream_1tok_decode=%zu/%zu\n",
              (exact == total && decode_exact == total && stream_decode_exact == total) ? "PASS" : "FAIL",
              exact, total, decode_exact, total, stream_decode_exact, total);
}

void run_throughput_benchmark(const Qwen4Tokenizer &tok) {
  std::string sample;
  const std::string block =
      "def quicksort(arr):\n"
      "    if len(arr) <= 1:\n"
      "        return arr\n"
      "    pivot = arr[len(arr) // 2]\n"
      "    return quicksort([x for x in arr if x < pivot]) + [x for x in arr if x == pivot] + "
      "quicksort([x for x in arr if x > pivot])\n"
      "// JSON payload: {\"model\":\"qwen4-35b-a3b\",\"temperature\":0.7,\"messages\":[{\"role\":\"user\",\"content\":\"日本語と🚀のテスト\"}]}\n";
  for (int i = 0; i < 40; ++i) sample.append(block);

  std::vector<uint32_t> ids;
  ids.reserve(4096);
  // Warmup
  tok.encode(sample, ids, true);
  const size_t toks_per_iter = ids.size();

  constexpr int kEncIters = 200;
  const auto te0 = std::chrono::steady_clock::now();
  size_t total_enc_toks = 0;
  for (int i = 0; i < kEncIters; ++i) {
    ids.clear();
    tok.encode(sample, ids, true);
    total_enc_toks += ids.size();
  }
  const auto te1 = std::chrono::steady_clock::now();
  const double enc_s = std::chrono::duration<double>(te1 - te0).count();
  const double enc_tps = static_cast<double>(total_enc_toks) / enc_s;
  const double enc_mbs = (static_cast<double>(sample.size()) * kEncIters) / (1024.0 * 1024.0 * enc_s);

  constexpr int kDecIters = 1000;
  Utf8StreamDecoder sdec;
  std::string out_delta;
  out_delta.reserve(sample.size() + 64);
  const auto td0 = std::chrono::steady_clock::now();
  size_t total_dec_toks = 0;
  size_t total_dec_bytes = 0;
  for (int i = 0; i < kDecIters; ++i) {
    sdec.reset();
    out_delta.clear();
    for (uint32_t tid : ids) {
      sdec.push_token(tok, tid, out_delta, false);
    }
    sdec.flush(out_delta);
    total_dec_toks += ids.size();
    total_dec_bytes += out_delta.size();
  }
  const auto td1 = std::chrono::steady_clock::now();
  const double dec_s = std::chrono::duration<double>(td1 - td0).count();
  const double dec_tps = static_cast<double>(total_dec_toks) / dec_s;

  std::printf(
      "  [BENCH] Qwen4 C++20 BPE (%zu toks/sample): encode=%.2fM tok/s (%.1f MiB/s), "
      "1-tok-stream-decode=%.2fM tok/s (bytes=%zu)\n",
      toks_per_iter, enc_tps / 1e6, enc_mbs, dec_tps / 1e6, total_dec_bytes);
}

}  // namespace

int main(int argc, char **argv) {
  std::cout << "Running C++20 Qwen4 BPE tokenizer tests...\n";
  test_synthetic_bpe_utf8_streaming_and_think_splitter();
  std::cout << "  [PASS] synthetic_bpe_utf8_streaming_and_think_splitter\n";

  std::string tok_path;
  std::string parity_tsv;
  for (int i = 1; i < argc; ++i) {
    std::string_view a = argv[i];
    if (a == "--tokenizer" && i + 1 < argc) tok_path = argv[++i];
    else if (a == "--parity-tsv" && i + 1 < argc) parity_tsv = argv[++i];
  }

  if (!tok_path.empty()) {
    Qwen4Tokenizer tok;
    std::string err;
    const auto tl0 = std::chrono::steady_clock::now();
    const bool ok = tok.load_from_file(tok_path, &err);
    const auto tl1 = std::chrono::steady_clock::now();
    const double load_ms = std::chrono::duration<double, std::milli>(tl1 - tl0).count();
    if (!ok) {
      std::cerr << "FAIL loading tokenizer: " << err << "\n";
      return 1;
    }
    std::printf("  [PASS] Loaded real tokenizer.json (vocab=%zu) in %.1f ms\n", tok.vocab_size(), load_ms);
    if (!parity_tsv.empty()) {
      run_parity_tsv(tok, parity_tsv);
    }
    // Verify encode_chat() directly matches encoded ChatML across all effort levels
    {
      constexpr const char *TC = "encode_chat";
      const std::vector<ChatMessage> msgs{
          {"system", "You are an engineer.", ""},
          {"user", "What is 6*7?", ""},
          {"assistant", "42", "6 times 7 equals 42."},
          {"user", "Add 8.", ""},
      };
      for (std::string_view eff : {"high", "xhigh", "low", "off"}) {
        std::vector<uint32_t> chat_ids;
        uint32_t gen_toks = 0, head_toks = 0;
        tok.encode_chat(msgs, eff, chat_ids, &gen_toks, &head_toks);
        std::string want =
            "<|im_start|>system\nReasoning effort is set to " + std::string(eff) + ".<|im_end|>\n"
            "<|im_start|>system\nYou are an engineer.<|im_end|>\n"
            "<|im_start|>user\nWhat is 6*7?<|im_end|>\n"
            "<|im_start|>assistant\n<think>6 times 7 equals 42.</think>42<|im_end|>\n"
            "<|im_start|>user\nAdd 8.<|im_end|>\n"
            "<|im_start|>assistant\n<think>" + (eff == "off" ? "</think>" : "");
        const auto want_ids = tok.encode(want, true);
        CHECK(TC, chat_ids == want_ids);
        CHECK(TC, gen_toks == (eff == "off" ? 5U : 4U));
        CHECK(TC, head_toks > 10U && head_toks < chat_ids.size());
      }
      std::cout << "  [PASS] encode_chat exact parity across high/xhigh/low/off + head_tokens/gen_prompt_tokens\n";
    }
    run_throughput_benchmark(tok);
  }

  if (g_failures != 0) {
    std::cerr << "FAILED with " << g_failures << " failure(s)!\n";
    return 1;
  }
  std::cout << "ALL QWEN4 BPE TOKENIZER TESTS PASSED!\n";
  return 0;
}
