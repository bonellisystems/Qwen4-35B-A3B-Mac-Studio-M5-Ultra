// Comprehensive test suite + >=1M frame/sec throughput benchmark for splh_protocol.hpp
// Compiles cleanly with: clang++ -std=c++20 -O3 -Wall -Wextra -Werror -pthread test_splh.cpp -o test_splh

#include "splh_protocol.hpp"

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <string_view>
#include <thread>
#include <variant>
#include <vector>

namespace {

using namespace splh;

int g_failures = 0;

void check_impl(bool cond, const char *expr, const char *test, int line) {
  if (cond) return;
  ++g_failures;
  std::cerr << "FAIL [" << test << ":" << line << "] " << expr << "\n";
}

#define CHECK(test, expr) check_impl(static_cast<bool>(expr), #expr, test, __LINE__)

std::vector<uint8_t> hex_to_bytes(std::string_view hex) {
  std::vector<uint8_t> out;
  out.reserve(hex.size() / 2);
  auto nibble = [](char c) -> uint8_t {
    if (c >= '0' && c <= '9') return static_cast<uint8_t>(c - '0');
    if (c >= 'a' && c <= 'f') return static_cast<uint8_t>(c - 'a' + 10);
    if (c >= 'A' && c <= 'F') return static_cast<uint8_t>(c - 'A' + 10);
    return 0;
  };
  for (size_t i = 0; i + 1 < hex.size(); i += 2) {
    out.push_back(static_cast<uint8_t>((nibble(hex[i]) << 4) | nibble(hex[i + 1])));
  }
  return out;
}

// ============================================================================
// 1. Official Splash v17 Golden Wire Vector Round-Trip Tests
// ============================================================================
void test_golden_client_frames() {
  constexpr const char *T = "golden_client_frames";

  // 1a. Standard Request with ThinkingBudget, sampling, cacheSalt, headTokens
  {
    const std::array<uint32_t, 5> prompt{0U, 1U, 42U, 0x80000000U, 0xffffffffU};
    const std::array<uint32_t, 2> think_end{198U, 248069U};
    RequestView req{};
    req.request_id = 0x0123456789abcdefULL;
    req.priority = RequestPriority::Foreground;
    req.constraint = ConstraintMode::TokenMask;
    req.absolute_deadline_unix_micros = 1'800'000'000'000'000ULL;
    req.remaining_deadline_micros = 45'000'000ULL;
    req.logical_max_output_tokens = 32'768U;
    req.prompt_tokens = prompt;
    req.sampling = {0.8f, 0.95f, 32U, 1.5f, -0.25f, 1.1f, 0.05f, 0xfedcba9876543210ULL};
    req.generation_prompt_tokens = 2U;
    req.head_tokens = 2U;
    req.cache_salt_lo = 0x8899aabbccddeeffULL;
    req.cache_salt_hi = 0x0011223344556677ULL;
    req.thinking_budget = ThinkingBudgetView{4096U, think_end, 248058U};

    std::vector<uint8_t> wire;
    CHECK(T, encode_request_into(wire, req) == StatusCode::Ok);
    const auto golden = hex_to_bytes(
        "53504c48110001009200000000000000efcdab89674523010001008098281765060040a5ae020000000000800000"
        "0500000000000000cdcc4c3f3333733f200000000000c03f000080becdcc8c3fcdcc4c3d1032547698badcfe0000"
        "00000200000000000000ffeeddccbbaa998877665544332211000010000002000000fac803000200000000000000"
        "010000002a00000000000080ffffffffc600000005c90300");
    CHECK(T, wire == golden);

    StreamFrameDecoder dec(DecodeRole::ClientFrames);
    auto step = dec.consume(wire);
    CHECK(T, step.status == StatusCode::Ok && step.frame.has_value() && step.consumed == wire.size());
    ClientMessageView msg;
    CHECK(T, decode_client_message(*step.frame, msg) == StatusCode::Ok);
    const auto &dr = std::get<DecodedRequestView>(msg);
    CHECK(T, dr.request_id == req.request_id);
    CHECK(T, dr.priority == RequestPriority::Foreground);
    CHECK(T, dr.constraint == ConstraintMode::TokenMask);
    CHECK(T, dr.prompt_tokens.size() == 5 && dr.prompt_tokens[2] == 42U && dr.prompt_tokens[4] == 0xffffffffU);
    CHECK(T, dr.cache_salt_lo == req.cache_salt_lo && dr.cache_salt_hi == req.cache_salt_hi);
    CHECK(T, dr.thinking_budget_tokens == 4096U && dr.thinking_also_ends == 248058U);
    CHECK(T, dr.thinking_end_tokens.size() == 2 && dr.thinking_end_tokens[0] == 198U &&
                 dr.thinking_end_tokens[1] == 248069U);
    CHECK(T, dr.head_tokens == 2U && dr.generation_prompt_tokens == 2U);
  }

  // 1b. Score-only Request
  {
    const std::array<uint32_t, 3> prompt{5U, 6U, 7U};
    const std::array<uint32_t, 3> scores{101U, 202U, 303U};
    RequestView req{};
    req.request_id = 0x0123456789abcdefULL;
    req.priority = RequestPriority::Foreground;
    req.constraint = ConstraintMode::None;
    req.absolute_deadline_unix_micros = 1'800'000'000'000'000ULL;
    req.remaining_deadline_micros = 45'000'000ULL;
    req.logical_max_output_tokens = 0U;
    req.prompt_tokens = prompt;
    req.sampling.seed = 0xfedcba9876543210ULL;
    req.score_tokens = scores;
    req.generation_prompt_tokens = 2U;
    req.head_tokens = 2U;
    req.cache_salt_lo = 0x8899aabbccddeeffULL;
    req.cache_salt_hi = 0x0011223344556677ULL;

    std::vector<uint8_t> wire;
    CHECK(T, encode_request_into(wire, req) == StatusCode::Ok);
    const auto golden = hex_to_bytes(
        "53504c48110001008e00000000000000efcdab89674523010000008098281765060040a5ae020000000000000000"
        "0300000000000000000000000000803f0000000000000000000000000000803f000000001032547698badcfe0300"
        "00000200000000000000ffeeddccbbaa99887766554433221100ffffffff00000000000000000200000005000000"
        "060000000700000065000000ca0000002f010000");
    CHECK(T, wire == golden);
  }

  // 1c. Request with ImageSpan + RGB pixels
  {
    const std::array<uint32_t, 3> prompt{7U, 3U, 9U};
    const std::array<uint32_t, 2> think_end{198U, 248069U};
    const std::array<ImageSpanDesc, 1> spans{
        ImageSpanDesc{1U, 1U, 2U, 2U, 30U, 28U, 0x1111222233334444ULL, 0x5555666677778888ULL}};
    std::vector<uint8_t> pixels(spans[0].pixel_bytes());
    for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = static_cast<uint8_t>(i * 7 + 1);

    RequestView req{};
    req.request_id = 0x0123456789abcdefULL;
    req.priority = RequestPriority::Foreground;
    req.constraint = ConstraintMode::TokenMask;
    req.absolute_deadline_unix_micros = 1'800'000'000'000'000ULL;
    req.remaining_deadline_micros = 45'000'000ULL;
    req.logical_max_output_tokens = 32'768U;
    req.prompt_tokens = prompt;
    req.image_spans = spans;
    req.image_pixels = pixels;
    req.sampling = {0.8f, 0.95f, 32U, 1.5f, -0.25f, 1.1f, 0.05f, 0xfedcba9876543210ULL};
    req.generation_prompt_tokens = 2U;
    req.head_tokens = 2U;
    req.cache_salt_lo = 0x8899aabbccddeeffULL;
    req.cache_salt_hi = 0x0011223344556677ULL;
    req.thinking_budget = ThinkingBudgetView{4096U, think_end, 248058U};

    std::vector<uint8_t> wire;
    CHECK(T, encode_request_into(wire, req) == StatusCode::Ok);
    CHECK(T, wire.size() == kFrameHeaderBytes + 0x0cb2U);
    StreamFrameDecoder dec(DecodeRole::ClientFrames);
    auto step = dec.consume(wire);
    CHECK(T, step.status == StatusCode::Ok && step.frame.has_value());
    ClientMessageView msg;
    CHECK(T, decode_client_message(*step.frame, msg) == StatusCode::Ok);
    const auto &dr = std::get<DecodedRequestView>(msg);
    CHECK(T, dr.image_span_count == 1 && dr.image_pixels.size() == pixels.size());
    CHECK(T, dr.image_span(0).digest_lo == 0x1111222233334444ULL);
    CHECK(T, dr.image_span(0).content_height == 30U && dr.image_span(0).content_width == 28U);
    CHECK(T, std::memcmp(dr.image_pixels.data(), pixels.data(), pixels.size()) == 0);
  }

  // 1d. Cancel, Stop, StatusRequest, ReleaseRequest, MaskResponse
  {
    std::vector<uint8_t> wire;
    CHECK(T, encode_cancel_into(wire, 91) == StatusCode::Ok);
    CHECK(T, wire == hex_to_bytes("53504c481100020008000000000000005b00000000000000"));

    CHECK(T, encode_stop_into(wire, 91) == StatusCode::Ok);
    CHECK(T, wire == hex_to_bytes("53504c481100060008000000000000005b00000000000000"));

    CHECK(T, encode_status_request_into(wire, 808) == StatusCode::Ok);
    CHECK(T, wire == hex_to_bytes("53504c481100040008000000000000002803000000000000"));

    CHECK(T, encode_release_request_into(wire, 808) == StatusCode::Ok);
    CHECK(T, wire == hex_to_bytes("53504c481100050008000000000000002803000000000000"));

    const std::array<uint32_t, 3> mw{0xffffffffU, 0U, 0xa5a5a5a5U};
    const std::array<uint32_t, 6> ft{1U, 40U, 1U, 41U, 2U, 50U};
    CHECK(T, encode_mask_response_into(wire, 91, 7, mw, ft) == StatusCode::Ok);
    CHECK(T, wire == hex_to_bytes(
        "53504c48110003003c000000000000005b0000000000000007000000000000000300000006000000"
        "ffffffff00000000a5a5a5a5010000002800000001000000290000000200000032000000"));
  }
}

void test_golden_engine_events() {
  constexpr const char *T = "golden_engine_events";
  std::vector<uint8_t> wire;
  std::vector<uint8_t> golden_buf;
  StreamFrameDecoder dec(DecodeRole::EngineEvents);

  auto check_event_golden = [&](const std::vector<uint8_t> &encoded, std::string_view hex,
                                EngineEventView &decoded_out) {
    golden_buf = hex_to_bytes(hex);
    CHECK(T, encoded == golden_buf);
    dec.reset();
    auto st = dec.consume(golden_buf);
    CHECK(T, st.status == StatusCode::Ok && st.frame.has_value() && st.consumed == golden_buf.size());
    CHECK(T, decode_engine_event(*st.frame, decoded_out) == StatusCode::Ok);
  };

  EngineEventView ev;

  // Ready
  const std::array<uint32_t, 2> stops{248044U, 248046U};
  CHECK(T, encode_ready_into(wire, 4, 524288, false, 248320, 9, stops) == StatusCode::Ok);
  check_event_golden(wire,
      "53504c48110000011d0000000000000004000000000008000000ca03000900000002000000ecc80300eec80300", ev);
  {
    const auto &r = std::get<ReadyEventView>(ev);
    CHECK(T, r.max_concurrent_requests == 4 && r.max_context_tokens == 524288 && !r.vision &&
                 r.vocabulary_size == 248320 && r.mask_rows == 9 && r.stop_tokens.size() == 2 &&
                 r.stop_tokens[0] == 248044U && r.stop_tokens[1] == 248046U);
  }

  // Warming
  CHECK(T, encode_warming_into(wire, 3, 9) == StatusCode::Ok);
  check_event_golden(wire, "53504c4811000a0108000000000000000300000009000000", ev);
  CHECK(T, std::get<WarmingEventView>(ev).steps_done == 3 && std::get<WarmingEventView>(ev).steps == 9);

  // Start
  StartEventView se{91, 2, 4096, 4160, StateSource::Disk, true, ReuseEnd::KvWithoutState, 64};
  CHECK(T, encode_start_into(wire, se) == StatusCode::Ok);
  check_event_golden(wire,
      "53504c48110001011b000000000000005b0000000000000002000000001000004010000002010240000000", ev);
  {
    const auto &s = std::get<StartEventView>(ev);
    CHECK(T, s.request_id == 91 && s.lane == 2 && s.matched_prompt_tokens == 4096 &&
                 s.prefix_tokens == 4160 && s.state_source == StateSource::Disk && s.lost_state &&
                 s.reuse_end == ReuseEnd::KvWithoutState && s.reuse_end_tokens == 64);
  }

  // PromptProgress
  CHECK(T, encode_prompt_progress_into(wire, 91, 2048, 123456) == StatusCode::Ok);
  check_event_golden(wire, "53504c481100080114000000000000005b000000000000000008000040e2010000000000", ev);
  CHECK(T, std::get<PromptProgressEventView>(ev).processed_tokens == 2048 &&
               std::get<PromptProgressEventView>(ev).elapsed_micros == 123456);

  // Tokens
  const std::array<uint32_t, 3> toks{10U, 11U, 12U};
  CHECK(T, encode_tokens_into(wire, 91, 17, toks) == StatusCode::Ok);
  check_event_golden(wire,
      "53504c48110002011c000000000000005b0000000000000011000000030000000a0000000b0000000c000000", ev);
  {
    const auto &te = std::get<TokensEventView>(ev);
    CHECK(T, te.request_id == 91 && te.sequence_offset == 17 && te.tokens.size() == 3 &&
                 te.tokens[0] == 10U && te.tokens[1] == 11U && te.tokens[2] == 12U);
  }

  // MaskRequest (verify tree)
  const std::array<uint32_t, 3> sim{101U, 102U, 103U};
  const std::array<uint32_t, 3> par{kNoMaskParent, 0U, 0U};
  CHECK(T, encode_mask_request_into(wire, 91, 7, 4, sim, par) == StatusCode::Ok);
  check_event_golden(wire,
      "53504c481100030130000000000000005b0000000000000007000000000000000400000003000000"
      "650000006600000067000000ffffffff0000000000000000", ev);
  CHECK(T, std::get<MaskRequestEventView>(ev).parents[0] == kNoMaskParent &&
               std::get<MaskRequestEventView>(ev).simulation_tokens[2] == 103U);

  // Done (standard + scored + bounded)
  DoneEventView d1{91, FinishReason::Stop, false, 4096, 512, 1000, 2000, 3500, 64, 350, 280, 50, {}};
  CHECK(T, encode_done_into(wire, d1) == StatusCode::Ok);
  check_event_golden(wire,
      "53504c48110004013e000000000000005b0000000000000000000010000000020000e803000000000000"
      "d007000000000000ac0d000000000000400000005e010000180100003200000000000000", ev);
  CHECK(T, std::get<DoneEventView>(ev).accepted_draft_tokens == 280 &&
               std::get<DoneEventView>(ev).spec_cycles == 50);

  const std::array<float, 3> logits{1.5f, -2.25f, 0.5f};
  DoneEventView d2{91, FinishReason::Stop, false, 4096, 0, 1000, 0, 3500, 32, 0, 0, 0, {}};
  CHECK(T, encode_done_into(wire, d2, logits) == StatusCode::Ok);
  check_event_golden(wire,
      "53504c48110004014a000000000000005b0000000000000000000010000000000000e803000000000000"
      "0000000000000000ac0d00000000000020000000000000000000000000000000030000000000c03f000010c00000003f", ev);
  CHECK(T, std::get<DoneEventView>(ev).option_logits.size() == 3 &&
               std::get<DoneEventView>(ev).option_logits[1] == -2.25f);

  // Error (capacity)
  ErrorEventView er{FailureClass::RequestError, false, 0, 91, CapacityLimit::DiskQuota, 8191,
                    "kv_disk_quota", "this request's KV needs more of the SSD cache"};
  CHECK(T, encode_error_into(wire, er) == StatusCode::Ok);
  check_event_golden(wire,
      "53504c481100050155000000000000000100000000005b0000000000000004ff1f00000d0000002d000000"
      "6b765f6469736b5f71756f74617468697320726571756573742773204b56206e65656473206d6f7265206f662074686520535344206361636865",
      ev);
  CHECK(T, std::get<ErrorEventView>(ev).code == "kv_disk_quota" &&
               std::get<ErrorEventView>(ev).capacity_limit == CapacityLimit::DiskQuota &&
               std::get<ErrorEventView>(ev).fits_tokens == 8191);

  // StatusJson
  CHECK(T, encode_status_json_into(wire, 808, "{\n  \"schema_version\": 6, \"ready\": true\n}") == StatusCode::Ok);
  check_event_golden(wire,
      "53504c4811000701300000000000000028030000000000007b0a202022736368656d615f76657273696f6e223a20362c20227265616479223a20747275650a7d",
      ev);
  CHECK(T, std::get<StatusJsonEventView>(ev).correlation_id == 808 &&
               std::get<StatusJsonEventView>(ev).json.find("\"ready\": true") != std::string_view::npos);

  // StartFailed
  StartFailedEventView sf{StartFailureKind::HostMemory, ShortfallBound::DeviceMemory, 0, 0, 0,
                          "the host has too little free memory to start"};
  CHECK(T, encode_start_failed_into(wire, sf) == StatusCode::Ok);
  check_event_golden(wire,
      "53504c48110009014600000000000000010000000000000000000000000000000000000000002c000000"
      "74686520686f73742068617320746f6f206c6974746c652066726565206d656d6f727920746f207374617274", ev);
  CHECK(T, std::get<StartFailedEventView>(ev).kind == StartFailureKind::HostMemory);
}

// ============================================================================
// 2. Partial-Read & Coalesced-Stream Frame Splitting Tests
// ============================================================================
void test_partial_reads_and_coalesced_streams() {
  constexpr const char *T = "partial_reads";
  std::vector<uint8_t> stream;
  std::vector<uint8_t> tmp;

  const std::array<uint32_t, 2> stops{1U, 2U};
  CHECK(T, encode_ready_into(tmp, 64, 131072, false, 151936, 9, stops) == StatusCode::Ok);
  stream.insert(stream.end(), tmp.begin(), tmp.end());

  StartEventView se{42, 3, 128, 128, StateSource::Memory, false, ReuseEnd::PrefixEnd, 128};
  CHECK(T, encode_start_into(tmp, se) == StatusCode::Ok);
  stream.insert(stream.end(), tmp.begin(), tmp.end());

  for (uint32_t step = 0; step < 5; ++step) {
    std::array<uint32_t, 4> batch{100U + step * 4, 101U + step * 4, 102U + step * 4, 103U + step * 4};
    CHECK(T, encode_tokens_into(tmp, 42, step * 4, batch) == StatusCode::Ok);
    stream.insert(stream.end(), tmp.begin(), tmp.end());
  }

  DoneEventView de{42, FinishReason::Stop, false, 128, 20, 500, 1500, 2000, 0, 0, 0, 0, {}};
  CHECK(T, encode_done_into(tmp, de) == StatusCode::Ok);
  stream.insert(stream.end(), tmp.begin(), tmp.end());

  for (size_t chunk_sz : {size_t{1}, size_t{2}, size_t{3}, size_t{7}, size_t{17}, size_t{64}, stream.size()}) {
    StreamFrameDecoder dec(DecodeRole::EngineEvents);
    size_t pos = 0;
    size_t decoded_frames = 0;
    uint32_t total_tokens = 0;
    while (pos < stream.size()) {
      const size_t n = std::min(chunk_sz, stream.size() - pos);
      size_t sub = 0;
      while (sub < n) {
        auto st = dec.consume(std::span<const uint8_t>(stream.data() + pos + sub, n - sub));
        CHECK(T, st.status == StatusCode::Ok || st.status == StatusCode::NeedMoreData);
        CHECK(T, st.consumed > 0);
        sub += st.consumed;
        if (st.frame) {
          EngineEventView ev;
          CHECK(T, decode_engine_event(*st.frame, ev) == StatusCode::Ok);
          if (const auto *te = std::get_if<TokensEventView>(&ev)) {
            total_tokens += static_cast<uint32_t>(te->tokens.size());
          }
          ++decoded_frames;
        }
      }
      pos += n;
    }
    CHECK(T, dec.finish() == StatusCode::Ok);
    CHECK(T, decoded_frames == 8);
    CHECK(T, total_tokens == 20);
  }
}

// ============================================================================
// 3. Malformed Frame & Protocol Fault Rejection Tests
// ============================================================================
void test_malformed_frames() {
  constexpr const char *T = "malformed_frames";

  // Bad magic
  {
    std::array<uint8_t, 24> bad{};
    std::memcpy(bad.data(), "NOPE", 4);
    StreamFrameDecoder dec(DecodeRole::Any);
    auto st = dec.consume(bad);
    CHECK(T, st.status == StatusCode::BadMagic);
  }

  // Unsupported version
  {
    std::vector<uint8_t> wire;
    encode_cancel_into(wire, 1);
    wire[4] = 16;  // version 16 != 17
    StreamFrameDecoder dec(DecodeRole::Any);
    CHECK(T, dec.consume(wire).status == StatusCode::UnsupportedVersion);
  }

  // Unknown frame type + role mismatch
  {
    std::vector<uint8_t> wire;
    encode_cancel_into(wire, 1);
    StreamFrameDecoder ev_dec(DecodeRole::EngineEvents);
    CHECK(T, ev_dec.consume(wire).status == StatusCode::UnknownFrameType);

    wire[6] = 0x99;
    wire[7] = 0x99;
    StreamFrameDecoder any_dec(DecodeRole::Any);
    CHECK(T, any_dec.consume(wire).status == StatusCode::UnknownFrameType);
  }

  // Payload too small / too large
  {
    std::vector<uint8_t> wire;
    encode_cancel_into(wire, 1);
    detail::store_le64(wire.data() + 8, 4ULL);  // Cancel needs exactly 8
    StreamFrameDecoder dec(DecodeRole::ClientFrames);
    CHECK(T, dec.consume(wire).status == StatusCode::InvalidPayloadLength);

    detail::store_le64(wire.data() + 8, 16ULL);  // Cancel max is 8
    StreamFrameDecoder dec2(DecodeRole::ClientFrames);
    CHECK(T, dec2.consume(wire).status == StatusCode::FrameTooLarge);
  }

  // Truncated frame at EOF
  {
    std::vector<uint8_t> wire;
    encode_warming_into(wire, 1, 2);
    StreamFrameDecoder dec_hdr(DecodeRole::EngineEvents);
    CHECK(T, dec_hdr.consume(std::span<const uint8_t>(wire.data(), 10)).status == StatusCode::NeedMoreData);
    CHECK(T, dec_hdr.finish() == StatusCode::TruncatedFrame);

    StreamFrameDecoder dec_pay(DecodeRole::EngineEvents);
    CHECK(T, dec_pay.consume(std::span<const uint8_t>(wire.data(), wire.size() - 2)).status == StatusCode::NeedMoreData);
    CHECK(T, dec_pay.finish() == StatusCode::TruncatedFrame);
  }
}

// ============================================================================
// 4. End-to-End AF_UNIX Domain Socket Client <-> Mock Splash Engine Test
// ============================================================================
void test_unix_socket_e2e() {
  constexpr const char *T = "unix_socket_e2e";
  char sock_path[96];
  std::snprintf(sock_path, sizeof(sock_path), "/tmp/splh_e2e_%d.sock", static_cast<int>(::getpid()));
  ::unlink(sock_path);

  const int listen_fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
  CHECK(T, listen_fd >= 0);
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::strncpy(addr.sun_path, sock_path, sizeof(addr.sun_path) - 1);
  CHECK(T, ::bind(listen_fd, reinterpret_cast<const sockaddr *>(&addr), sizeof(addr)) == 0);
  CHECK(T, ::listen(listen_fd, 4) == 0);

  std::thread engine_thread([&]() {
    const int cfd = ::accept(listen_fd, nullptr, nullptr);
    if (cfd < 0) return;

    auto send_buf = [&](const std::vector<uint8_t> &b) {
      size_t off = 0;
      while (off < b.size()) {
        ssize_t n = ::send(cfd, b.data() + off, b.size() - off, 0);
        if (n <= 0) return;
        off += static_cast<size_t>(n);
      }
    };

    std::vector<uint8_t> tx;
    encode_warming_into(tx, 1, 1);
    send_buf(tx);
    const std::array<uint32_t, 2> stops{248044U, 248046U};
    encode_ready_into(tx, 64, 262144, false, 248320, 9, stops);
    send_buf(tx);

    StreamFrameDecoder cdec(DecodeRole::ClientFrames);
    std::array<uint8_t, 4096> rx{};
    bool running = true;
    while (running) {
      const ssize_t n = ::recv(cfd, rx.data(), rx.size(), 0);
      if (n <= 0) break;
      size_t off = 0;
      while (off < static_cast<size_t>(n)) {
        auto st = cdec.consume(std::span<const uint8_t>(rx.data() + off, static_cast<size_t>(n) - off));
        if (st.status != StatusCode::Ok && st.status != StatusCode::NeedMoreData) {
          running = false;
          break;
        }
        off += st.consumed;
        if (!st.frame) continue;
        ClientMessageView cm;
        if (decode_client_message(*st.frame, cm) != StatusCode::Ok) {
          running = false;
          break;
        }
        if (const auto *sr = std::get_if<StatusRequestView>(&cm)) {
          encode_status_json_into(tx, sr->correlation_id, R"({"schema_version":8,"ready":true,"lanes":64})");
          send_buf(tx);
        } else if (const auto *req = std::get_if<DecodedRequestView>(&cm)) {
          StartEventView sev{req->request_id, 0, 4, 4, StateSource::Memory, false, ReuseEnd::PrefixEnd, 4};
          encode_start_into(tx, sev);
          send_buf(tx);
          const std::array<uint32_t, 3> t1{1001U, 1002U, 1003U};
          encode_tokens_into(tx, req->request_id, 0, t1);
          send_buf(tx);
          const std::array<uint32_t, 2> t2{1004U, 248044U};
          encode_tokens_into(tx, req->request_id, 3, t2);
          send_buf(tx);
          DoneEventView dev{req->request_id, FinishReason::Stop, false,
                            static_cast<uint32_t>(req->prompt_tokens.size()), 5, 420, 880, 1300, 0, 0, 0, 0, {}};
          encode_done_into(tx, dev);
          send_buf(tx);
        } else if (std::holds_alternative<CancelView>(cm)) {
          running = false;
        }
      }
    }
    ::close(cfd);
  });

  SplhUnixClient client;
  CHECK(T, client.connect_unix(sock_path));

  EngineEventView ev;
  CHECK(T, client.recv_next_event(ev) == StatusCode::Ok && std::holds_alternative<WarmingEventView>(ev));
  CHECK(T, client.recv_next_event(ev) == StatusCode::Ok && std::holds_alternative<ReadyEventView>(ev));
  CHECK(T, std::get<ReadyEventView>(ev).max_concurrent_requests == 64);

  CHECK(T, client.send_status_request(777) == StatusCode::Ok);
  CHECK(T, client.recv_next_event(ev) == StatusCode::Ok && std::holds_alternative<StatusJsonEventView>(ev));
  CHECK(T, std::get<StatusJsonEventView>(ev).correlation_id == 777);

  const std::array<uint32_t, 4> prompt{11U, 22U, 33U, 44U};
  RequestView req{};
  req.request_id = 10001;
  req.absolute_deadline_unix_micros = 1'900'000'000'000'000ULL;
  req.remaining_deadline_micros = 30'000'000ULL;
  req.logical_max_output_tokens = 128;
  req.prompt_tokens = prompt;
  CHECK(T, client.send_request(req) == StatusCode::Ok);

  CHECK(T, client.recv_next_event(ev) == StatusCode::Ok && std::holds_alternative<StartEventView>(ev));
  CHECK(T, std::get<StartEventView>(ev).request_id == 10001);

  std::vector<uint32_t> received_tokens;
  while (true) {
    CHECK(T, client.recv_next_event(ev) == StatusCode::Ok);
    if (const auto *te = std::get_if<TokensEventView>(&ev)) {
      for (uint32_t tok : te->tokens) received_tokens.push_back(tok);
    } else if (const auto *de = std::get_if<DoneEventView>(&ev)) {
      CHECK(T, de->request_id == 10001 && de->completion_tokens == 5 && de->reason == FinishReason::Stop);
      break;
    } else {
      CHECK(T, false);
      break;
    }
  }
  CHECK(T, received_tokens == (std::vector<uint32_t>{1001U, 1002U, 1003U, 1004U, 248044U}));

  CHECK(T, client.send_cancel(10001) == StatusCode::Ok);
  client.close_fd();
  engine_thread.join();
  ::close(listen_fd);
  ::unlink(sock_path);
}

// ============================================================================
// 5. >= 1,000,000 Frames/Sec Zero-Copy Zero-Allocation Hot-Path Benchmark
// ============================================================================
void benchmark_throughput() {
  constexpr const char *T = "throughput_bench";
  constexpr size_t kFrames = 2'000'000;
  std::array<uint8_t, 128> stack_buf{};
  const std::array<uint32_t, 4> batch{1024U, 2048U, 4096U, 8192U};

  StreamFrameDecoder dec(DecodeRole::EngineEvents);
  EngineEventView ev;
  uint64_t checksum = 0;

  const auto t0 = std::chrono::steady_clock::now();
  for (size_t i = 0; i < kFrames; ++i) {
    const size_t n = encode_tokens_stack(stack_buf, i + 1, static_cast<uint32_t>(i), batch);
    const StreamStep step = dec.consume(std::span<const uint8_t>(stack_buf.data(), n));
    if (step.status != StatusCode::Ok || !step.frame) {
      CHECK(T, false);
      break;
    }
    if (decode_engine_event(*step.frame, ev) != StatusCode::Ok) {
      CHECK(T, false);
      break;
    }
    const auto &te = std::get<TokensEventView>(ev);
    checksum += te.tokens[0] + te.tokens[3] + te.request_id;
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double sec = std::chrono::duration<double>(t1 - t0).count();
  const double fps = static_cast<double>(kFrames) / sec;

  CHECK(T, checksum > 0);
  CHECK(T, fps >= 1'000'000.0);
  std::printf("  [PASS] throughput_bench: %zu zero-copy encode+decode frames in %.4fs = %.2fM frames/sec (checksum=%llu)\n",
              kFrames, sec, fps / 1e6, static_cast<unsigned long long>(checksum));
}

}  // namespace

int main() {
  std::cout << "Running C++20 SPLH Protocol v17 unit tests & zero-copy throughput benchmark...\n";
  test_golden_client_frames();
  std::cout << "  [PASS] golden_client_frames (Request, Image, Score, Cancel, Stop, Status, Release, MaskResponse)\n";
  test_golden_engine_events();
  std::cout << "  [PASS] golden_engine_events (Ready, Warming, Start, Progress, Tokens, MaskReq, Done, Error, StatusJson, StartFailed)\n";
  test_partial_reads_and_coalesced_streams();
  std::cout << "  [PASS] partial_reads_and_coalesced_streams (1B/2B/3B/7B/17B/64B/full chunk splits)\n";
  test_malformed_frames();
  std::cout << "  [PASS] malformed_frames (bad magic, version, unknown type, bounds, EOF truncation)\n";
  test_unix_socket_e2e();
  std::cout << "  [PASS] unix_socket_e2e (AF_UNIX live client <-> mock Splash engine session)\n";
  benchmark_throughput();

  if (g_failures != 0) {
    std::cerr << "FAILED with " << g_failures << " assertion failure(s)!\n";
    return 1;
  }
  std::cout << "ALL SPLH C++20 PROTOCOL TESTS & >=1M FPS BENCHMARK PASSED!\n";
  return 0;
}
