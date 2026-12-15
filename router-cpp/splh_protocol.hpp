#pragma once
// Zero-copy, zero-allocation-hot-path C++20 client & wire codec for Splash's
// native `SPLH` UNIX-socket binary protocol (Protocol v17).
//
// Wire specification matches bonelli-splash-m5/runtime/engine/Protocol.{hpp,cpp}
// bit-for-bit (validated against dev/tests/engine/protocol_golden.txt).
// Zero external dependencies beyond C++20 stdlib + POSIX AF_UNIX sockets.

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <fcntl.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

namespace splh {

inline constexpr std::array<uint8_t, 4> kMagic{'S', 'P', 'L', 'H'};
inline constexpr uint16_t kProtocolVersion = 17;
inline constexpr size_t kFrameHeaderBytes = 16;
inline constexpr uint32_t kStatusSchemaVersion = 8;

inline constexpr uint64_t kAbsoluteMaxFramePayloadBytes = 256ULL * 1024 * 1024;
inline constexpr uint32_t kNoThinkingBudget = 0xFFFFFFFFU;
inline constexpr uint32_t kNoMaskParent = 0xFFFFFFFFU;
inline constexpr uint32_t kMaximumThinkingEndTokens = 64;
inline constexpr uint32_t kImagePatchPixelsDefault = 16;
inline constexpr uint32_t kMinScoreOptions = 2;
inline constexpr uint32_t kMaxScoreOptions = 255;

inline constexpr uint64_t kRequestFixedBytes = 118;
inline constexpr uint64_t kImageSpanBytes = 40;
inline constexpr uint64_t kRequestEndFixedBytes = 8;
inline constexpr uint64_t kMaskResponseFixedBytes = 24;
inline constexpr uint64_t kStatusRequestFixedBytes = 8;
inline constexpr uint64_t kReleaseRequestFixedBytes = 8;
inline constexpr uint64_t kReadyFixedBytes = 21;
inline constexpr uint64_t kStartFixedBytes = 27;
inline constexpr uint64_t kPromptProgressFixedBytes = 20;
inline constexpr uint64_t kTokensFixedBytes = 16;
inline constexpr uint64_t kMaskRequestFixedBytes = 24;
inline constexpr uint64_t kDoneFixedBytes = 62;
inline constexpr uint64_t kErrorFixedBytes = 27;
inline constexpr uint64_t kStatusJsonFixedBytes = 8;
inline constexpr uint64_t kStartFailedFixedBytes = 26;
inline constexpr uint64_t kWarmingFixedBytes = 8;

enum class FrameType : uint16_t {
  // Client -> Engine
  Request = 0x0001,
  Cancel = 0x0002,
  MaskResponse = 0x0003,
  StatusRequest = 0x0004,
  ReleaseRequest = 0x0005,
  Stop = 0x0006,

  // Engine -> Client
  Ready = 0x0100,
  Start = 0x0101,
  Tokens = 0x0102,
  MaskRequest = 0x0103,
  Done = 0x0104,
  Error = 0x0105,
  StatusJson = 0x0107,
  PromptProgress = 0x0108,
  StartFailed = 0x0109,
  Warming = 0x010A,
};

enum class RequestPriority : uint8_t {
  Foreground = 0,
  Normal = 1,
  Background = 2,
};

enum class ConstraintMode : uint8_t {
  None = 0,
  TokenMask = 1,
};

enum RequestFlag : uint32_t {
  RequestFlagNone = 0,
  RequestIgnoreEndOfSequence = 1U << 0,
  RequestReturnProgress = 1U << 1,
  RequestStrictThinking = 1U << 2,
};
inline constexpr uint32_t kAllRequestFlags =
    RequestIgnoreEndOfSequence | RequestReturnProgress | RequestStrictThinking;

enum class FinishReason : uint8_t {
  Stop = 0,
  Length = 1,
  Cancelled = 2,
};

enum class FailureClass : uint8_t {
  RequestError = 1,
  EngineUnhealthy = 2,
  ProtocolFatal = 3,
};

enum class CapacityLimit : uint8_t {
  None = 0,
  Memory = 1,
  ImageMemory = 2,
  ClosedDisk = 3,
  DiskQuota = 4,
};

enum class StateSource : uint8_t {
  None = 0,
  Memory = 1,
  Disk = 2,
};

enum class ReuseEnd : uint8_t {
  NothingMatched = 0,
  PrefixEnd = 1,
  KvWithoutState = 2,
  DiskReadFailed = 3,
};

enum class StartFailureKind : uint8_t {
  Internal = 0,
  HostMemory = 1,
  DriverAllocation = 2,
  MemoryBudget = 3,
  ContextBudget = 4,
  Configuration = 5,
  Model = 6,
  Device = 7,
  CommandMemory = 8,
};

enum class ShortfallBound : uint8_t {
  DeviceMemory = 0,
  MaxMemory = 1,
  Disk = 2,
};

enum class StatusCode : uint16_t {
  Ok = 0,
  BadMagic,
  UnsupportedVersion,
  UnknownFrameType,
  FrameTooLarge,
  InvalidPayloadLength,
  TruncatedFrame,
  InvalidField,
  LimitExceeded,
  BufferTooSmall,
  IoError,
  NeedMoreData,
};

[[nodiscard]] constexpr std::string_view status_name(StatusCode code) noexcept {
  switch (code) {
    case StatusCode::Ok: return "ok";
    case StatusCode::BadMagic: return "bad_magic";
    case StatusCode::UnsupportedVersion: return "unsupported_version";
    case StatusCode::UnknownFrameType: return "unknown_frame_type";
    case StatusCode::FrameTooLarge: return "frame_too_large";
    case StatusCode::InvalidPayloadLength: return "invalid_payload_length";
    case StatusCode::TruncatedFrame: return "truncated_frame";
    case StatusCode::InvalidField: return "invalid_field";
    case StatusCode::LimitExceeded: return "limit_exceeded";
    case StatusCode::BufferTooSmall: return "buffer_too_small";
    case StatusCode::IoError: return "io_error";
    case StatusCode::NeedMoreData: return "need_more_data";
  }
  return "unknown";
}

[[nodiscard]] constexpr bool is_client_frame(FrameType t) noexcept {
  switch (t) {
    case FrameType::Request:
    case FrameType::Cancel:
    case FrameType::MaskResponse:
    case FrameType::StatusRequest:
    case FrameType::ReleaseRequest:
    case FrameType::Stop:
      return true;
    default:
      return false;
  }
}

[[nodiscard]] constexpr bool is_engine_event(FrameType t) noexcept {
  switch (t) {
    case FrameType::Ready:
    case FrameType::Start:
    case FrameType::Tokens:
    case FrameType::MaskRequest:
    case FrameType::Done:
    case FrameType::Error:
    case FrameType::StatusJson:
    case FrameType::PromptProgress:
    case FrameType::StartFailed:
    case FrameType::Warming:
      return true;
    default:
      return false;
  }
}

[[nodiscard]] constexpr bool is_known_frame_type(uint16_t raw, FrameType &out) noexcept {
  const auto ft = static_cast<FrameType>(raw);
  if (is_client_frame(ft) || is_engine_event(ft)) {
    out = ft;
    return true;
  }
  return false;
}

struct Limits {
  uint64_t max_frame_payload_bytes = kAbsoluteMaxFramePayloadBytes;
  uint64_t max_status_json_bytes = 32ULL * 1024 * 1024;
  uint64_t max_error_string_bytes = 1ULL * 1024 * 1024;
  uint32_t max_prompt_tokens = 1U << 20;
  uint32_t max_logical_output_tokens = 1U << 20;
  uint32_t max_token_batch = 4096;
  uint32_t max_simulation_tokens = 32;
  uint32_t max_mask_words = 1U << 20;
  uint32_t max_image_spans = 64;
  uint32_t image_patch_pixels = kImagePatchPixelsDefault;

  [[nodiscard]] constexpr uint64_t max_forced_words() const noexcept {
    return 2ULL * (uint64_t{max_simulation_tokens} + 1ULL) * max_simulation_tokens;
  }
};

// ============================================================================
// Alignment-safe little-endian wire primitives (single LDR/STR on ARM64 -O3)
// ============================================================================
namespace detail {

[[nodiscard]] inline uint16_t load_le16(const uint8_t *p) noexcept {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

[[nodiscard]] inline uint32_t load_le32(const uint8_t *p) noexcept {
  uint32_t v = 0;
  if constexpr (std::endian::native == std::endian::little) {
    std::memcpy(&v, p, sizeof(v));
  } else {
    v = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
        (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
  }
  return v;
}

[[nodiscard]] inline uint64_t load_le64(const uint8_t *p) noexcept {
  uint64_t v = 0;
  if constexpr (std::endian::native == std::endian::little) {
    std::memcpy(&v, p, sizeof(v));
  } else {
    for (uint32_t i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (i * 8);
  }
  return v;
}

[[nodiscard]] inline float load_lef32(const uint8_t *p) noexcept {
  return std::bit_cast<float>(load_le32(p));
}

inline void store_le16(uint8_t *p, uint16_t v) noexcept {
  if constexpr (std::endian::native == std::endian::little) {
    std::memcpy(p, &v, sizeof(v));
  } else {
    p[0] = static_cast<uint8_t>(v);
    p[1] = static_cast<uint8_t>(v >> 8);
  }
}

inline void store_le32(uint8_t *p, uint32_t v) noexcept {
  if constexpr (std::endian::native == std::endian::little) {
    std::memcpy(p, &v, sizeof(v));
  } else {
    for (uint32_t i = 0; i < 4; ++i) p[i] = static_cast<uint8_t>(v >> (i * 8));
  }
}

inline void store_le64(uint8_t *p, uint64_t v) noexcept {
  if constexpr (std::endian::native == std::endian::little) {
    std::memcpy(p, &v, sizeof(v));
  } else {
    for (uint32_t i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>(v >> (i * 8));
  }
}

inline void store_lef32(uint8_t *p, float f) noexcept { store_le32(p, std::bit_cast<uint32_t>(f)); }

inline void store_words_le32(uint8_t *dst, std::span<const uint32_t> words) noexcept {
  if (words.empty()) return;
  if constexpr (std::endian::native == std::endian::little) {
    std::memcpy(dst, words.data(), words.size() * sizeof(uint32_t));
  } else {
    for (size_t i = 0; i < words.size(); ++i) store_le32(dst + i * 4, words[i]);
  }
}

inline void store_words_lef32(uint8_t *dst, std::span<const float> vals) noexcept {
  if (vals.empty()) return;
  if constexpr (std::endian::native == std::endian::little) {
    std::memcpy(dst, vals.data(), vals.size() * sizeof(float));
  } else {
    for (size_t i = 0; i < vals.size(); ++i) store_lef32(dst + i * 4, vals[i]);
  }
}

}  // namespace detail

// Zero-copy, alignment-safe read-only span over packed little-endian 32-bit wire arrays.
template <typename T>
class LeSpan {
  static_assert(std::is_same_v<T, uint32_t> || std::is_same_v<T, float>);

 public:
  constexpr LeSpan() noexcept = default;
  constexpr LeSpan(const uint8_t *raw, size_t count) noexcept : raw_(raw), count_(count) {}

  [[nodiscard]] constexpr size_t size() const noexcept { return count_; }
  [[nodiscard]] constexpr bool empty() const noexcept { return count_ == 0; }
  [[nodiscard]] constexpr const uint8_t *raw_bytes() const noexcept { return raw_; }
  [[nodiscard]] constexpr size_t byte_size() const noexcept { return count_ * sizeof(T); }

  [[nodiscard]] T operator[](size_t i) const noexcept {
    if constexpr (std::is_same_v<T, uint32_t>) {
      return detail::load_le32(raw_ + i * 4);
    } else {
      return detail::load_lef32(raw_ + i * 4);
    }
  }

  struct Iterator {
    const uint8_t *p = nullptr;
    [[nodiscard]] T operator*() const noexcept {
      if constexpr (std::is_same_v<T, uint32_t>) return detail::load_le32(p);
      else return detail::load_lef32(p);
    }
    Iterator &operator++() noexcept {
      p += 4;
      return *this;
    }
    [[nodiscard]] bool operator==(const Iterator &o) const noexcept { return p == o.p; }
    [[nodiscard]] bool operator!=(const Iterator &o) const noexcept { return p != o.p; }
  };

  [[nodiscard]] Iterator begin() const noexcept { return Iterator{raw_}; }
  [[nodiscard]] Iterator end() const noexcept { return Iterator{raw_ + count_ * 4}; }

  void copy_to(std::vector<T> &out) const {
    out.resize(count_);
    if (count_ == 0) return;
    if constexpr (std::endian::native == std::endian::little) {
      std::memcpy(out.data(), raw_, count_ * sizeof(T));
    } else {
      for (size_t i = 0; i < count_; ++i) out[i] = (*this)[i];
    }
  }

 private:
  const uint8_t *raw_ = nullptr;
  size_t count_ = 0;
};

// ============================================================================
// Wire message views (zero heap allocations on hot path!)
// ============================================================================

struct SamplingParams {
  float temperature = 0.0f;
  float top_p = 1.0f;
  uint32_t top_k = 0;
  float presence_penalty = 0.0f;
  float frequency_penalty = 0.0f;
  float repetition_penalty = 1.0f;
  float min_p = 0.0f;
  uint64_t seed = 0;
};

struct ImageSpanDesc {
  uint32_t offset = 0;
  uint32_t tokens = 0;
  uint32_t grid_height = 0;
  uint32_t grid_width = 0;
  uint32_t content_height = 0;
  uint32_t content_width = 0;
  uint64_t digest_lo = 0;
  uint64_t digest_hi = 0;

  [[nodiscard]] constexpr uint64_t pixel_bytes(uint32_t patch_pixels = kImagePatchPixelsDefault) const noexcept {
    return uint64_t{grid_height} * patch_pixels * uint64_t{grid_width} * patch_pixels * 3ULL;
  }
};

struct ThinkingBudgetView {
  uint32_t tokens = kNoThinkingBudget;
  std::span<const uint32_t> end_tokens{};
  uint32_t also_ends = 0;
};

// Client -> Engine request (zero-copy view for encoding)
struct RequestView {
  uint64_t request_id = 0;
  RequestPriority priority = RequestPriority::Normal;
  ConstraintMode constraint = ConstraintMode::None;
  uint64_t absolute_deadline_unix_micros = 0;
  uint64_t remaining_deadline_micros = 0;
  uint32_t logical_max_output_tokens = 0;
  std::span<const uint32_t> prompt_tokens{};
  std::span<const ImageSpanDesc> image_spans{};
  std::span<const uint8_t> image_pixels{};
  SamplingParams sampling{};
  std::span<const uint32_t> score_tokens{};
  uint32_t generation_prompt_tokens = 0;
  uint32_t flags = RequestFlagNone;
  uint64_t cache_salt_lo = 0;
  uint64_t cache_salt_hi = 0;
  std::optional<ThinkingBudgetView> thinking_budget{};
  uint32_t head_tokens = 0;
};

// Zero-copy decoded view of a client Request frame
struct DecodedRequestView {
  uint64_t request_id = 0;
  RequestPriority priority = RequestPriority::Normal;
  ConstraintMode constraint = ConstraintMode::None;
  uint64_t absolute_deadline_unix_micros = 0;
  uint64_t remaining_deadline_micros = 0;
  uint32_t logical_max_output_tokens = 0;
  SamplingParams sampling{};
  uint32_t generation_prompt_tokens = 0;
  uint32_t flags = 0;
  uint64_t cache_salt_lo = 0;
  uint64_t cache_salt_hi = 0;
  uint32_t thinking_budget_tokens = kNoThinkingBudget;
  uint32_t thinking_also_ends = 0;
  uint32_t head_tokens = 0;
  LeSpan<uint32_t> prompt_tokens{};
  uint32_t image_span_count = 0;
  const uint8_t *image_spans_raw = nullptr;  // image_span_count * 40 bytes
  std::span<const uint8_t> image_pixels{};
  LeSpan<uint32_t> score_tokens{};
  LeSpan<uint32_t> thinking_end_tokens{};

  [[nodiscard]] ImageSpanDesc image_span(uint32_t i) const noexcept {
    const uint8_t *p = image_spans_raw + size_t{i} * kImageSpanBytes;
    ImageSpanDesc s;
    s.offset = detail::load_le32(p + 0);
    s.tokens = detail::load_le32(p + 4);
    s.grid_height = detail::load_le32(p + 8);
    s.grid_width = detail::load_le32(p + 12);
    s.content_height = detail::load_le32(p + 16);
    s.content_width = detail::load_le32(p + 20);
    s.digest_lo = detail::load_le64(p + 24);
    s.digest_hi = detail::load_le64(p + 32);
    return s;
  }
};

struct CancelView { uint64_t request_id = 0; };
struct StopView { uint64_t request_id = 0; };
struct StatusRequestView { uint64_t correlation_id = 0; };
struct ReleaseRequestView { uint64_t correlation_id = 0; };

struct MaskResponseView {
  uint64_t request_id = 0;
  uint64_t mask_request_id = 0;
  LeSpan<uint32_t> mask_words{};
  LeSpan<uint32_t> forced_tokens{};
};

// Engine -> Client zero-copy event views
struct WarmingEventView {
  uint32_t steps_done = 0;
  uint32_t steps = 0;
};

struct ReadyEventView {
  uint32_t max_concurrent_requests = 0;
  uint32_t max_context_tokens = 0;
  bool vision = false;
  uint32_t vocabulary_size = 0;
  uint32_t mask_rows = 0;
  LeSpan<uint32_t> stop_tokens{};
};

struct StartEventView {
  uint64_t request_id = 0;
  uint32_t lane = 0;
  uint32_t matched_prompt_tokens = 0;
  uint32_t prefix_tokens = 0;
  StateSource state_source = StateSource::None;
  bool lost_state = false;
  ReuseEnd reuse_end = ReuseEnd::NothingMatched;
  uint32_t reuse_end_tokens = 0;
};

struct PromptProgressEventView {
  uint64_t request_id = 0;
  uint32_t processed_tokens = 0;
  uint64_t elapsed_micros = 0;
};

struct TokensEventView {
  uint64_t request_id = 0;
  uint32_t sequence_offset = 0;
  LeSpan<uint32_t> tokens{};
};

struct MaskRequestEventView {
  uint64_t request_id = 0;
  uint64_t mask_request_id = 0;
  uint32_t words_per_mask = 0;
  LeSpan<uint32_t> simulation_tokens{};
  LeSpan<uint32_t> parents{};
};

struct DoneEventView {
  uint64_t request_id = 0;
  FinishReason reason = FinishReason::Stop;
  bool bounded = false;
  uint32_t prompt_tokens = 0;
  uint32_t completion_tokens = 0;
  uint64_t prefill_micros = 0;
  uint64_t decode_micros = 0;
  uint64_t wall_micros = 0;
  uint32_t deduplicated_tokens = 0;
  uint32_t drafted_tokens = 0;
  uint32_t accepted_draft_tokens = 0;
  uint32_t spec_cycles = 0;
  LeSpan<float> option_logits{};
};

struct ErrorEventView {
  FailureClass failure_class = FailureClass::RequestError;
  bool retryable = false;
  uint32_t retry_after_seconds = 0;
  uint64_t request_id = 0;
  CapacityLimit capacity_limit = CapacityLimit::None;
  uint32_t fits_tokens = 0;
  std::string_view code{};
  std::string_view message{};
};

struct StatusJsonEventView {
  uint64_t correlation_id = 0;
  std::string_view json{};
};

struct StartFailedEventView {
  StartFailureKind kind = StartFailureKind::Internal;
  ShortfallBound bound = ShortfallBound::DeviceMemory;
  uint64_t required_bytes = 0;
  uint64_t budget_bytes = 0;
  uint32_t plan_context_tokens = 0;
  std::string_view message{};
};

using ClientMessageView = std::variant<DecodedRequestView, CancelView, MaskResponseView,
                                       StatusRequestView, ReleaseRequestView, StopView>;

using EngineEventView = std::variant<ReadyEventView, StartEventView, PromptProgressEventView,
                                     TokensEventView, MaskRequestEventView, DoneEventView,
                                     ErrorEventView, StatusJsonEventView, StartFailedEventView,
                                     WarmingEventView>;

struct FrameView {
  FrameType type = FrameType::Request;
  std::span<const uint8_t> payload{};
};

// ============================================================================
// Payload bounds validation
// ============================================================================
struct PayloadBounds {
  uint64_t minimum = 0;
  uint64_t maximum = 0;
};

[[nodiscard]] inline std::optional<PayloadBounds> payload_bounds(FrameType type, const Limits &lim) noexcept {
  auto clamp = [&](uint64_t mn, uint64_t mx) -> PayloadBounds {
    return {mn, std::min(mx, lim.max_frame_payload_bytes)};
  };
  switch (type) {
    case FrameType::Request: return clamp(kRequestFixedBytes, lim.max_frame_payload_bytes);
    case FrameType::Cancel:
    case FrameType::Stop: return clamp(kRequestEndFixedBytes, kRequestEndFixedBytes);
    case FrameType::MaskResponse:
      return clamp(kMaskResponseFixedBytes,
                   kMaskResponseFixedBytes + (uint64_t{lim.max_mask_words} + lim.max_forced_words()) * 4ULL);
    case FrameType::StatusRequest: return clamp(kStatusRequestFixedBytes, kStatusRequestFixedBytes);
    case FrameType::ReleaseRequest: return clamp(kReleaseRequestFixedBytes, kReleaseRequestFixedBytes);
    case FrameType::Ready: return clamp(kReadyFixedBytes, lim.max_frame_payload_bytes);
    case FrameType::Start: return clamp(kStartFixedBytes, kStartFixedBytes);
    case FrameType::PromptProgress: return clamp(kPromptProgressFixedBytes, kPromptProgressFixedBytes);
    case FrameType::Tokens:
      return clamp(kTokensFixedBytes, kTokensFixedBytes + uint64_t{lim.max_token_batch} * 4ULL);
    case FrameType::MaskRequest:
      return clamp(kMaskRequestFixedBytes, kMaskRequestFixedBytes + uint64_t{lim.max_simulation_tokens} * 8ULL);
    case FrameType::Done:
      return clamp(kDoneFixedBytes, kDoneFixedBytes + uint64_t{kMaxScoreOptions} * 4ULL);
    case FrameType::Error:
      return clamp(kErrorFixedBytes, kErrorFixedBytes + lim.max_error_string_bytes * 2ULL);
    case FrameType::StatusJson:
      return clamp(kStatusJsonFixedBytes, kStatusJsonFixedBytes + lim.max_status_json_bytes);
    case FrameType::StartFailed:
      return clamp(kStartFailedFixedBytes, kStartFailedFixedBytes + lim.max_error_string_bytes);
    case FrameType::Warming: return clamp(kWarmingFixedBytes, kWarmingFixedBytes);
  }
  return std::nullopt;
}

// ============================================================================
// Zero-allocation Hot-Path Encoder (writes directly into caller buffer!)
// ============================================================================

inline void write_header(uint8_t *dst, FrameType type, uint64_t payload_bytes) noexcept {
  std::memcpy(dst, kMagic.data(), 4);
  detail::store_le16(dst + 4, kProtocolVersion);
  detail::store_le16(dst + 6, static_cast<uint16_t>(type));
  detail::store_le64(dst + 8, payload_bytes);
}

[[nodiscard]] inline uint64_t request_payload_size(const RequestView &req) noexcept {
  const uint64_t end_cnt = req.thinking_budget ? req.thinking_budget->end_tokens.size() : 0;
  return kRequestFixedBytes + req.prompt_tokens.size() * 4ULL +
         req.image_spans.size() * kImageSpanBytes + req.image_pixels.size() +
         req.score_tokens.size() * 4ULL + end_cnt * 4ULL;
}

inline StatusCode encode_request_into(std::vector<uint8_t> &buf, const RequestView &req,
                                      const Limits &lim = {}) {
  if (req.request_id == 0) return StatusCode::InvalidField;
  if (req.prompt_tokens.empty() || req.prompt_tokens.size() > lim.max_prompt_tokens)
    return StatusCode::LimitExceeded;
  if (req.image_spans.size() > lim.max_image_spans) return StatusCode::LimitExceeded;
  if (req.flags & ~kAllRequestFlags) return StatusCode::InvalidField;
  const uint64_t payload_bytes = request_payload_size(req);
  if (payload_bytes > lim.max_frame_payload_bytes) return StatusCode::FrameTooLarge;

  buf.resize(kFrameHeaderBytes + static_cast<size_t>(payload_bytes));
  uint8_t *p = buf.data();
  write_header(p, FrameType::Request, payload_bytes);
  p += kFrameHeaderBytes;

  const uint32_t tb_tokens = req.thinking_budget ? req.thinking_budget->tokens : kNoThinkingBudget;
  const uint32_t tb_end_cnt =
      req.thinking_budget ? static_cast<uint32_t>(req.thinking_budget->end_tokens.size()) : 0U;
  const uint32_t tb_also_ends = req.thinking_budget ? req.thinking_budget->also_ends : 0U;

  detail::store_le64(p + 0, req.request_id);
  p[8] = static_cast<uint8_t>(req.priority);
  p[9] = static_cast<uint8_t>(req.constraint);
  detail::store_le64(p + 10, req.absolute_deadline_unix_micros);
  detail::store_le64(p + 18, req.remaining_deadline_micros);
  detail::store_le32(p + 26, req.logical_max_output_tokens);
  detail::store_le32(p + 30, static_cast<uint32_t>(req.prompt_tokens.size()));
  detail::store_le32(p + 34, static_cast<uint32_t>(req.image_spans.size()));
  detail::store_lef32(p + 38, req.sampling.temperature);
  detail::store_lef32(p + 42, req.sampling.top_p);
  detail::store_le32(p + 46, req.sampling.top_k);
  detail::store_lef32(p + 50, req.sampling.presence_penalty);
  detail::store_lef32(p + 54, req.sampling.frequency_penalty);
  detail::store_lef32(p + 58, req.sampling.repetition_penalty);
  detail::store_lef32(p + 62, req.sampling.min_p);
  detail::store_le64(p + 66, req.sampling.seed);
  detail::store_le32(p + 74, static_cast<uint32_t>(req.score_tokens.size()));
  detail::store_le32(p + 78, req.generation_prompt_tokens);
  detail::store_le32(p + 82, req.flags);
  detail::store_le64(p + 86, req.cache_salt_lo);
  detail::store_le64(p + 94, req.cache_salt_hi);
  detail::store_le32(p + 102, tb_tokens);
  detail::store_le32(p + 106, tb_end_cnt);
  detail::store_le32(p + 110, tb_also_ends);
  detail::store_le32(p + 114, req.head_tokens);
  p += kRequestFixedBytes;

  detail::store_words_le32(p, req.prompt_tokens);
  p += req.prompt_tokens.size() * 4;

  for (const ImageSpanDesc &s : req.image_spans) {
    detail::store_le32(p + 0, s.offset);
    detail::store_le32(p + 4, s.tokens);
    detail::store_le32(p + 8, s.grid_height);
    detail::store_le32(p + 12, s.grid_width);
    detail::store_le32(p + 16, s.content_height);
    detail::store_le32(p + 20, s.content_width);
    detail::store_le64(p + 24, s.digest_lo);
    detail::store_le64(p + 32, s.digest_hi);
    p += kImageSpanBytes;
  }
  if (!req.image_pixels.empty()) {
    std::memcpy(p, req.image_pixels.data(), req.image_pixels.size());
    p += req.image_pixels.size();
  }
  detail::store_words_le32(p, req.score_tokens);
  p += req.score_tokens.size() * 4;
  if (req.thinking_budget && !req.thinking_budget->end_tokens.empty()) {
    detail::store_words_le32(p, req.thinking_budget->end_tokens);
  }
  return StatusCode::Ok;
}

inline StatusCode encode_u64_frame_into(std::vector<uint8_t> &buf, FrameType type, uint64_t val) {
  buf.resize(kFrameHeaderBytes + 8);
  write_header(buf.data(), type, 8);
  detail::store_le64(buf.data() + kFrameHeaderBytes, val);
  return StatusCode::Ok;
}

inline StatusCode encode_cancel_into(std::vector<uint8_t> &buf, uint64_t request_id) {
  if (request_id == 0) return StatusCode::InvalidField;
  return encode_u64_frame_into(buf, FrameType::Cancel, request_id);
}

inline StatusCode encode_stop_into(std::vector<uint8_t> &buf, uint64_t request_id) {
  if (request_id == 0) return StatusCode::InvalidField;
  return encode_u64_frame_into(buf, FrameType::Stop, request_id);
}

inline StatusCode encode_status_request_into(std::vector<uint8_t> &buf, uint64_t correlation_id) {
  return encode_u64_frame_into(buf, FrameType::StatusRequest, correlation_id);
}

inline StatusCode encode_release_request_into(std::vector<uint8_t> &buf, uint64_t correlation_id) {
  return encode_u64_frame_into(buf, FrameType::ReleaseRequest, correlation_id);
}

inline StatusCode encode_mask_response_into(std::vector<uint8_t> &buf, uint64_t request_id,
                                            uint64_t mask_request_id,
                                            std::span<const uint32_t> mask_words,
                                            std::span<const uint32_t> forced_tokens) {
  if (!request_id || !mask_request_id || mask_words.empty()) return StatusCode::InvalidField;
  const uint64_t payload_bytes =
      kMaskResponseFixedBytes + (mask_words.size() + forced_tokens.size()) * 4ULL;
  buf.resize(kFrameHeaderBytes + static_cast<size_t>(payload_bytes));
  uint8_t *p = buf.data();
  write_header(p, FrameType::MaskResponse, payload_bytes);
  p += kFrameHeaderBytes;
  detail::store_le64(p + 0, request_id);
  detail::store_le64(p + 8, mask_request_id);
  detail::store_le32(p + 16, static_cast<uint32_t>(mask_words.size()));
  detail::store_le32(p + 20, static_cast<uint32_t>(forced_tokens.size()));
  p += kMaskResponseFixedBytes;
  detail::store_words_le32(p, mask_words);
  p += mask_words.size() * 4;
  detail::store_words_le32(p, forced_tokens);
  return StatusCode::Ok;
}

// Engine-event encoders (for mock servers, loopback tests, and proxy bridges)
inline StatusCode encode_warming_into(std::vector<uint8_t> &buf, uint32_t steps_done, uint32_t steps) {
  buf.resize(kFrameHeaderBytes + kWarmingFixedBytes);
  write_header(buf.data(), FrameType::Warming, kWarmingFixedBytes);
  detail::store_le32(buf.data() + kFrameHeaderBytes + 0, steps_done);
  detail::store_le32(buf.data() + kFrameHeaderBytes + 4, steps);
  return StatusCode::Ok;
}

inline StatusCode encode_ready_into(std::vector<uint8_t> &buf, uint32_t max_conc, uint32_t max_ctx,
                                    bool vision, uint32_t vocab_size, uint32_t mask_rows,
                                    std::span<const uint32_t> stop_tokens) {
  const uint64_t payload_bytes = kReadyFixedBytes + stop_tokens.size() * 4ULL;
  buf.resize(kFrameHeaderBytes + static_cast<size_t>(payload_bytes));
  uint8_t *p = buf.data();
  write_header(p, FrameType::Ready, payload_bytes);
  p += kFrameHeaderBytes;
  detail::store_le32(p + 0, max_conc);
  detail::store_le32(p + 4, max_ctx);
  p[8] = vision ? 1U : 0U;
  detail::store_le32(p + 9, vocab_size);
  detail::store_le32(p + 13, mask_rows);
  detail::store_le32(p + 17, static_cast<uint32_t>(stop_tokens.size()));
  detail::store_words_le32(p + kReadyFixedBytes, stop_tokens);
  return StatusCode::Ok;
}

inline StatusCode encode_start_into(std::vector<uint8_t> &buf, const StartEventView &ev) {
  buf.resize(kFrameHeaderBytes + kStartFixedBytes);
  uint8_t *p = buf.data();
  write_header(p, FrameType::Start, kStartFixedBytes);
  p += kFrameHeaderBytes;
  detail::store_le64(p + 0, ev.request_id);
  detail::store_le32(p + 8, ev.lane);
  detail::store_le32(p + 12, ev.matched_prompt_tokens);
  detail::store_le32(p + 16, ev.prefix_tokens);
  p[20] = static_cast<uint8_t>(ev.state_source);
  p[21] = ev.lost_state ? 1U : 0U;
  p[22] = static_cast<uint8_t>(ev.reuse_end);
  detail::store_le32(p + 23, ev.reuse_end_tokens);
  return StatusCode::Ok;
}

inline StatusCode encode_prompt_progress_into(std::vector<uint8_t> &buf, uint64_t req_id,
                                              uint32_t processed, uint64_t elapsed_us) {
  buf.resize(kFrameHeaderBytes + kPromptProgressFixedBytes);
  uint8_t *p = buf.data();
  write_header(p, FrameType::PromptProgress, kPromptProgressFixedBytes);
  p += kFrameHeaderBytes;
  detail::store_le64(p + 0, req_id);
  detail::store_le32(p + 8, processed);
  detail::store_le64(p + 12, elapsed_us);
  return StatusCode::Ok;
}

inline StatusCode encode_tokens_into(std::vector<uint8_t> &buf, uint64_t req_id,
                                     uint32_t seq_offset, std::span<const uint32_t> tokens) {
  const uint64_t payload_bytes = kTokensFixedBytes + tokens.size() * 4ULL;
  buf.resize(kFrameHeaderBytes + static_cast<size_t>(payload_bytes));
  uint8_t *p = buf.data();
  write_header(p, FrameType::Tokens, payload_bytes);
  p += kFrameHeaderBytes;
  detail::store_le64(p + 0, req_id);
  detail::store_le32(p + 8, seq_offset);
  detail::store_le32(p + 12, static_cast<uint32_t>(tokens.size()));
  detail::store_words_le32(p + kTokensFixedBytes, tokens);
  return StatusCode::Ok;
}

// Stack/fixed-buffer ultra-fast encoder for Tokens frame (0 heap allocations guaranteed!)
inline size_t encode_tokens_stack(std::span<uint8_t> dst, uint64_t req_id, uint32_t seq_offset,
                                  std::span<const uint32_t> tokens) noexcept {
  const size_t total = kFrameHeaderBytes + kTokensFixedBytes + tokens.size() * 4;
  if (dst.size() < total) return 0;
  uint8_t *p = dst.data();
  write_header(p, FrameType::Tokens, kTokensFixedBytes + tokens.size() * 4ULL);
  p += kFrameHeaderBytes;
  detail::store_le64(p + 0, req_id);
  detail::store_le32(p + 8, seq_offset);
  detail::store_le32(p + 12, static_cast<uint32_t>(tokens.size()));
  detail::store_words_le32(p + kTokensFixedBytes, tokens);
  return total;
}

inline StatusCode encode_mask_request_into(std::vector<uint8_t> &buf, uint64_t req_id,
                                           uint64_t mask_req_id, uint32_t words_per_mask,
                                           std::span<const uint32_t> sim_tokens,
                                           std::span<const uint32_t> parents) {
  if (sim_tokens.size() != parents.size()) return StatusCode::InvalidField;
  const uint64_t payload_bytes = kMaskRequestFixedBytes + sim_tokens.size() * 8ULL;
  buf.resize(kFrameHeaderBytes + static_cast<size_t>(payload_bytes));
  uint8_t *p = buf.data();
  write_header(p, FrameType::MaskRequest, payload_bytes);
  p += kFrameHeaderBytes;
  detail::store_le64(p + 0, req_id);
  detail::store_le64(p + 8, mask_req_id);
  detail::store_le32(p + 16, words_per_mask);
  detail::store_le32(p + 20, static_cast<uint32_t>(sim_tokens.size()));
  p += kMaskRequestFixedBytes;
  detail::store_words_le32(p, sim_tokens);
  p += sim_tokens.size() * 4;
  detail::store_words_le32(p, parents);
  return StatusCode::Ok;
}

inline StatusCode encode_done_into(std::vector<uint8_t> &buf, const DoneEventView &ev,
                                   std::span<const float> option_logits = {}) {
  const uint64_t payload_bytes = kDoneFixedBytes + option_logits.size() * 4ULL;
  buf.resize(kFrameHeaderBytes + static_cast<size_t>(payload_bytes));
  uint8_t *p = buf.data();
  write_header(p, FrameType::Done, payload_bytes);
  p += kFrameHeaderBytes;
  detail::store_le64(p + 0, ev.request_id);
  p[8] = static_cast<uint8_t>(ev.reason);
  p[9] = ev.bounded ? 1U : 0U;
  detail::store_le32(p + 10, ev.prompt_tokens);
  detail::store_le32(p + 14, ev.completion_tokens);
  detail::store_le64(p + 18, ev.prefill_micros);
  detail::store_le64(p + 26, ev.decode_micros);
  detail::store_le64(p + 34, ev.wall_micros);
  detail::store_le32(p + 42, ev.deduplicated_tokens);
  detail::store_le32(p + 46, ev.drafted_tokens);
  detail::store_le32(p + 50, ev.accepted_draft_tokens);
  detail::store_le32(p + 54, ev.spec_cycles);
  detail::store_le32(p + 58, static_cast<uint32_t>(option_logits.size()));
  detail::store_words_lef32(p + kDoneFixedBytes, option_logits);
  return StatusCode::Ok;
}

inline StatusCode encode_error_into(std::vector<uint8_t> &buf, const ErrorEventView &ev) {
  const uint64_t payload_bytes = kErrorFixedBytes + ev.code.size() + ev.message.size();
  buf.resize(kFrameHeaderBytes + static_cast<size_t>(payload_bytes));
  uint8_t *p = buf.data();
  write_header(p, FrameType::Error, payload_bytes);
  p += kFrameHeaderBytes;
  p[0] = static_cast<uint8_t>(ev.failure_class);
  p[1] = ev.retryable ? 1U : 0U;
  detail::store_le32(p + 2, ev.retry_after_seconds);
  detail::store_le64(p + 6, ev.request_id);
  p[14] = static_cast<uint8_t>(ev.capacity_limit);
  detail::store_le32(p + 15, ev.fits_tokens);
  detail::store_le32(p + 19, static_cast<uint32_t>(ev.code.size()));
  detail::store_le32(p + 23, static_cast<uint32_t>(ev.message.size()));
  p += kErrorFixedBytes;
  if (!ev.code.empty()) {
    std::memcpy(p, ev.code.data(), ev.code.size());
    p += ev.code.size();
  }
  if (!ev.message.empty()) {
    std::memcpy(p, ev.message.data(), ev.message.size());
  }
  return StatusCode::Ok;
}

inline StatusCode encode_status_json_into(std::vector<uint8_t> &buf, uint64_t correlation_id,
                                          std::string_view json) {
  const uint64_t payload_bytes = kStatusJsonFixedBytes + json.size();
  buf.resize(kFrameHeaderBytes + static_cast<size_t>(payload_bytes));
  uint8_t *p = buf.data();
  write_header(p, FrameType::StatusJson, payload_bytes);
  p += kFrameHeaderBytes;
  detail::store_le64(p, correlation_id);
  if (!json.empty()) std::memcpy(p + kStatusJsonFixedBytes, json.data(), json.size());
  return StatusCode::Ok;
}

inline StatusCode encode_start_failed_into(std::vector<uint8_t> &buf, const StartFailedEventView &ev) {
  const uint64_t payload_bytes = kStartFailedFixedBytes + ev.message.size();
  buf.resize(kFrameHeaderBytes + static_cast<size_t>(payload_bytes));
  uint8_t *p = buf.data();
  write_header(p, FrameType::StartFailed, payload_bytes);
  p += kFrameHeaderBytes;
  p[0] = static_cast<uint8_t>(ev.kind);
  p[1] = static_cast<uint8_t>(ev.bound);
  detail::store_le64(p + 2, ev.required_bytes);
  detail::store_le64(p + 10, ev.budget_bytes);
  detail::store_le32(p + 18, ev.plan_context_tokens);
  detail::store_le32(p + 22, static_cast<uint32_t>(ev.message.size()));
  if (!ev.message.empty()) std::memcpy(p + kStartFailedFixedBytes, ev.message.data(), ev.message.size());
  return StatusCode::Ok;
}

// ============================================================================
// Zero-Copy Payload Decoders (0 heap allocations!)
// ============================================================================

inline StatusCode decode_engine_event(const FrameView &frame, EngineEventView &out,
                                      const Limits &lim = {}) noexcept {
  const uint8_t *p = frame.payload.data();
  const size_t n = frame.payload.size();

  switch (frame.type) {
    case FrameType::Warming: {
      if (n != kWarmingFixedBytes) return StatusCode::InvalidPayloadLength;
      WarmingEventView ev;
      ev.steps_done = detail::load_le32(p + 0);
      ev.steps = detail::load_le32(p + 4);
      if (ev.steps == 0 || ev.steps_done > ev.steps) return StatusCode::InvalidField;
      out = ev;
      return StatusCode::Ok;
    }
    case FrameType::Ready: {
      if (n < kReadyFixedBytes) return StatusCode::InvalidPayloadLength;
      ReadyEventView ev;
      ev.max_concurrent_requests = detail::load_le32(p + 0);
      ev.max_context_tokens = detail::load_le32(p + 4);
      if (p[8] > 1) return StatusCode::InvalidField;
      ev.vision = p[8] != 0;
      ev.vocabulary_size = detail::load_le32(p + 9);
      ev.mask_rows = detail::load_le32(p + 13);
      const uint32_t stop_cnt = detail::load_le32(p + 17);
      if (uint64_t{stop_cnt} * 4ULL != n - kReadyFixedBytes) return StatusCode::InvalidPayloadLength;
      if (!ev.max_concurrent_requests || !ev.max_context_tokens || !ev.vocabulary_size ||
          !ev.mask_rows || stop_cnt == 0) {
        return StatusCode::InvalidField;
      }
      ev.stop_tokens = LeSpan<uint32_t>(p + kReadyFixedBytes, stop_cnt);
      out = ev;
      return StatusCode::Ok;
    }
    case FrameType::Start: {
      if (n != kStartFixedBytes) return StatusCode::InvalidPayloadLength;
      StartEventView ev;
      ev.request_id = detail::load_le64(p + 0);
      ev.lane = detail::load_le32(p + 8);
      ev.matched_prompt_tokens = detail::load_le32(p + 12);
      ev.prefix_tokens = detail::load_le32(p + 16);
      if (p[20] > 2 || p[21] > 1 || p[22] > 3) return StatusCode::InvalidField;
      ev.state_source = static_cast<StateSource>(p[20]);
      ev.lost_state = p[21] != 0;
      ev.reuse_end = static_cast<ReuseEnd>(p[22]);
      ev.reuse_end_tokens = detail::load_le32(p + 23);
      if (!ev.request_id) return StatusCode::InvalidField;
      out = ev;
      return StatusCode::Ok;
    }
    case FrameType::PromptProgress: {
      if (n != kPromptProgressFixedBytes) return StatusCode::InvalidPayloadLength;
      PromptProgressEventView ev;
      ev.request_id = detail::load_le64(p + 0);
      ev.processed_tokens = detail::load_le32(p + 8);
      ev.elapsed_micros = detail::load_le64(p + 12);
      if (!ev.request_id || ev.processed_tokens > lim.max_prompt_tokens) return StatusCode::InvalidField;
      out = ev;
      return StatusCode::Ok;
    }
    case FrameType::Tokens: {
      if (n < kTokensFixedBytes) return StatusCode::InvalidPayloadLength;
      TokensEventView ev;
      ev.request_id = detail::load_le64(p + 0);
      ev.sequence_offset = detail::load_le32(p + 8);
      const uint32_t cnt = detail::load_le32(p + 12);
      if (!ev.request_id || cnt == 0 || cnt > lim.max_token_batch) return StatusCode::InvalidField;
      if (uint64_t{cnt} * 4ULL != n - kTokensFixedBytes) return StatusCode::InvalidPayloadLength;
      ev.tokens = LeSpan<uint32_t>(p + kTokensFixedBytes, cnt);
      out = ev;
      return StatusCode::Ok;
    }
    case FrameType::MaskRequest: {
      if (n < kMaskRequestFixedBytes) return StatusCode::InvalidPayloadLength;
      MaskRequestEventView ev;
      ev.request_id = detail::load_le64(p + 0);
      ev.mask_request_id = detail::load_le64(p + 8);
      ev.words_per_mask = detail::load_le32(p + 16);
      const uint32_t cnt = detail::load_le32(p + 20);
      if (!ev.request_id || !ev.mask_request_id || !ev.words_per_mask || cnt > lim.max_simulation_tokens)
        return StatusCode::InvalidField;
      if (uint64_t{cnt} * 8ULL != n - kMaskRequestFixedBytes) return StatusCode::InvalidPayloadLength;
      ev.simulation_tokens = LeSpan<uint32_t>(p + kMaskRequestFixedBytes, cnt);
      ev.parents = LeSpan<uint32_t>(p + kMaskRequestFixedBytes + size_t{cnt} * 4, cnt);
      out = ev;
      return StatusCode::Ok;
    }
    case FrameType::Done: {
      if (n < kDoneFixedBytes) return StatusCode::InvalidPayloadLength;
      DoneEventView ev;
      ev.request_id = detail::load_le64(p + 0);
      if (p[8] > 2 || p[9] > 1) return StatusCode::InvalidField;
      ev.reason = static_cast<FinishReason>(p[8]);
      ev.bounded = p[9] != 0;
      ev.prompt_tokens = detail::load_le32(p + 10);
      ev.completion_tokens = detail::load_le32(p + 14);
      ev.prefill_micros = detail::load_le64(p + 18);
      ev.decode_micros = detail::load_le64(p + 26);
      ev.wall_micros = detail::load_le64(p + 34);
      ev.deduplicated_tokens = detail::load_le32(p + 42);
      ev.drafted_tokens = detail::load_le32(p + 46);
      ev.accepted_draft_tokens = detail::load_le32(p + 50);
      ev.spec_cycles = detail::load_le32(p + 54);
      const uint32_t opt_cnt = detail::load_le32(p + 58);
      if (!ev.request_id || uint64_t{opt_cnt} * 4ULL != n - kDoneFixedBytes)
        return StatusCode::InvalidPayloadLength;
      ev.option_logits = LeSpan<float>(p + kDoneFixedBytes, opt_cnt);
      out = ev;
      return StatusCode::Ok;
    }
    case FrameType::Error: {
      if (n < kErrorFixedBytes) return StatusCode::InvalidPayloadLength;
      ErrorEventView ev;
      if (p[0] < 1 || p[0] > 3 || p[1] > 1 || p[14] > 4) return StatusCode::InvalidField;
      ev.failure_class = static_cast<FailureClass>(p[0]);
      ev.retryable = p[1] != 0;
      ev.retry_after_seconds = detail::load_le32(p + 2);
      ev.request_id = detail::load_le64(p + 6);
      ev.capacity_limit = static_cast<CapacityLimit>(p[14]);
      ev.fits_tokens = detail::load_le32(p + 15);
      const uint32_t code_len = detail::load_le32(p + 19);
      const uint32_t msg_len = detail::load_le32(p + 23);
      if (code_len == 0 || code_len > lim.max_error_string_bytes || msg_len > lim.max_error_string_bytes)
        return StatusCode::LimitExceeded;
      if (uint64_t{code_len} + msg_len != n - kErrorFixedBytes) return StatusCode::InvalidPayloadLength;
      const char *base = reinterpret_cast<const char *>(p + kErrorFixedBytes);
      ev.code = std::string_view(base, code_len);
      ev.message = std::string_view(base + code_len, msg_len);
      out = ev;
      return StatusCode::Ok;
    }
    case FrameType::StatusJson: {
      if (n <= kStatusJsonFixedBytes) return StatusCode::InvalidPayloadLength;
      StatusJsonEventView ev;
      ev.correlation_id = detail::load_le64(p + 0);
      ev.json = std::string_view(reinterpret_cast<const char *>(p + kStatusJsonFixedBytes),
                                 n - kStatusJsonFixedBytes);
      out = ev;
      return StatusCode::Ok;
    }
    case FrameType::StartFailed: {
      if (n < kStartFailedFixedBytes) return StatusCode::InvalidPayloadLength;
      StartFailedEventView ev;
      if (p[0] > 8 || p[1] > 2) return StatusCode::InvalidField;
      ev.kind = static_cast<StartFailureKind>(p[0]);
      ev.bound = static_cast<ShortfallBound>(p[1]);
      ev.required_bytes = detail::load_le64(p + 2);
      ev.budget_bytes = detail::load_le64(p + 10);
      ev.plan_context_tokens = detail::load_le32(p + 18);
      const uint32_t msg_len = detail::load_le32(p + 22);
      if (msg_len > lim.max_error_string_bytes) return StatusCode::LimitExceeded;
      if (msg_len != n - kStartFailedFixedBytes) return StatusCode::InvalidPayloadLength;
      ev.message = std::string_view(reinterpret_cast<const char *>(p + kStartFailedFixedBytes), msg_len);
      out = ev;
      return StatusCode::Ok;
    }
    default:
      return StatusCode::UnknownFrameType;
  }
}

inline StatusCode decode_client_message(const FrameView &frame, ClientMessageView &out,
                                        const Limits &lim = {}) noexcept {
  const uint8_t *p = frame.payload.data();
  const size_t n = frame.payload.size();

  switch (frame.type) {
    case FrameType::Request: {
      if (n < kRequestFixedBytes) return StatusCode::InvalidPayloadLength;
      DecodedRequestView r;
      r.request_id = detail::load_le64(p + 0);
      if (p[8] > 2 || p[9] > 1) return StatusCode::InvalidField;
      r.priority = static_cast<RequestPriority>(p[8]);
      r.constraint = static_cast<ConstraintMode>(p[9]);
      r.absolute_deadline_unix_micros = detail::load_le64(p + 10);
      r.remaining_deadline_micros = detail::load_le64(p + 18);
      r.logical_max_output_tokens = detail::load_le32(p + 26);
      const uint32_t prompt_cnt = detail::load_le32(p + 30);
      const uint32_t span_cnt = detail::load_le32(p + 34);
      r.sampling.temperature = detail::load_lef32(p + 38);
      r.sampling.top_p = detail::load_lef32(p + 42);
      r.sampling.top_k = detail::load_le32(p + 46);
      r.sampling.presence_penalty = detail::load_lef32(p + 50);
      r.sampling.frequency_penalty = detail::load_lef32(p + 54);
      r.sampling.repetition_penalty = detail::load_lef32(p + 58);
      r.sampling.min_p = detail::load_lef32(p + 62);
      r.sampling.seed = detail::load_le64(p + 66);
      const uint32_t score_cnt = detail::load_le32(p + 74);
      r.generation_prompt_tokens = detail::load_le32(p + 78);
      r.flags = detail::load_le32(p + 82);
      r.cache_salt_lo = detail::load_le64(p + 86);
      r.cache_salt_hi = detail::load_le64(p + 94);
      r.thinking_budget_tokens = detail::load_le32(p + 102);
      const uint32_t think_end_cnt = detail::load_le32(p + 106);
      r.thinking_also_ends = detail::load_le32(p + 110);
      r.head_tokens = detail::load_le32(p + 114);

      if (!r.request_id || (r.flags & ~kAllRequestFlags)) return StatusCode::InvalidField;
      if (prompt_cnt == 0 || prompt_cnt > lim.max_prompt_tokens || span_cnt > lim.max_image_spans ||
          score_cnt > kMaxScoreOptions || think_end_cnt > kMaximumThinkingEndTokens) {
        return StatusCode::LimitExceeded;
      }

      size_t off = kRequestFixedBytes;
      const uint64_t prompt_bytes = uint64_t{prompt_cnt} * 4ULL;
      const uint64_t span_bytes = uint64_t{span_cnt} * kImageSpanBytes;
      if (prompt_bytes > n - off) return StatusCode::InvalidPayloadLength;
      r.prompt_tokens = LeSpan<uint32_t>(p + off, prompt_cnt);
      off += static_cast<size_t>(prompt_bytes);

      if (span_bytes > n - off) return StatusCode::InvalidPayloadLength;
      r.image_span_count = span_cnt;
      r.image_spans_raw = span_cnt ? (p + off) : nullptr;
      uint64_t pixel_bytes = 0;
      for (uint32_t i = 0; i < span_cnt; ++i) {
        const ImageSpanDesc sp = r.image_span(i);
        const uint64_t sb = sp.pixel_bytes(lim.image_patch_pixels);
        if (sb > lim.max_frame_payload_bytes - pixel_bytes) return StatusCode::LimitExceeded;
        pixel_bytes += sb;
      }
      off += static_cast<size_t>(span_bytes);

      const uint64_t tail_words_bytes = (uint64_t{score_cnt} + think_end_cnt) * 4ULL;
      if (pixel_bytes + tail_words_bytes != n - off) return StatusCode::InvalidPayloadLength;
      r.image_pixels = std::span<const uint8_t>(p + off, static_cast<size_t>(pixel_bytes));
      off += static_cast<size_t>(pixel_bytes);
      r.score_tokens = LeSpan<uint32_t>(p + off, score_cnt);
      off += size_t{score_cnt} * 4;
      r.thinking_end_tokens = LeSpan<uint32_t>(p + off, think_end_cnt);
      out = r;
      return StatusCode::Ok;
    }
    case FrameType::Cancel: {
      if (n != kRequestEndFixedBytes) return StatusCode::InvalidPayloadLength;
      const uint64_t id = detail::load_le64(p);
      if (!id) return StatusCode::InvalidField;
      out = CancelView{id};
      return StatusCode::Ok;
    }
    case FrameType::Stop: {
      if (n != kRequestEndFixedBytes) return StatusCode::InvalidPayloadLength;
      const uint64_t id = detail::load_le64(p);
      if (!id) return StatusCode::InvalidField;
      out = StopView{id};
      return StatusCode::Ok;
    }
    case FrameType::StatusRequest: {
      if (n != kStatusRequestFixedBytes) return StatusCode::InvalidPayloadLength;
      out = StatusRequestView{detail::load_le64(p)};
      return StatusCode::Ok;
    }
    case FrameType::ReleaseRequest: {
      if (n != kReleaseRequestFixedBytes) return StatusCode::InvalidPayloadLength;
      out = ReleaseRequestView{detail::load_le64(p)};
      return StatusCode::Ok;
    }
    case FrameType::MaskResponse: {
      if (n < kMaskResponseFixedBytes) return StatusCode::InvalidPayloadLength;
      MaskResponseView mr;
      mr.request_id = detail::load_le64(p + 0);
      mr.mask_request_id = detail::load_le64(p + 8);
      const uint32_t wcnt = detail::load_le32(p + 16);
      const uint32_t fcnt = detail::load_le32(p + 20);
      if (!mr.request_id || !mr.mask_request_id || wcnt == 0) return StatusCode::InvalidField;
      if (wcnt > lim.max_mask_words || fcnt > lim.max_forced_words()) return StatusCode::LimitExceeded;
      if ((uint64_t{wcnt} + fcnt) * 4ULL != n - kMaskResponseFixedBytes)
        return StatusCode::InvalidPayloadLength;
      mr.mask_words = LeSpan<uint32_t>(p + kMaskResponseFixedBytes, wcnt);
      mr.forced_tokens = LeSpan<uint32_t>(p + kMaskResponseFixedBytes + size_t{wcnt} * 4, fcnt);
      out = mr;
      return StatusCode::Ok;
    }
    default:
      return StatusCode::UnknownFrameType;
  }
}

// ============================================================================
// Zero-Copy Incremental Streaming Frame Decoder
//   - Fast path: when a full frame lies contiguously in `bytes`, yields a
//     FrameView directly into `bytes` with ZERO memcpy and ZERO heap allocation!
//   - Split path: reassembles partial headers/payloads across arbitrary chunk
//     boundaries inside a pre-reserved staging buffer.
// ============================================================================
enum class DecodeRole : uint8_t { EngineEvents, ClientFrames, Any };

struct StreamStep {
  size_t consumed = 0;
  StatusCode status = StatusCode::NeedMoreData;
  std::optional<FrameView> frame{};
};

class StreamFrameDecoder {
 public:
  explicit StreamFrameDecoder(DecodeRole role = DecodeRole::EngineEvents, Limits lim = {},
                              size_t initial_staging_bytes = 65536)
      : role_(role), limits_(lim) {
    staging_.reserve(initial_staging_bytes);
  }

  void reset() noexcept {
    hdr_bytes_ = 0;
    reading_payload_ = false;
    expected_payload_ = 0;
    staging_.clear();
    failed_ = StatusCode::Ok;
  }

  [[nodiscard]] StatusCode validate_header_bytes(const uint8_t *hdr, FrameType &ft,
                                                 uint64_t &payload_len) const noexcept {
    if (std::memcmp(hdr, kMagic.data(), 4) != 0) return StatusCode::BadMagic;
    const uint16_t ver = detail::load_le16(hdr + 4);
    if (ver != kProtocolVersion) return StatusCode::UnsupportedVersion;
    const uint16_t raw_type = detail::load_le16(hdr + 6);
    if (!is_known_frame_type(raw_type, ft)) return StatusCode::UnknownFrameType;
    if (role_ == DecodeRole::EngineEvents && !is_engine_event(ft)) return StatusCode::UnknownFrameType;
    if (role_ == DecodeRole::ClientFrames && !is_client_frame(ft)) return StatusCode::UnknownFrameType;
    payload_len = detail::load_le64(hdr + 8);
    const auto bounds = payload_bounds(ft, limits_);
    if (!bounds) return StatusCode::UnknownFrameType;
    if (payload_len > bounds->maximum) return StatusCode::FrameTooLarge;
    if (payload_len < bounds->minimum) return StatusCode::InvalidPayloadLength;
    return StatusCode::Ok;
  }

  // Consumes at most one complete frame from `bytes`. Returned FrameView stays valid until
  // the next call to consume() or caller mutates `bytes`.
  [[nodiscard]] StreamStep consume(std::span<const uint8_t> bytes) {
    if (failed_ != StatusCode::Ok) return {0, failed_, std::nullopt};
    if (bytes.empty()) return {0, StatusCode::NeedMoreData, std::nullopt};

    // HOT PATH: zero-copy, zero-allocation when starting at a fresh frame boundary
    // and the complete frame is contiguous in `bytes`!
    if (!reading_payload_ && hdr_bytes_ == 0 && bytes.size() >= kFrameHeaderBytes) {
      FrameType ft = FrameType::Request;
      uint64_t plen = 0;
      const StatusCode hs = validate_header_bytes(bytes.data(), ft, plen);
      if (hs != StatusCode::Ok) {
        failed_ = hs;
        return {kFrameHeaderBytes, hs, std::nullopt};
      }
      if (plen <= bytes.size() - kFrameHeaderBytes) {
        const size_t total = kFrameHeaderBytes + static_cast<size_t>(plen);
        return {total, StatusCode::Ok,
                FrameView{ft, bytes.subspan(kFrameHeaderBytes, static_cast<size_t>(plen))}};
      }
      // Header complete, payload spans next read: stage what we have
      cur_type_ = ft;
      expected_payload_ = plen;
      reading_payload_ = true;
      staging_.clear();
      if (staging_.capacity() < expected_payload_) staging_.reserve(static_cast<size_t>(expected_payload_));
      const size_t avail = bytes.size() - kFrameHeaderBytes;
      staging_.insert(staging_.end(), bytes.data() + kFrameHeaderBytes, bytes.data() + bytes.size());
      (void)avail;
      return {bytes.size(), StatusCode::NeedMoreData, std::nullopt};
    }

    size_t consumed = 0;
    while (consumed < bytes.size()) {
      if (!reading_payload_) {
        const size_t take = std::min(kFrameHeaderBytes - hdr_bytes_, bytes.size() - consumed);
        std::memcpy(hdr_.data() + hdr_bytes_, bytes.data() + consumed, take);
        hdr_bytes_ += take;
        consumed += take;
        if (hdr_bytes_ < kFrameHeaderBytes) return {consumed, StatusCode::NeedMoreData, std::nullopt};

        const StatusCode hs = validate_header_bytes(hdr_.data(), cur_type_, expected_payload_);
        if (hs != StatusCode::Ok) {
          failed_ = hs;
          return {consumed, hs, std::nullopt};
        }
        hdr_bytes_ = 0;
        reading_payload_ = true;
        staging_.clear();
        if (expected_payload_ <= bytes.size() - consumed) {
          // Payload sits contiguously in remaining input -> zero-copy yield!
          const size_t plen = static_cast<size_t>(expected_payload_);
          FrameView fv{cur_type_, bytes.subspan(consumed, plen)};
          consumed += plen;
          reading_payload_ = false;
          expected_payload_ = 0;
          return {consumed, StatusCode::Ok, fv};
        }
        if (staging_.capacity() < expected_payload_) staging_.reserve(static_cast<size_t>(expected_payload_));
      }

      const size_t needed = static_cast<size_t>(expected_payload_) - staging_.size();
      const size_t take = std::min(needed, bytes.size() - consumed);
      staging_.insert(staging_.end(), bytes.data() + consumed, bytes.data() + consumed + take);
      consumed += take;
      if (staging_.size() == expected_payload_) {
        reading_payload_ = false;
        expected_payload_ = 0;
        return {consumed, StatusCode::Ok, FrameView{cur_type_, std::span<const uint8_t>(staging_)}};
      }
    }
    return {consumed, StatusCode::NeedMoreData, std::nullopt};
  }

  [[nodiscard]] StatusCode finish() noexcept {
    if (failed_ != StatusCode::Ok) return failed_;
    if (hdr_bytes_ != 0 || reading_payload_) {
      failed_ = StatusCode::TruncatedFrame;
      return StatusCode::TruncatedFrame;
    }
    return StatusCode::Ok;
  }

  [[nodiscard]] const Limits &limits() const noexcept { return limits_; }

 private:
  DecodeRole role_;
  Limits limits_;
  std::array<uint8_t, kFrameHeaderBytes> hdr_{};
  size_t hdr_bytes_ = 0;
  bool reading_payload_ = false;
  FrameType cur_type_ = FrameType::Request;
  uint64_t expected_payload_ = 0;
  std::vector<uint8_t> staging_;
  StatusCode failed_ = StatusCode::Ok;
};

// ============================================================================
// Direct AF_UNIX Binary Client for Splash's Native C++ Engine (`build/splash`)
// ============================================================================
class SplhUnixClient {
 public:
  explicit SplhUnixClient(Limits lim = {}, size_t rx_buf_bytes = 65536)
      : limits_(lim), decoder_(DecodeRole::EngineEvents, lim), rx_buf_(rx_buf_bytes) {
    tx_buf_.reserve(4096);
  }

  ~SplhUnixClient() { close_fd(); }

  SplhUnixClient(const SplhUnixClient &) = delete;
  SplhUnixClient &operator=(const SplhUnixClient &) = delete;

  bool connect_unix(std::string_view socket_path, bool nonblocking = false) noexcept {
    close_fd();
    if (socket_path.empty() || socket_path.size() >= sizeof(sockaddr_un::sun_path)) return false;
    const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return false;
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, socket_path.data(), socket_path.size());
    addr.sun_path[socket_path.size()] = '\0';
    if (::connect(fd, reinterpret_cast<const sockaddr *>(&addr), sizeof(addr)) < 0) {
      ::close(fd);
      return false;
    }
    if (nonblocking) {
      const int fl = ::fcntl(fd, F_GETFL, 0);
      if (fl >= 0) ::fcntl(fd, F_SETFL, fl | O_NONBLOCK);
    }
    fd_ = fd;
    rx_head_ = 0;
    rx_tail_ = 0;
    decoder_.reset();
    return true;
  }

  void attach_fd(int fd) noexcept {
    close_fd();
    fd_ = fd;
    rx_head_ = 0;
    rx_tail_ = 0;
    decoder_.reset();
  }

  void close_fd() noexcept {
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
    rx_head_ = 0;
    rx_tail_ = 0;
    decoder_.reset();
  }

  [[nodiscard]] int fd() const noexcept { return fd_; }
  [[nodiscard]] bool connected() const noexcept { return fd_ >= 0; }

  StatusCode send_all(std::span<const uint8_t> bytes) noexcept {
    if (fd_ < 0) return StatusCode::IoError;
    size_t sent = 0;
    while (sent < bytes.size()) {
      const ssize_t n = ::send(fd_, bytes.data() + sent, bytes.size() - sent, 0);
      if (n > 0) {
        sent += static_cast<size_t>(n);
      } else if (n < 0 && errno == EINTR) {
        continue;
      } else {
        return StatusCode::IoError;
      }
    }
    return StatusCode::Ok;
  }

  StatusCode send_request(const RequestView &req) {
    const StatusCode s = encode_request_into(tx_buf_, req, limits_);
    if (s != StatusCode::Ok) return s;
    return send_all(tx_buf_);
  }

  StatusCode send_cancel(uint64_t request_id) {
    const StatusCode s = encode_cancel_into(tx_buf_, request_id);
    if (s != StatusCode::Ok) return s;
    return send_all(tx_buf_);
  }

  StatusCode send_stop(uint64_t request_id) {
    const StatusCode s = encode_stop_into(tx_buf_, request_id);
    if (s != StatusCode::Ok) return s;
    return send_all(tx_buf_);
  }

  StatusCode send_status_request(uint64_t correlation_id) {
    const StatusCode s = encode_status_request_into(tx_buf_, correlation_id);
    if (s != StatusCode::Ok) return s;
    return send_all(tx_buf_);
  }

  StatusCode send_release_request(uint64_t correlation_id) {
    const StatusCode s = encode_release_request_into(tx_buf_, correlation_id);
    if (s != StatusCode::Ok) return s;
    return send_all(tx_buf_);
  }

  StatusCode send_mask_response(uint64_t request_id, uint64_t mask_request_id,
                                std::span<const uint32_t> mask_words,
                                std::span<const uint32_t> forced_tokens = {}) {
    const StatusCode s =
        encode_mask_response_into(tx_buf_, request_id, mask_request_id, mask_words, forced_tokens);
    if (s != StatusCode::Ok) return s;
    return send_all(tx_buf_);
  }

  // Receive and zero-copy decode the next EngineEvent from the UNIX socket.
  // Returned view's slices stay valid until the next recv_next_event() call.
  StatusCode recv_next_event(EngineEventView &out) {
    if (fd_ < 0) return StatusCode::IoError;
    while (true) {
      if (rx_head_ < rx_tail_) {
        const auto avail = std::span<const uint8_t>(rx_buf_.data() + rx_head_, rx_tail_ - rx_head_);
        const StreamStep step = decoder_.consume(avail);
        rx_head_ += step.consumed;
        if (rx_head_ == rx_tail_) {
          rx_head_ = 0;
          rx_tail_ = 0;
        }
        if (step.status == StatusCode::Ok && step.frame) {
          return decode_engine_event(*step.frame, out, limits_);
        }
        if (step.status != StatusCode::NeedMoreData) return step.status;
      }

      if (rx_head_ > 0 && rx_tail_ > rx_head_) {
        const size_t rem = rx_tail_ - rx_head_;
        std::memmove(rx_buf_.data(), rx_buf_.data() + rx_head_, rem);
        rx_head_ = 0;
        rx_tail_ = rem;
      } else if (rx_head_ == rx_tail_) {
        rx_head_ = 0;
        rx_tail_ = 0;
      }

      const ssize_t n = ::recv(fd_, rx_buf_.data() + rx_tail_, rx_buf_.size() - rx_tail_, 0);
      if (n > 0) {
        rx_tail_ += static_cast<size_t>(n);
      } else if (n == 0) {
        const StatusCode fin = decoder_.finish();
        return fin == StatusCode::Ok ? StatusCode::TruncatedFrame : fin;
      } else if (errno == EINTR) {
        continue;
      } else if (errno == EAGAIN || errno == EWOULDBLOCK) {
        return StatusCode::NeedMoreData;
      } else {
        return StatusCode::IoError;
      }
    }
  }

 private:
  int fd_ = -1;
  Limits limits_;
  StreamFrameDecoder decoder_;
  std::vector<uint8_t> tx_buf_;
  std::vector<uint8_t> rx_buf_;
  size_t rx_head_ = 0;
  size_t rx_tail_ = 0;
};

}  // namespace splh
