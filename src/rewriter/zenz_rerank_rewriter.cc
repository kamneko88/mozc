// Copyright 2010-2021, Google Inc.
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are
// met:
//
//     * Redistributions of source code must retain the above copyright
// notice, this list of conditions and the following disclaimer.
//     * Redistributions in binary form must reproduce the above
// copyright notice, this list of conditions and the following disclaimer
// in the documentation and/or other materials provided with the
// distribution.
//     * Neither the name of Google Inc. nor the names of its
// contributors may be used to endorse or promote products derived from
// this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
// A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
// OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
// SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
// LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
// DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
// THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
//
// mozc_custom original file. Not part of upstream google/mozc.
// See zenz_rerank_rewriter.h for the design summary.

#include "rewriter/zenz_rerank_rewriter.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "base/file_stream.h"
#include "base/file_util.h"
#include "base/strings/japanese.h"
#include "base/system_util.h"
#include "base/util.h"
#include "converter/attribute.h"
#include "converter/candidate.h"
#include "converter/segments.h"
#include "protocol/config.pb.h"
#include "request/conversion_request.h"
#include "llama.h"  // @llama_cpp//:llama_cpp (see bazel/BUILD.llama_cpp.bazel)

namespace mozc {
namespace {

// zenz-v3 prompt special tokens (Unicode Private Use Area). Written as
// literal UTF-8 byte sequences (rather than \u escapes) so the exact bytes
// are independent of the compiler's source/execution charset handling.
//   U+EE00 (input/reading marker)  -> EE B8 80
//   U+EE01 (output marker)         -> EE B8 81
//   U+EE02 (left-context marker)   -> EE B8 82
// Source: AzooKeyKanaKanjiConverter/Docs/zenzai.md (azooKey/AzooKeyKanaKanjiConverter).
// TODO(要検証): 実際のzenzモデルのGGUFボキャブラリでこれらが1トークンとして
// 認識されるか（llama_tokenize(parse_special=true)）は未確認。
constexpr absl::string_view kInputTag("\xEE\xB8\x80", 3);    // U+EE00
constexpr absl::string_view kOutputTag("\xEE\xB8\x81", 3);   // U+EE01
constexpr absl::string_view kContextTag("\xEE\xB8\x82", 3);  // U+EE02

// Compare at most this many candidates per segment.
constexpr size_t kTopN = 5;
// Look for them among this many candidates from the top.
constexpr size_t kMaxScan = 50;

// A candidate is penalized by kWeight * clamp(nll - nll_min, 0, kNllSpan), where
// nll is the negative log-likelihood per character and nll_min belongs to the
// candidate the model likes best. The unit of the penalty is that of Mozc's
// cost. Tuned on 2026-12-31 with 391 conversion cases, with and without a large
// user dictionary; the results are flat for kWeight between 1500 and 4000.
constexpr double kWeight = 3000.0;
constexpr double kNllSpan = 4.0;

// Appends one line of timing numbers (no typed text) to
// <user profile>/zenz_timing.log. The file is restarted when it exceeds 1 MB.
void LogTiming(absl::Duration elapsed, size_t segments, size_t scored,
               bool timed_out, uint32_t budget_msec, int threads) {
  const std::string path = FileUtil::JoinPath(
      SystemUtil::GetUserProfileDirectory(), "zenz_timing.log");
  OutputFileStream ofs(path, std::ios::app);
  ofs.seekp(0, std::ios::end);
  if (ofs.tellp() > (1 << 20)) {
    ofs.close();
    ofs.open(FileUtil::JoinPath(SystemUtil::GetUserProfileDirectory(),
                                "zenz_timing.log"),
             std::ios::trunc);
  }
  ofs << absl::StrFormat("elapsed_ms=%d segments=%d scored=%d timeout=%d budget=%d threads=%d\n",
                         absl::ToInt64Milliseconds(elapsed), segments, scored,
                         timed_out ? 1 : 0, budget_msec, threads);
}

// Computes -log(softmax(logits)[token]), i.e. the negative log-likelihood
// of `token` under the distribution described by `logits` (length n_vocab).
double NegLogLikelihood(const float* logits, int n_vocab, llama_token token) {
  float max_logit = logits[0];
  for (int i = 1; i < n_vocab; ++i) {
    max_logit = std::max(max_logit, logits[i]);
  }
  double sum_exp = 0.0;
  for (int i = 0; i < n_vocab; ++i) {
    sum_exp += std::exp(static_cast<double>(logits[i] - max_logit));
  }
  const double log_sum_exp = static_cast<double>(max_logit) + std::log(sum_exp);
  if (token < 0 || token >= n_vocab) {
    // Should not happen (token ids come from llama_tokenize against the
    // same vocab), but guard defensively rather than reading out of bounds.
    return log_sum_exp;
  }
  return log_sum_exp - static_cast<double>(logits[token]);
}

// Builds the left-context text: up to the last 2 confirmed history segments.
// The segments being converted are not included here: they are part of the
// prompt itself (see Rewrite()).
std::string BuildLeftContext(const Segments& segments) {
  std::string context;
  const size_t hist_size = segments.history_segments_size();
  const size_t hist_start = hist_size > 2 ? hist_size - 2 : 0;
  for (size_t h = hist_start; h < hist_size; ++h) {
    const Segment& hs = segments.history_segment(h);
    if (hs.candidates_size() > 0) {
      context.append(hs.candidate(0).value);
    }
  }
  return context;
}

// Returns true if the candidates of `segment` should be re-ranked.
bool IsRerankTarget(const Segment& segment) {
  if (segment.segment_type() == Segment::FIXED_VALUE) {
    return false;
  }
  if (segment.candidates_size() <= 1) {
    return false;
  }
  // Zenz is a kana-kanji model. Readings without any kana (expressions such
  // as "1+1=", alphanumerics, symbols) keep Mozc's own order; otherwise the
  // calculator result is pushed below the expression itself. Only HIRAGANA is
  // checked because "ー" and "・", which stand for "-" and "/" in expressions,
  // are classified as KATAKANA.
  return Util::ContainsScriptType(segment.key(), Util::HIRAGANA);
}

// Returns true if `value` is written in kana only (no kanji, alphabet, number).
bool IsKanaOnly(absl::string_view value) {
  return !Util::ContainsScriptType(value, Util::KANJI) &&
         !Util::ContainsScriptType(value, Util::ALPHABET) &&
         !Util::ContainsScriptType(value, Util::NUMBER);
}

}  // namespace

ZenzRerankRewriter::ZenzRerankRewriter(absl::string_view model_path)
    : model_path_(std::string(model_path)) {
  // Safe to call even if another llama.cpp-backed component has already
  // initialized the backend; ZenzRerankRewriter is currently the only user.
  llama_backend_init();

  llama_model_params mparams = llama_model_default_params();
  mparams.n_gpu_layers = 0;  // CPU only for now (GPU/CUDA path is 未検証).

  model_ = llama_model_load_from_file(model_path_.c_str(), mparams);
  if (model_ == nullptr) {
    LOG(WARNING) << "ZenzRerankRewriter: failed to load model from "
                 << model_path_ << "; rewriter disabled.";
    return;
  }

  vocab_ = llama_model_get_vocab(model_);
  n_vocab_ = llama_vocab_n_tokens(vocab_);

  llama_context_params cparams = llama_context_default_params();
  cparams.n_ctx = 512;  // Brief context + the reading and text of 1 input.
  cparams.n_batch = 512;
  // atok-custom: back to 4 threads (2026-09-26). It was raised to 8 on
  // 2026-09-18, but on-device feedback on 2026-09-23 reported very slow
  // conversion while a heavy app (Photoshop) was running at the same time;
  // the likely cause is CPU contention with other apps, and 4 threads felt
  // fine before the bump. Do not raise it again without measuring with a
  // heavy app running.
  cparams.n_threads = 4;        // TODO(要検証・要チューニング)
  cparams.n_threads_batch = 4;  // TODO(要検証・要チューニング)

  ctx_ = llama_init_from_model(model_, cparams);
  if (ctx_ == nullptr) {
    LOG(WARNING) << "ZenzRerankRewriter: failed to create context; "
                    "rewriter disabled.";
    llama_model_free(model_);
    model_ = nullptr;
    vocab_ = nullptr;
    return;
  }
}

ZenzRerankRewriter::~ZenzRerankRewriter() {
  if (ctx_ != nullptr) {
    llama_free(ctx_);
  }
  if (model_ != nullptr) {
    llama_model_free(model_);
  }
}

int ZenzRerankRewriter::capability(const ConversionRequest& request) const {
  if (!IsAvailable()) {
    return RewriterInterface::NOT_AVAILABLE;
  }
  return RewriterInterface::CONVERSION;
}

std::optional<double> ZenzRerankRewriter::ScoreCandidateNllPerChar(
    absl::string_view candidate_value, int prefix_len,
    const std::vector<float>& cached_prefix_logits) const {
  // Defensive reset: make sure the KV cache is exactly at "right after the
  // shared prefix" before decoding this candidate's own tokens, regardless
  // of how the previous call to this function returned.
  llama_kv_cache_seq_rm(ctx_, /*seq_id=*/0, /*p0=*/prefix_len, /*p1=*/-1);

  const size_t char_len = Util::CharsLen(candidate_value);
  if (char_len == 0) {
    return std::nullopt;
  }

  std::vector<llama_token> tokens(candidate_value.size() + 8);
  const int n_tokens = llama_tokenize(
      vocab_, candidate_value.data(),
      static_cast<int32_t>(candidate_value.size()), tokens.data(),
      static_cast<int32_t>(tokens.size()), /*add_special=*/false,
      /*parse_special=*/false);
  if (n_tokens <= 0) {
    return std::nullopt;
  }
  tokens.resize(n_tokens);

  // First candidate token is scored against the cached prefix logits (they
  // only depend on the shared prefix, so they are identical for every
  // candidate in this segment and were computed once by the caller).
  double nll_sum = NegLogLikelihood(cached_prefix_logits.data(), n_vocab_, tokens[0]);

  if (n_tokens > 1) {
    // Feed tokens[0 .. n_tokens-2] (n_tokens-1 tokens); their output logits
    // predict tokens[1 .. n_tokens-1] respectively. The last token's own
    // continuation is not scored (no EOS is appended/scored).
    const int n_feed = n_tokens - 1;
    llama_batch batch = llama_batch_init(n_feed, /*embd=*/0, /*n_seq_max=*/1);
    batch.n_tokens = n_feed;
    for (int i = 0; i < n_feed; ++i) {
      batch.token[i] = tokens[i];
      batch.pos[i] = prefix_len + i;
      batch.n_seq_id[i] = 1;
      batch.seq_id[i][0] = 0;
      batch.logits[i] = 1;  // logits needed at every fed position this time.
    }
    const int ret = llama_decode(ctx_, batch);
    llama_batch_free(batch);
    if (ret != 0) {
      LOG(WARNING) << "ZenzRerankRewriter: llama_decode failed for candidate "
                      "continuation (ret="
                   << ret << ").";
      return std::nullopt;
    }
    const float* logits_base = llama_get_logits(ctx_);
    for (int i = 0; i < n_feed; ++i) {
      const float* row = logits_base + static_cast<size_t>(i) * n_vocab_;
      nll_sum += NegLogLikelihood(row, n_vocab_, tokens[i + 1]);
    }
  }

  return nll_sum / static_cast<double>(char_len);
}

std::optional<std::vector<float>> ZenzRerankRewriter::DecodeText(
    absl::string_view text, bool parse_special, int* pos) const {
  std::vector<llama_token> tokens(text.size() + 8);
  const int n_tokens = llama_tokenize(
      vocab_, text.data(), static_cast<int32_t>(text.size()), tokens.data(),
      static_cast<int32_t>(tokens.size()), /*add_special=*/false,
      parse_special);
  if (n_tokens <= 0 ||
      *pos + n_tokens > static_cast<int>(llama_n_ctx(ctx_))) {
    return std::nullopt;
  }

  // Drop the KV state left after `*pos` by a previous segment or call.
  llama_kv_cache_seq_rm(ctx_, /*seq_id=*/0, /*p0=*/*pos, /*p1=*/-1);

  llama_batch batch = llama_batch_init(n_tokens, /*embd=*/0, /*n_seq_max=*/1);
  batch.n_tokens = n_tokens;
  for (int i = 0; i < n_tokens; ++i) {
    batch.token[i] = tokens[i];
    batch.pos[i] = *pos + i;
    batch.n_seq_id[i] = 1;
    batch.seq_id[i][0] = 0;
    batch.logits[i] = (i == n_tokens - 1) ? 1 : 0;
  }
  const int ret = llama_decode(ctx_, batch);
  llama_batch_free(batch);
  if (ret != 0) {
    LOG(WARNING) << "ZenzRerankRewriter: llama_decode failed (ret=" << ret
                 << ").";
    return std::nullopt;
  }
  *pos += n_tokens;
  const float* logits = llama_get_logits(ctx_);
  return std::vector<float>(logits, logits + n_vocab_);
}

bool ZenzRerankRewriter::RerankSegment(int prefix_len,
                                       const std::vector<float>& prefix_logits,
                                       absl::Time deadline,
                                       Segment* segment) const {
  // Mozc marks a candidate as context sensitive when its dictionary ties it to
  // the neighboring words (e.g. the last part of a set phrase). That is firmer
  // knowledge than the model's guess.
  if (segment->candidates_size() == 0 ||
      (segment->candidate(0).attributes &
       converter::Attribute::CONTEXT_SENSITIVE)) {
    return false;
  }

  // Choose the candidates to compare: the first one, and the next ones that are
  // neither duplicates nor made of user dictionary words. The user dictionary
  // rewriter lines up its words right after the first candidate, and they would
  // otherwise use up the few places worth scoring.
  std::vector<size_t> targets;
  absl::flat_hash_set<absl::string_view> seen;
  const size_t scan_size = std::min(kMaxScan, segment->candidates_size());
  for (size_t c = 0; c < scan_size && targets.size() < kTopN; ++c) {
    const converter::Candidate& candidate =
        segment->candidate(static_cast<int>(c));
    if (candidate.attributes & converter::Attribute::USER_DICTIONARY) {
      if (c == 0) {
        // Registered words are often names or abbreviations the model does not
        // know. If Mozc puts one first, respect it.
        return false;
      }
      continue;
    }
    if (seen.insert(candidate.value).second) {
      targets.push_back(c);
    }
  }
  if (targets.size() < 2) {
    return false;
  }

  struct Scored {
    size_t index;
    double nll_per_char;
    // The model falls back to kana for words it does not know (names, rare
    // compounds), so a kana-only candidate must not beat the candidates that
    // Mozc itself placed before it.
    bool may_overtake;
  };
  std::vector<Scored> scored;
  scored.reserve(targets.size());
  for (const size_t c : targets) {
    // A partially scored segment is left untouched.
    if (absl::Now() >= deadline) {
      return false;
    }
    const converter::Candidate& candidate =
        segment->candidate(static_cast<int>(c));
    const std::optional<double> nll = ScoreCandidateNllPerChar(
        candidate.value, prefix_len, prefix_logits);
    if (nll.has_value()) {
      scored.push_back({c, *nll, c == 0 || !IsKanaOnly(candidate.value)});
    }
  }
  if (scored.size() < 2) {
    // Not enough successfully-scored candidates to derive a meaningful
    // relative correction.
    return false;
  }

  double nll_min = scored[0].nll_per_char;
  for (const Scored& s : scored) {
    if (s.may_overtake) {
      nll_min = std::min(nll_min, s.nll_per_char);
    }
  }

  // Tell UserSegmentHistoryRewriter how sure the model is. The same text can
  // appear more than once with different parts of speech. Kanji or kana is a
  // matter of the user's taste, not of the context, so kana-only candidates are
  // left out on both sides of the comparison.
  double kanji_nll_min = std::numeric_limits<double>::infinity();
  for (const Scored& s : scored) {
    if (!IsKanaOnly(segment->candidate(static_cast<int>(s.index)).value)) {
      kanji_nll_min = std::min(kanji_nll_min, s.nll_per_char);
    }
  }
  for (const Scored& s : scored) {
    const std::string value =
        segment->candidate(static_cast<int>(s.index)).value;
    if (IsKanaOnly(value)) {
      continue;
    }
    const float gap = static_cast<float>(s.nll_per_char - kanji_nll_min);
    for (size_t c = 0; c < segment->candidates_size(); ++c) {
      converter::Candidate* candidate =
          segment->mutable_candidate(static_cast<int>(c));
      if (candidate->value == value) {
        candidate->zenz_gap = gap;
      }
    }
  }

  // Mozc's final order is not the order of `cost` (collocations, the user
  // dictionary and other rewriters move candidates without touching it), so
  // sorting by raw cost would break Mozc's order even where the model has no
  // opinion. Use the minimum cost of the candidate and those after it as the
  // base: it never decreases along Mozc's order, and an expensive candidate
  // moved up by a rewriter does not hold back the ones behind it.
  std::vector<double> bases(scored.size());
  double base = segment->candidate(static_cast<int>(scored.back().index)).cost;
  for (size_t i = scored.size(); i-- > 0;) {
    base = std::min<double>(
        base, segment->candidate(static_cast<int>(scored[i].index)).cost);
    bases[i] = base;
  }

  struct Ranked {
    double score;
    size_t index;
  };
  std::vector<Ranked> ranked;
  ranked.reserve(scored.size());
  double max_score = bases[0];
  for (size_t i = 0; i < scored.size(); ++i) {
    const Scored& s = scored[i];
    double score = bases[i] + kWeight * std::clamp(s.nll_per_char - nll_min,
                                                   0.0, kNllSpan);
    if (!s.may_overtake) {
      score = std::max(score, max_score);
    }
    max_score = std::max(max_score, score);
    ranked.push_back({score, s.index});
  }
  std::stable_sort(
      ranked.begin(), ranked.end(),
      [](const Ranked& a, const Ranked& b) { return a.score < b.score; });

  // The best candidate goes first. The others keep the places left by the
  // scored candidates, so that the unscored ones stay where Mozc put them.
  std::vector<size_t> order = {ranked[0].index};
  size_t next_ranked = 1;
  for (size_t c = 0; next_ranked < ranked.size(); ++c) {
    const bool is_scored =
        std::any_of(scored.begin(), scored.end(),
                    [c](const Scored& s) { return s.index == c; });
    if (!is_scored) {
      order.push_back(c);
    } else if (c != ranked[0].index) {
      order.push_back(ranked[next_ranked++].index);
    }
  }

  bool modified = false;
  // current[i] is the original index of the candidate now at position i.
  std::vector<size_t> current(segment->candidates_size());
  std::iota(current.begin(), current.end(), 0);
  for (size_t to = 0; to < order.size(); ++to) {
    const auto it = std::find(current.begin() + to, current.end(), order[to]);
    const size_t from = it - current.begin();
    if (from == to) {
      continue;
    }
    segment->move_candidate(static_cast<int>(from), static_cast<int>(to));
    std::rotate(current.begin() + to, it, it + 1);
    modified = true;
  }
  return modified;
}

bool ZenzRerankRewriter::Rewrite(const ConversionRequest& request,
                                 Segments* segments) const {
  if (!IsAvailable() || segments == nullptr) {
    return false;
  }

  // Settings from the config dialog. Segments not finished within the time
  // budget keep Mozc's own order.
  const uint32_t budget_msec = request.config().zenz_time_budget_msec();
  if (budget_msec == 0) {
    return false;
  }
  const int threads = std::clamp<int>(request.config().zenz_threads(), 1, 16);
  llama_set_n_threads(ctx_, threads, threads);

  const absl::Time start = absl::Now();
  const absl::Time deadline = start + absl::Milliseconds(budget_msec);
  size_t scored_segments = 0;
  bool timed_out = false;
  bool modified = false;

  // The prompt holds the reading of the WHOLE sentence, so the model knows what
  // follows a segment when it scores that segment's candidates. The segments
  // are then processed from left to right, and the text chosen for each one is
  // appended to the output side of the prompt.
  bool has_target = false;
  std::string reading;
  for (const Segment& segment : segments->conversion_segments()) {
    if (segment.candidates_size() == 0) {
      return false;
    }
    has_target |= IsRerankTarget(segment);
    absl::StrAppend(&reading, segment.key());
  }
  if (!has_target) {
    return false;
  }
  std::string prompt;
  if (const std::string left_context = BuildLeftContext(*segments);
      !left_context.empty()) {
    absl::StrAppend(&prompt, kContextTag, left_context);
  }
  absl::StrAppend(&prompt, kInputTag, japanese::HiraganaToKatakana(reading),
                  kOutputTag);

  int pos = 0;
  std::optional<std::vector<float>> logits =
      DecodeText(prompt, /*parse_special=*/true, &pos);
  const size_t segments_size = segments->conversion_segments_size();
  for (size_t i = 0; logits.has_value() && i < segments_size; ++i) {
    if (absl::Now() >= deadline) {
      timed_out = true;
      break;
    }
    Segment* segment = segments->mutable_conversion_segment(i);
    if (IsRerankTarget(*segment)) {
      modified |= RerankSegment(pos, *logits, deadline, segment);
      ++scored_segments;
    }
    if (i + 1 < segments_size) {
      logits = DecodeText(segment->candidate(0).value, /*parse_special=*/false,
                          &pos);
    }
  }
  timed_out = timed_out || absl::Now() >= deadline;
  LogTiming(absl::Now() - start, segments->conversion_segments_size(),
            scored_segments, timed_out, budget_msec, threads);
  return modified;
}

}  // namespace mozc
