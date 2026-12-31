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
//
// ZenzRerankRewriter re-ranks the top candidates of each conversion segment
// with a small GGUF language model (zenz-v3.2-small, served via a vendored
// azooKey fork of llama.cpp), without touching Mozc's converter or dictionary.
//
// Design summary (Dev_note 6-21, revised 2026-12-31):
//  - The prompt holds the confirmed text on the left and the reading of the
//    WHOLE sentence, so the words after a segment also influence its choice.
//    It is decoded once per conversion.
//  - Segments are processed from left to right. The candidates of a segment are
//    scored by their negative log-likelihood per character (NLL) on top of the
//    prompt, rolling the KV cache back each time. The text chosen for the
//    segment is then appended to the prompt.
//  - Mozc's own order is the base. A candidate is only penalized for being less
//    likely than the best one, so nothing moves unless the model says so.
//  - User dictionary words and kana-only candidates are treated specially,
//    since the model does not know rare names (see RerankSegment()).
//  - TODO(要検証): the model file path is currently the developer-machine
//    path under mozc_custom/_local/models. Packaging/installer strategy
//    for shipping the model has not been decided yet; see Dev_note §7.

#ifndef MOZC_REWRITER_ZENZ_RERANK_REWRITER_H_
#define MOZC_REWRITER_ZENZ_RERANK_REWRITER_H_

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "converter/segments.h"
#include "request/conversion_request.h"
#include "rewriter/rewriter_interface.h"

// Forward-declare the llama.cpp C API types so this header does not need to
// pull in third_party/llama_cpp/include/llama.h (and its ggml transitive
// includes) for every translation unit that merely constructs a Rewriter.
struct llama_model;
struct llama_context;
struct llama_vocab;

namespace mozc {

// A rewriter that re-ranks the top candidates of each conversion segment
// using a local GGUF language model (zenz). See file comment for design.
//
// If the model fails to load (missing file, incompatible GGUF, etc.), the
// rewriter silently disables itself: Rewrite() becomes a no-op returning
// false, so the rest of the conversion pipeline is unaffected. This is a
// deliberate MVP choice so a missing/misconfigured model never breaks
// ordinary conversion.
class ZenzRerankRewriter : public RewriterInterface {
 public:
  // `model_path` is a filesystem path to a GGUF model file (e.g.
  // zenz-v3.2-small-Q5_K_M.gguf). The model is loaded eagerly in the
  // constructor; see IsAvailable() to check whether loading succeeded.
  explicit ZenzRerankRewriter(absl::string_view model_path);
  ZenzRerankRewriter(const ZenzRerankRewriter&) = delete;
  ZenzRerankRewriter& operator=(const ZenzRerankRewriter&) = delete;
  ~ZenzRerankRewriter() override;

  int capability(const ConversionRequest& request) const override;

  bool Rewrite(const ConversionRequest& request,
               Segments* segments) const override;

  // Returns true iff the model/context were loaded successfully and this
  // rewriter is able to score candidates. Exposed mainly for testing.
  bool IsAvailable() const { return model_ != nullptr && ctx_ != nullptr; }

 private:
  // Decodes `text` at position `*pos` of the KV cache, dropping whatever was
  // there, and advances `*pos`. Returns the logits after the last token, or
  // std::nullopt if the text does not fit in the context or decoding failed.
  std::optional<std::vector<float>> DecodeText(absl::string_view text,
                                               bool parse_special,
                                               int* pos) const;

  // Re-scores the candidates of a single conversion segment in place. The KV
  // cache must hold the prompt up to `prefix_len`, and `prefix_logits` are the
  // logits after it. Returns true if the candidate order was changed. Gives up
  // (segment untouched) once `deadline` has passed.
  bool RerankSegment(int prefix_len, const std::vector<float>& prefix_logits,
                     absl::Time deadline, Segment* segment) const;

  // Computes the per-character NLL of `candidate_value` following the
  // already-decoded shared prefix (whose KV cache state is assumed current
  // at position `prefix_len`, with `cached_prefix_logits` being the logits
  // produced at the prefix's last position). On return, the KV cache is
  // rolled back to `prefix_len` again (i.e. candidate-specific tokens are
  // removed) so the next call starts from the same shared prefix state.
  // Returns std::nullopt if the candidate could not be tokenized/scored.
  std::optional<double> ScoreCandidateNllPerChar(
      absl::string_view candidate_value, int prefix_len,
      const std::vector<float>& cached_prefix_logits) const;

  std::string model_path_;
  llama_model* model_ = nullptr;
  llama_context* ctx_ = nullptr;
  const llama_vocab* vocab_ = nullptr;
  int n_vocab_ = 0;
};

}  // namespace mozc

#endif  // MOZC_REWRITER_ZENZ_RERANK_REWRITER_H_
