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

#include "rewriter/user_dictionary_rewriter.h"

#include <cstddef>

#include "absl/algorithm/container.h"
#include "absl/log/check.h"
#include "absl/strings/string_view.h"
#include "base/util.h"
#include "converter/attribute.h"
#include "converter/candidate.h"
#include "converter/segments.h"
#include "dictionary/dictionary_interface.h"
#include "dictionary/dictionary_token.h"
#include "request/conversion_request.h"

namespace mozc {

namespace {

bool IsParticle(absl::string_view key) {
  constexpr absl::string_view kParticles[] = {
      "は", "が", "を", "に", "で", "と", "の", "も", "へ", "や",
      "から", "まで", "より", "には", "では", "とは", "でも", "にも", "とも"};
  return absl::c_linear_search(kParticles, key);
}

}  // namespace

// atok-custom: see the comment of the constructor.
bool UserDictionaryRewriter::IsPromotable(
    const converter::Candidate& top,
    const converter::Candidate& candidate) const {
  if (!(candidate.attributes & converter::Attribute::USER_DICTIONARY)) {
    return false;
  }
  if (user_dictionary_ == nullptr) {
    return true;
  }
  const auto is_registered = [this](absl::string_view key,
                                    absl::string_view value) {
    bool found = false;
    dictionary::InlineCallback callback;
    callback.OnToken([&](absl::string_view, absl::string_view,
                         const dictionary::Token& token) {
      if (token.value != value) {
        return dictionary::DictionaryInterface::Callback::TRAVERSE_CONTINUE;
      }
      found = true;
      return dictionary::DictionaryInterface::Callback::TRAVERSE_DONE;
    });
    user_dictionary_->LookupExact(key, &callback);
    return found;
  };
  if (is_registered(candidate.key, candidate.value)) {
    return true;
  }
  // A short word followed by leftover kana also looks like "word + particle".
  // Trust the split only when the first candidate has the same ending, or when
  // a word of some length is followed by an actual particle.
  constexpr size_t kMinReliableKeyLen = 3;
  const bool is_reliable =
      candidate.functional_value() == top.functional_value() ||
      (IsParticle(candidate.functional_key()) &&
       Util::CharsLen(candidate.content_key) >= kMinReliableKeyLen);
  return is_reliable &&
         is_registered(candidate.content_key, candidate.content_value);
}

// User-dictionary candidates are not always placed at the top.
// Since user expects that user-dictionary candidates may appear
// on the top, we simply move user-dictionary-candidate just
// "after" the top candidate.
bool UserDictionaryRewriter::Rewrite(const ConversionRequest& request,
                                     Segments* segments) const {
  DCHECK(segments);

  bool modified = false;
  for (Segment& segment : segments->conversion_segments()) {
    // final destination of the user dictionary candidate.
    int move_to_start = 1;

    for (size_t move_from = 2; move_from < segment.candidates_size();
         ++move_from) {
      if (!IsPromotable(segment.candidate(0), segment.candidate(move_from))) {
        continue;
      }

      // find the final destination of user dictionary
      // from [move_to_start .. move_from).
      int move_to = -1;
      for (int j = move_to_start; j < static_cast<int>(move_from); ++j) {
        if (!IsPromotable(segment.candidate(0), segment.candidate(j))) {
          move_to = j;
          break;
        }
      }

      // if move_to is not nil, move the candidate.
      if (move_to == -1) {
        move_to_start = move_from + 1;
      } else {
        segment.move_candidate(move_from, move_to);
        modified = true;
        move_to_start = move_to + 1;
      }
    }
  }

  return modified;
}
}  // namespace mozc
