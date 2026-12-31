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
#include <string>
#include <utility>
#include <vector>

#include "absl/log/check.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "converter/attribute.h"
#include "converter/candidate.h"
#include "converter/segments.h"
#include "dictionary/dictionary_mock.h"
#include "dictionary/dictionary_token.h"
#include "request/conversion_request.h"
#include "testing/gunit.h"
#include "testing/mozctest.h"

namespace mozc {
namespace {

void AddCandidate(std::string value, const bool is_user_dictionary,
                  Segments* segments) {
  Segment* seg = nullptr;
  if (segments->segments_size() == 0) {
    seg = segments->push_back_segment();
    seg->set_key("test");
  } else {
    seg = segments->mutable_segment(0);
  }
  converter::Candidate* candidate = seg->add_candidate();
  candidate->key = value;
  candidate->content_key = value;
  candidate->value = value;
  candidate->content_value = std::move(value);
  if (is_user_dictionary) {
    candidate->attributes |= converter::Attribute::USER_DICTIONARY;
  }
}

std::string GetCandidates(const Segments& segments) {
  CHECK_EQ(1, segments.segments_size());
  const Segment& seg = segments.segment(0);
  std::vector<std::string> results;
  for (size_t i = 0; i < seg.candidates_size(); ++i) {
    results.push_back(seg.candidate(i).value);
  }
  return absl::StrJoin(results, " ");
}

class UserDictionaryRewriterTest : public testing::TestWithTempUserProfile {};

TEST_F(UserDictionaryRewriterTest, RewriteTest) {
  UserDictionaryRewriter rewriter;
  const ConversionRequest request;

  {
    Segments segments;
    AddCandidate("1", false, &segments);
    AddCandidate("2", false, &segments);
    AddCandidate("3", false, &segments);
    AddCandidate("4", false, &segments);
    AddCandidate("5", false, &segments);
    EXPECT_FALSE(rewriter.Rewrite(request, &segments));
    EXPECT_EQ(GetCandidates(segments), "1 2 3 4 5");
  }

  {
    Segments segments;
    AddCandidate("1", true, &segments);
    AddCandidate("2", false, &segments);
    AddCandidate("3", false, &segments);
    AddCandidate("4", false, &segments);
    AddCandidate("5", false, &segments);
    EXPECT_FALSE(rewriter.Rewrite(request, &segments));
    EXPECT_EQ(GetCandidates(segments), "1 2 3 4 5");
  }

  {
    Segments segments;
    AddCandidate("1", false, &segments);
    AddCandidate("2", true, &segments);
    AddCandidate("3", false, &segments);
    AddCandidate("4", false, &segments);
    AddCandidate("5", false, &segments);
    EXPECT_FALSE(rewriter.Rewrite(request, &segments));
    EXPECT_EQ(GetCandidates(segments), "1 2 3 4 5");
  }

  {
    Segments segments;
    AddCandidate("1", false, &segments);
    AddCandidate("2", false, &segments);
    AddCandidate("3", true, &segments);
    AddCandidate("4", false, &segments);
    AddCandidate("5", false, &segments);
    EXPECT_TRUE(rewriter.Rewrite(request, &segments));
    EXPECT_EQ(GetCandidates(segments), "1 3 2 4 5");
  }
  {
    Segments segments;
    AddCandidate("1", false, &segments);
    AddCandidate("2", false, &segments);
    AddCandidate("3", true, &segments);
    AddCandidate("4", true, &segments);
    AddCandidate("5", false, &segments);
    EXPECT_TRUE(rewriter.Rewrite(request, &segments));
    EXPECT_EQ(GetCandidates(segments), "1 3 4 2 5");
  }
  {
    Segments segments;
    AddCandidate("1", false, &segments);
    AddCandidate("2", true, &segments);
    AddCandidate("3", true, &segments);
    AddCandidate("4", true, &segments);
    AddCandidate("5", false, &segments);
    EXPECT_FALSE(rewriter.Rewrite(request, &segments));
    EXPECT_EQ(GetCandidates(segments), "1 2 3 4 5");
  }
  {
    Segments segments;
    AddCandidate("1", true, &segments);
    AddCandidate("2", true, &segments);
    AddCandidate("3", true, &segments);
    AddCandidate("4", true, &segments);
    AddCandidate("5", true, &segments);
    EXPECT_FALSE(rewriter.Rewrite(request, &segments));
    EXPECT_EQ(GetCandidates(segments), "1 2 3 4 5");
  }
  {
    Segments segments;
    AddCandidate("1", true, &segments);
    AddCandidate("2", false, &segments);
    AddCandidate("3", false, &segments);
    AddCandidate("4", true, &segments);
    AddCandidate("5", false, &segments);
    EXPECT_TRUE(rewriter.Rewrite(request, &segments));
    EXPECT_EQ(GetCandidates(segments), "1 4 2 3 5");
  }
}

// atok-custom: only registered words are moved up when the dictionary is given.
class FakeUserDictionary : public dictionary::MockUserDictionary {
 public:
  explicit FakeUserDictionary(
      std::vector<std::pair<std::string, std::string>> words)
      : words_(std::move(words)) {}

  void LookupExact(absl::string_view key, Callback* callback) const override {
    for (const auto& [word_key, word_value] : words_) {
      if (word_key != key) {
        continue;
      }
      dictionary::Token token;
      token.key = word_key;
      token.value = word_value;
      if (callback->OnToken(key, key, token) != Callback::TRAVERSE_CONTINUE) {
        return;
      }
    }
  }

 private:
  const std::vector<std::pair<std::string, std::string>> words_;
};

void AddWord(absl::string_view content_key, absl::string_view content_value,
             absl::string_view suffix, bool is_user_dictionary,
             Segment* segment) {
  converter::Candidate* candidate = segment->add_candidate();
  candidate->content_key = std::string(content_key);
  candidate->content_value = std::string(content_value);
  candidate->key = absl::StrCat(content_key, suffix);
  candidate->value = absl::StrCat(content_value, suffix);
  if (is_user_dictionary) {
    candidate->attributes |= converter::Attribute::USER_DICTIONARY;
  }
}

TEST_F(UserDictionaryRewriterTest, OnlyRegisteredWordsArePromoted) {
  const FakeUserDictionary dictionary({{"じ", "次"},
                                       {"しん", "心"},
                                       {"か", "過"},
                                       {"じしん", "慈清"},
                                       {"てんかいよう", "展開用"}});
  const UserDictionaryRewriter rewriter(&dictionary);
  const ConversionRequest request;
  {
    // Made of two registered fragments vs. a registered word.
    Segments segments;
    Segment* segment = segments.push_back_segment();
    segment->set_key("じしん");
    AddWord("じしん", "自身", "", false, segment);
    AddWord("じしん", "地震", "", false, segment);
    AddWord("じしん", "次心", "", true, segment);
    AddWord("じしん", "慈清", "", true, segment);
    EXPECT_TRUE(rewriter.Rewrite(request, &segments));
    EXPECT_EQ(GetCandidates(segments), "自身 慈清 地震 次心");
  }
  {
    // A registered word followed by leftover kana.
    Segments segments;
    Segment* segment = segments.push_back_segment();
    segment->set_key("かんきょう");
    AddWord("かんきょう", "環境", "", false, segment);
    AddWord("かんきょう", "艦橋", "", false, segment);
    AddWord("か", "過", "んきょう", true, segment);
    EXPECT_FALSE(rewriter.Rewrite(request, &segments));
  }
  {
    // A registered word followed by a particle, split differently at the top.
    Segments segments;
    Segment* segment = segments.push_back_segment();
    segment->set_key("てんかいようには");
    AddWord("てんかい", "展開", "ようには", false, segment);
    AddWord("てんかい", "転回", "ようには", false, segment);
    AddWord("てんかいよう", "展開用", "には", true, segment);
    EXPECT_TRUE(rewriter.Rewrite(request, &segments));
    EXPECT_EQ(GetCandidates(segments), "展開ようには 展開用には 転回ようには");
  }
}

}  // namespace
}  // namespace mozc
