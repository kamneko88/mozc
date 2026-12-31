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

#include "rewriter/zenz_rerank_rewriter.h"

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

#include "absl/strings/string_view.h"
#include "converter/attribute.h"
#include "converter/candidate.h"
#include "converter/segments.h"
#include "protocol/config.pb.h"
#include "request/conversion_request.h"
#include "testing/gunit.h"
#include "testing/mozctest.h"

namespace mozc {
namespace {

// Same as kZenzModelPath in rewriter.cc. The tests are skipped where the model
// does not exist.
constexpr char kModelPath[] =
    "D:\\Data\\10_Projects\\dev\\mozc_custom\\_local\\models\\"
    "zenz-v3.2-small-Q5_K_M.gguf";

struct Cand {
  absl::string_view value;
  int32_t cost;
  uint32_t attributes = 0;
};

class ZenzRerankRewriterTest : public testing::TestWithTempUserProfile {
 protected:
  void SetUp() override {
    rewriter_ = std::make_unique<ZenzRerankRewriter>(kModelPath);
    if (!rewriter_->IsAvailable()) {
      GTEST_SKIP() << "model not found";
    }
  }

  static void AddSegment(absl::string_view key,
                         std::initializer_list<Cand> candidates,
                         Segments* segments) {
    Segment* segment = segments->push_back_segment();
    segment->set_key(key);
    for (const Cand& c : candidates) {
      converter::Candidate* candidate = segment->add_candidate();
      candidate->key = std::string(key);
      candidate->content_key = std::string(key);
      candidate->value = std::string(c.value);
      candidate->content_value = std::string(c.value);
      candidate->cost = c.cost;
      candidate->attributes = c.attributes;
    }
  }

  std::vector<std::string> Rewrite(Segments* segments) const {
    // Do not let a busy machine run out of the time budget.
    config::Config config;
    config.set_zenz_time_budget_msec(60000);
    const ConversionRequest request =
        ConversionRequestBuilder().SetConfig(config).Build();
    rewriter_->Rewrite(request, segments);
    std::vector<std::string> values;
    const Segment& segment = segments->conversion_segment(0);
    for (size_t i = 0; i < segment.candidates_size(); ++i) {
      values.push_back(segment.candidate(i).value);
    }
    return values;
  }

  std::unique_ptr<ZenzRerankRewriter> rewriter_;
};

TEST_F(ZenzRerankRewriterTest, FollowingSegmentDecides) {
  {
    Segments segments;
    AddSegment("きかいを", {{"機会を", 6696}, {"機械を", 6900}}, &segments);
    AddSegment("うごかす", {{"動かす", 5000}}, &segments);
    EXPECT_EQ(Rewrite(&segments)[0], "機械を");
  }
  {
    Segments segments;
    AddSegment("きかいを", {{"機械を", 6696}, {"機会を", 6900}}, &segments);
    AddSegment("のがす", {{"逃す", 5000}}, &segments);
    EXPECT_EQ(Rewrite(&segments)[0], "機会を");
  }
}

// Expensive user dictionary words placed second must not hide the candidates
// behind them. The former first candidate stays next to the new one.
TEST_F(ZenzRerankRewriterTest, UserDictionaryWordsInBetween) {
  constexpr uint32_t kUser = converter::Attribute::USER_DICTIONARY;
  Segments segments;
  AddSegment("じしんが",
             {{"自身が", 7426},
              {"次心が", 17601, kUser},
              {"自心が", 17837, kUser},
              {"地震が", 7900}},
             &segments);
  AddSegment("おきて", {{"起きて", 4000}}, &segments);
  AddSegment("つなみが", {{"津波が", 11295}}, &segments);
  AddSegment("くる", {{"来る", 3542}}, &segments);
  EXPECT_EQ(Rewrite(&segments),
            (std::vector<std::string>{"地震が", "自身が", "次心が", "自心が"}));
}

TEST_F(ZenzRerankRewriterTest, RespectsUserDictionaryWordAtTop) {
  Segments segments;
  AddSegment("きかいを",
             {{"奇怪を", 6696, converter::Attribute::USER_DICTIONARY},
              {"機械を", 6700}},
             &segments);
  AddSegment("うごかす", {{"動かす", 5000}}, &segments);
  EXPECT_EQ(Rewrite(&segments)[0], "奇怪を");
}

TEST_F(ZenzRerankRewriterTest, RespectsContextSensitiveCandidateAtTop) {
  Segments segments;
  AddSegment("いっぱつ",
             {{"一髪", 3500, converter::Attribute::CONTEXT_SENSITIVE},
              {"一発", 3600}},
             &segments);
  EXPECT_EQ(Rewrite(&segments)[0], "一髪");
}

TEST_F(ZenzRerankRewriterTest, KanaDoesNotBeatRareName) {
  Segments segments;
  AddSegment("よねずけんし", {{"米津玄師", 8000}, {"よねずけんし", 8100}},
             &segments);
  EXPECT_EQ(Rewrite(&segments)[0], "米津玄師");
}

}  // namespace
}  // namespace mozc
