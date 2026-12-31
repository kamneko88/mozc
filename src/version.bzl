# Copyright 2010-2021, Google Inc.
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are
# met:
#
#     * Redistributions of source code must retain the above copyright
# notice, this list of conditions and the following disclaimer.
#     * Redistributions in binary form must reproduce the above
# copyright notice, this list of conditions and the following disclaimer
# in the documentation and/or other materials provided with the
# distribution.
#     * Neither the name of Google Inc. nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

MAJOR = 3

MINOR = 34

# BUILD number used for the OSS version.
# atok-custom: incremented from 6239 to 6240 for local dev builds
# (forces MSI upgrade detection; REVISION is left at 100 since it
# encodes the Windows/macOS channel, not a free-running build counter).
# atok-custom: incremented from 6240 to 6241 (Must #6 build)
# atok-custom: incremented from 6241 to 6242 (underline removal build)
# atok-custom: incremented from 6242 to 6243 (HIGHLIGHT_INPUT color build)
# atok-custom: incremented from 6243 to 6244 (ZenzRerankRewriter on-device test build)
# atok-custom: incremented from 6244 to 6245 (ZenzRerankRewriter n_threads 4->8)
# atok-custom: incremented from 6245 to 6246 (preedit underline styles: dotted
# input / solid converted-unfocused / bold solid focused)
# atok-custom: incremented from 6246 to 6247 (ZenzRerankRewriter n_threads 8->4)
# atok-custom: incremented from 6251 to 6252 (run Zenz before user history)
# atok-custom: incremented from 6252 to 6253 (Zenz: skip readings without hiragana)
# atok-custom: incremented from 6253 to 6254 (Zenz: use following segments, keep Mozc order)
# atok-custom: incremented from 6254 to 6255 (promote only registered user dictionary words)
# atok-custom: incremented from 6255 to 6256 (Zenz can override words learned elsewhere)
BUILD_OSS = 6256

# Number to be increased. This value may be replaced by other tools.
BUILD = BUILD_OSS

# Represent the platform and release channel.
REVISION = 100

# LINT.IfChange
DEFAULT_BUILD_LABEL_MACOS = "%d.%d.%d.%d" % (MAJOR, MINOR, BUILD, REVISION + 1)
# LINT.ThenChange(//BUILD.bazel)

# This version represents the version of Mozc IME engine (converter, predictor,
# etc.).  This version info is included both in the Mozc server and in the Mozc
# data set file so that the Mozc server can accept only the compatible version
# of data set file.  The engine version must be incremented when:
#  * POS matcher definition and/or conversion models were changed,
#  * New data are added to the data set file, and/or
#  * Any changes that loose data compatibility are made.
ENGINE_VERSION = 24

# This version is used to manage the data version and is included only in the
# data set file.  DATA_VERSION can be incremented without updating
# ENGINE_VERSION as long as it's compatible with the engine.
# This version should be reset to 0 when ENGINE_VERSION is incremented.
DATA_VERSION = 11
