# Local g++ unit tests for the Phase 2 server-side modules. No network access.
CXX ?= g++
CXXFLAGS ?= -std=c++20 -O2 -Wall -Wextra -pthread
ROOT := ../..
BUILD ?= build

SERVER_SRCS := $(ROOT)/src/server/http.cpp $(ROOT)/src/server/openai.cpp $(ROOT)/src/server/server.cpp
CACHE_SRCS  := $(ROOT)/src/cache/prefix_cache.cpp
SAMPLER_SRCS:= $(ROOT)/src/sampler/json_grammar.cpp $(ROOT)/src/sampler/constrained_sampler.cpp
UPLOAD_SRCS := $(ROOT)/src/upload/aligned_upload.cpp

ALL_TESTS := test_http test_gbnf test_openai test_cache test_upload test_chat_bridge

.PHONY: all run clean

all: $(ALL_TESTS)

$(BUILD):
	mkdir -p $(BUILD)

test_http: test_http.cpp $(SERVER_SRCS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $^ -o $(BUILD)/$@

test_gbnf: test_gbnf.cpp $(SAMPLER_SRCS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $^ -o $(BUILD)/$@

test_openai: test_openai.cpp $(SERVER_SRCS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $^ -o $(BUILD)/$@

test_cache: test_cache.cpp $(CACHE_SRCS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $^ -o $(BUILD)/$@

test_upload: test_upload.cpp $(UPLOAD_SRCS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $^ -o $(BUILD)/$@

test_chat_bridge: test_chat_bridge.cpp $(SERVER_SRCS) $(CACHE_SRCS) $(SAMPLER_SRCS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $^ -o $(BUILD)/$@

run: all
	@set -e; for t in $(ALL_TESTS); do ./$(BUILD)/$$t; done

clean:
	rm -rf $(BUILD)
