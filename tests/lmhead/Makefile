CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -pthread -march=native
ROOT := ../..
INC := -I$(ROOT)/src/model -I$(ROOT)/src/lmhead
SRC := $(ROOT)/src/model/gguf.cpp $(ROOT)/src/model/model_config.cpp \
       $(ROOT)/src/model/gguf_arena.cpp $(ROOT)/src/lmhead/lmhead_avx2.cpp
BUILD := /tmp/xllm-tests
HEADER ?= /tmp/opencode/empero-ai_Qwythos-9B-v2-Q3_K_S.gguf

.PHONY: all clean probe lmhead
all: lmhead probe

lmhead: $(BUILD)/lmhead_test
	$(BUILD)/lmhead_test

probe: $(BUILD)/q6k_head_probe
	$(BUILD)/q6k_head_probe $(HEADER)

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/lmhead_test: lmhead_test.cpp $(SRC) $(ROOT)/src/lmhead/lmhead_avx2.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $(INC) lmhead_test.cpp $(ROOT)/src/lmhead/lmhead_avx2.cpp -o $@

$(BUILD)/q6k_head_probe: q6k_head_probe.cpp $(SRC) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(INC) q6k_head_probe.cpp $(SRC) -o $@

clean:
	rm -f $(BUILD)/lmhead_test $(BUILD)/q6k_head_probe
