CXX ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall
ROOT := ../..
INC := -I$(ROOT)/src/model -I$(ROOT)/src/tokenizer -I$(ROOT)/src/forward -I$(ROOT)/src/engine
SRC := $(ROOT)/src/model/gguf.cpp $(ROOT)/src/model/model_config.cpp \
       $(ROOT)/src/model/gguf_arena.cpp $(ROOT)/src/model/xmoe.cpp $(ROOT)/src/model/mem_wipe.cpp \
       $(ROOT)/src/model/expert_io_pool.cpp $(ROOT)/src/model/expert_cache.cpp \
       $(ROOT)/src/tokenizer/bpe_tokenizer.cpp \
       $(ROOT)/src/forward/math_ops.cpp $(ROOT)/src/forward/qwen35_forward.cpp \
       $(ROOT)/src/forward/d3d12_backend.cpp $(ROOT)/src/engine/engine_bridge.cpp \
       $(ROOT)/src/lmhead/lmhead_avx2.cpp \
       $(ROOT)/src/sampler/constrained_sampler.cpp $(ROOT)/src/sampler/json_grammar.cpp
BUILD := /tmp/xllm-tests

.PHONY: all clean
all:
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(INC) $(SRC) test_bridge.cpp -o $(BUILD)/test_bridge
	$(BUILD)/test_bridge
	$(CXX) $(CXXFLAGS) $(INC) $(SRC) test_prefix_state.cpp -o $(BUILD)/test_prefix_state
	$(BUILD)/test_prefix_state

clean:
	rm -f $(BUILD)/test_bridge $(BUILD)/test_prefix_state
