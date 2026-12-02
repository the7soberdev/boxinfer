CXX ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall
ROOT := ../..
INC := -I$(ROOT)/src/model -I$(ROOT)/src/tokenizer -I$(ROOT)/src/forward
GGUF_SRC := $(ROOT)/src/model/gguf.cpp $(ROOT)/src/model/model_config.cpp $(ROOT)/src/model/gguf_arena.cpp $(ROOT)/src/model/xmoe.cpp $(ROOT)/src/model/mem_wipe.cpp $(ROOT)/src/model/expert_io_pool.cpp $(ROOT)/src/model/expert_cache.cpp
FWD_SRC := $(GGUF_SRC) $(ROOT)/src/forward/math_ops.cpp $(ROOT)/src/forward/qwen35_forward.cpp
HEADER ?= ../../assets/Q3KS_head.bin
BUILD := /tmp/xllm-tests

.PHONY: all clean
all:
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(INC) $(GGUF_SRC) test_gguf.cpp -o $(BUILD)/test_gguf
	$(CXX) $(CXXFLAGS) $(INC) $(GGUF_SRC) $(ROOT)/src/tokenizer/bpe_tokenizer.cpp test_tokenizer.cpp -o $(BUILD)/test_tokenizer
	$(CXX) $(CXXFLAGS) $(INC) $(FWD_SRC) test_forward.cpp -o $(BUILD)/test_forward
	$(CXX) $(CXXFLAGS) -pthread $(INC) $(GGUF_SRC) test_xmoe_loader.cpp -o $(BUILD)/test_xmoe_loader
	$(CXX) $(CXXFLAGS) -pthread $(INC) $(FWD_SRC) $(ROOT)/src/lmhead/lmhead_avx2.cpp test_qwen35moe_math.cpp -o $(BUILD)/test_qwen35moe_math
	$(BUILD)/test_gguf $(HEADER)
	$(BUILD)/test_tokenizer $(HEADER)
	$(BUILD)/test_forward
	$(BUILD)/test_xmoe_loader
	$(BUILD)/test_qwen35moe_math

clean:
	rm -rf $(BUILD)
