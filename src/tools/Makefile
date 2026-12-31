CXX      := g++
CXXFLAGS := -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra

ROOT_DIR   := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/../..)
LLAMA_DIR  ?= $(ROOT_DIR)/llama.cpp
GGML_INC   := $(LLAMA_DIR)/ggml/include
GGML_LIB   := $(LLAMA_DIR)/build/bin
BISPEC_DIR ?= $(ROOT_DIR)/src/bispec

INCLUDES := -I$(GGML_INC) -I$(BISPEC_DIR)
LDFLAGS  := -fopenmp -L$(GGML_LIB) -Wl,-rpath,$(GGML_LIB) -lggml -lggml-base $(BISPEC_DIR)/libbispec.a -luring -lpthread -lm

.PHONY: all clean

all: cabp_convert quantize_mtp_exps

cabp_convert: cabp_convert.cpp $(BISPEC_DIR)/cabp_format.h $(BISPEC_DIR)/bispec_engine.h $(BISPEC_DIR)/libbispec.a
	$(CXX) $(CXXFLAGS) $(INCLUDES) cabp_convert.cpp -o $@ $(LDFLAGS)

quantize_mtp_exps: quantize_mtp_exps.cpp
	$(CXX) $(CXXFLAGS) -I$(GGML_INC) quantize_mtp_exps.cpp -o $@ -fopenmp -L$(GGML_LIB) -Wl,-rpath,$(GGML_LIB) -lggml -lggml-base -lggml-cpu -lpthread -lm

clean:
	rm -f cabp_convert quantize_mtp_exps
