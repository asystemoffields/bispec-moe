CXX      := g++
CXXFLAGS := -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -fPIC
LDFLAGS  := -fopenmp -luring -lpthread -lm

LIB_SRCS := bispec_avx512.cpp bispec_cache.cpp bispec_engine.cpp
LIB_OBJS := $(LIB_SRCS:.cpp=.o)
HEADERS  := cabp_format.h bispec_avx512.h bispec_cache.h bispec_engine.h

.PHONY: all test clean

all: libbispec.a libbispec.so test_bispec_core

%.o: %.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -c $< -o $@

libbispec.a: $(LIB_OBJS)
	ar rcs $@ $^

libbispec.so: $(LIB_OBJS)
	$(CXX) -shared -o $@ $^ $(LDFLAGS)

test_bispec_core: test_bispec_core.o libbispec.a
	$(CXX) $(CXXFLAGS) test_bispec_core.o libbispec.a -o $@ $(LDFLAGS)

test: test_bispec_core
	OMP_NUM_THREADS=4 ./test_bispec_core

clean:
	rm -f $(LIB_OBJS) test_bispec_core.o libbispec.a libbispec.so test_bispec_core
