CXX ?= g++

# Auto-detect CUDA installation: CUDA_PATH -> CUDA_HOME -> `which nvcc` -> /usr/local/cuda -> /opt/cuda (Arch)
ifndef CUDA_PATH
  ifdef CUDA_HOME
    CUDA_PATH := $(CUDA_HOME)
  else
    NVCC_BIN := $(shell command -v nvcc 2>/dev/null)
    ifneq ($(NVCC_BIN),)
      CUDA_PATH := $(patsubst %/,%,$(dir $(patsubst %/,%,$(dir $(NVCC_BIN)))))
    else ifneq ($(wildcard /usr/local/cuda/include/cuda.h),)
      CUDA_PATH := /usr/local/cuda
    else ifneq ($(wildcard /opt/cuda/include/cuda.h),)
      CUDA_PATH := /opt/cuda
    else
      CUDA_PATH := /usr/local/cuda
    endif
  endif
endif

CXXFLAGS += -O3 -std=c++17 -Wall -Wextra -pthread
DEPFLAGS := -MMD -MP
GCRYPT_CFLAGS := $(shell pkg-config --cflags libgcrypt 2>/dev/null || libgcrypt-config --cflags 2>/dev/null)
GCRYPT_LIBS   := $(shell pkg-config --libs libgcrypt 2>/dev/null || libgcrypt-config --libs 2>/dev/null || echo -lgcrypt)

CUDA_INC := -I$(CUDA_PATH)/include
# Include stubs at link-time for -lcuda (e.g. Docker devel containers / systems without unversioned libcuda.so),
# and set rpath ONLY to lib64 (never stubs!) so runtime loads libnvrtc.so and the real NVIDIA driver libcuda.so.1.
CUDA_LIBS := -L$(CUDA_PATH)/lib64 -L$(CUDA_PATH)/lib -L$(CUDA_PATH)/lib64/stubs -L$(CUDA_PATH)/lib/stubs \
             -Wl,-rpath,$(CUDA_PATH)/lib64 -lnvrtc -lcuda

CORE_SRCS := fast_25519.cpp gpg_helper.cpp sha1_precomp.cpp pattern_compiler.cpp
GPU_SRCS  := key_test.cpp main.cpp
ALL_OBJS  := $(CORE_SRCS:.cpp=.o) $(GPU_SRCS:.cpp=.o)
DEPS      := $(ALL_OBJS:.o=.d) tests/test_all.d

TARGET := gpg-fingerprint-filter-gpu

.PHONY: all clean test

all: $(TARGET)

$(CORE_SRCS:.cpp=.o): %.o: %.cpp
	$(CXX) -c -o $@ $(CXXFLAGS) $(DEPFLAGS) $(GCRYPT_CFLAGS) $<

$(GPU_SRCS:.cpp=.o): %.o: %.cpp
	$(CXX) -c -o $@ $(CXXFLAGS) $(DEPFLAGS) $(GCRYPT_CFLAGS) $(CUDA_INC) $<

$(TARGET): $(ALL_OBJS)
	$(CXX) -o $@ $(CXXFLAGS) $(LDFLAGS) $(ALL_OBJS) $(GCRYPT_LIBS) $(CUDA_LIBS)

# Pure CPU test suite (no NVIDIA GPU or CUDA Toolkit required!)
tests/test_all: tests/test_all.cpp $(CORE_SRCS:.cpp=.o)
	$(CXX) -o $@ $(CXXFLAGS) $(DEPFLAGS) $(LDFLAGS) $(GCRYPT_CFLAGS) tests/test_all.cpp $(CORE_SRCS:.cpp=.o) $(GCRYPT_LIBS)

test: tests/test_all
	CXX="$(CXX)" ./tests/test_all

clean:
	-rm -f $(ALL_OBJS) $(DEPS) $(TARGET) tests/test_all

-include $(DEPS)
