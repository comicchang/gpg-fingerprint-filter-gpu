CXX ?= g++

# ---- Backend auto-detection --------------------------------------------------------------
# Darwin defaults to the native Apple Metal runner; BACKEND=cuda forces the CUDA/NVRTC build.
# Linux (and every other OS) always builds the CUDA/NVRTC runner.
UNAME_S := $(shell uname -s)
BACKEND ?= auto

ifeq ($(UNAME_S),Darwin)
  ifeq ($(BACKEND),cuda)
    GPU_BACKEND := cuda
  else
    GPU_BACKEND := metal
  endif
else
  GPU_BACKEND := cuda
endif

CXXFLAGS += -O3 -std=c++17 -Wall -Wextra -pthread
DEPFLAGS := -MMD -MP
GCRYPT_CFLAGS := $(shell pkg-config --cflags libgcrypt 2>/dev/null || libgcrypt-config --cflags 2>/dev/null)
GCRYPT_LIBS   := $(shell pkg-config --libs libgcrypt 2>/dev/null || libgcrypt-config --libs 2>/dev/null || echo -lgcrypt)

CORE_SRCS := fast_25519.cpp gpg_helper.cpp sha1_precomp.cpp pattern_compiler.cpp
CORE_OBJS := $(CORE_SRCS:.cpp=.o)
GPU_SRCS  := main.cpp

ifeq ($(GPU_BACKEND),metal)
  GPU_OBJS    := main.o metal_runner.o
  GPU_DEPS    := metal_runner.d
  GPU_LINK    := -framework Foundation -framework Metal
  GPU_COMPILE := $(GCRYPT_CFLAGS)
else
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

  CUDA_INC := -I$(CUDA_PATH)/include
  # Include stubs at link-time for -lcuda (e.g. Docker devel containers / systems without unversioned libcuda.so),
  # and set rpath ONLY to lib64 (never stubs!) so runtime loads libnvrtc.so and the real NVIDIA driver libcuda.so.1.
  CUDA_LIBS := -L$(CUDA_PATH)/lib64 -L$(CUDA_PATH)/lib -L$(CUDA_PATH)/lib64/stubs -L$(CUDA_PATH)/lib/stubs \
               -Wl,-rpath,$(CUDA_PATH)/lib64 -lnvrtc -lcuda
  GPU_OBJS    := main.o key_test.o
  GPU_DEPS    := key_test.d
  GPU_LINK    := $(CUDA_LIBS)
  GPU_COMPILE := $(GCRYPT_CFLAGS) $(CUDA_INC)
endif

ALL_OBJS := $(CORE_OBJS) $(GPU_OBJS)
DEPS     := $(ALL_OBJS:.o=.d) tests/test_all.d

TARGET := gpg-fingerprint-filter-gpu

.PHONY: all clean test
.PHONY: backend

.DEFAULT_GOAL := all

all: $(TARGET)

backend:
	@echo $(GPU_BACKEND)

$(info [build] GPU backend: $(GPU_BACKEND))

$(CORE_OBJS): %.o: %.cpp
	$(CXX) -c -o $@ $(CXXFLAGS) $(DEPFLAGS) $(GCRYPT_CFLAGS) $<

main.o: main.cpp
	$(CXX) -c -o $@ $(CXXFLAGS) $(DEPFLAGS) $(GPU_COMPILE) $<

ifeq ($(GPU_BACKEND),metal)
# Objective-C++ needs ARC for the Metal/Foundation handles.
metal_runner.o: metal_runner.mm
	$(CXX) -c -o $@ $(CXXFLAGS) $(DEPFLAGS) $(GCRYPT_CFLAGS) -fobjc-arc $<
else
key_test.o: key_test.cpp
	$(CXX) -c -o $@ $(CXXFLAGS) $(DEPFLAGS) $(GPU_COMPILE) $<
endif

$(TARGET): $(ALL_OBJS)
	$(CXX) -o $@ $(CXXFLAGS) $(LDFLAGS) $(ALL_OBJS) $(GCRYPT_LIBS) $(GPU_LINK)

# Pure CPU test suite (no GPU or vendor toolkit required; runs on macOS and Linux!)
tests/test_all: tests/test_all.cpp $(CORE_OBJS)
	$(CXX) -o $@ $(CXXFLAGS) $(DEPFLAGS) $(LDFLAGS) $(GCRYPT_CFLAGS) tests/test_all.cpp $(CORE_OBJS) $(GCRYPT_LIBS)

test: tests/test_all
	CXX="$(CXX)" ./tests/test_all

clean:
	-rm -f $(ALL_OBJS) $(DEPS) $(TARGET) tests/test_all

-include $(DEPS)