CXX ?= c++

# ---------------------------------------------------------------------------------------------
# Backend discovery. The host binary links only libgcrypt, pthread (and libdl) and embeds the
# portable `cpu` backend; every GPU backend is an independently built shared module:
#   backends/libgpg_backend_<name>.dylib (macOS) / .so (Linux)
# Modules are built only for SDKs detected here. Override the set with
#   make BACKEND=auto|all|cpu|opencl|metal|cuda|hip|vulkan
# and promote the modules into the executable with
#   make STATIC_BACKENDS=1
# ---------------------------------------------------------------------------------------------
UNAME_S := $(shell uname -s)
BACKEND ?= auto
STATIC_BACKENDS ?=

# CUDA toolkit discovery: CUDA_PATH -> CUDA_HOME -> `which nvcc` -> /usr/local/cuda -> /opt/cuda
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

DETECT_METAL :=
DETECT_OPENCL :=
DETECT_CUDA :=
DETECT_HIP :=
DETECT_VULKAN :=
ifeq ($(UNAME_S),Darwin)
  DETECT_METAL := 1
  ifneq ($(wildcard /System/Library/Frameworks/OpenCL.framework),)
    DETECT_OPENCL := 1
  endif
endif
ifeq ($(UNAME_S),Linux)
  ifneq ($(shell pkg-config --exists OpenCL 2>/dev/null && echo yes),)
    DETECT_OPENCL := 1
  else ifneq ($(wildcard /usr/include/CL/cl.h),)
    DETECT_OPENCL := 1
  endif
endif
ifneq ($(wildcard $(CUDA_PATH)/include/cuda.h),)
  DETECT_CUDA := 1
endif

# HIP/ROCm discovery: ROCM_PATH -> HIP_PATH -> `hipconfig -R` -> /opt/rocm (Linux only)
ifndef ROCM_PATH
  ifdef HIP_PATH
    ROCM_PATH := $(patsubst %/,%,$(strip $(HIP_PATH)))
  else
    ROCM_PATH := $(patsubst %/,%,$(strip $(shell hipconfig -R 2>/dev/null || echo /opt/rocm)))
  endif
endif
ifneq ($(UNAME_S),Darwin)
  ifneq ($(wildcard $(ROCM_PATH)/include/hip/hip_runtime.h),)
    ifneq ($(wildcard $(ROCM_PATH)/include/hip/hiprtc.h),)
      DETECT_HIP := 1
    endif
  endif
endif

# Vulkan compute discovery: $VULKAN_SDK or pkg-config prefix, then Homebrew /usr/local, then /usr
VULKAN_PREFIX := $(patsubst %/,%,$(strip $(if $(VULKAN_SDK),$(VULKAN_SDK),$(shell pkg-config --variable=prefix vulkan 2>/dev/null))))
ifeq ($(VULKAN_PREFIX),)
  VULKAN_PREFIX := $(patsubst %/include/vulkan/vulkan.h,%,$(firstword $(wildcard /opt/homebrew/include/vulkan/vulkan.h /usr/local/include/vulkan/vulkan.h)))
endif
VULKAN_INC :=
VULKAN_LIB :=
VULKAN_FOUND :=
ifneq ($(VULKAN_PREFIX),)
  VULKAN_INC := -I$(VULKAN_PREFIX)/include
  VULKAN_LIB := -L$(VULKAN_PREFIX)/lib -Wl,-rpath,$(VULKAN_PREFIX)/lib -lvulkan
  VULKAN_FOUND := 1
else ifneq ($(wildcard /usr/include/vulkan/vulkan.h),)
  VULKAN_LIB := -lvulkan
  VULKAN_FOUND := 1
endif
ifneq ($(VULKAN_FOUND),)
  DETECT_VULKAN := 1
endif

# Optional in-process GLSL compiler; without it vulkan_runner falls back to glslangValidator.
SHADERC_CFLAGS :=
SHADERC_LIBS :=
SHADERC_DEFINE :=
ifneq ($(VULKAN_FOUND),)
  ifneq ($(shell pkg-config --exists shaderc 2>/dev/null && echo yes),)
    SHADERC_CFLAGS := $(shell pkg-config --cflags shaderc)
    SHADERC_LIBS := $(shell pkg-config --libs shaderc)
    SHADERC_DEFINE := -DGPG_FILTER_HAVE_SHADERC=1
  else ifneq ($(wildcard /opt/homebrew/include/shaderc/shaderc.hpp),)
    SHADERC_CFLAGS := -I/opt/homebrew/include
    SHADERC_LIBS := -L/opt/homebrew/lib -Wl,-rpath,/opt/homebrew/lib -lshaderc_shared
    SHADERC_DEFINE := -DGPG_FILTER_HAVE_SHADERC=1
  else ifneq ($(wildcard /usr/include/shaderc/shaderc.hpp)$(wildcard /usr/local/include/shaderc/shaderc.hpp),)
    SHADERC_LIBS := -lshaderc_shared
    SHADERC_DEFINE := -DGPG_FILTER_HAVE_SHADERC=1
  endif
endif

ENABLE_METAL := $(DETECT_METAL)
ENABLE_OPENCL := $(DETECT_OPENCL)
ENABLE_CUDA := $(DETECT_CUDA)
ENABLE_HIP := $(DETECT_HIP)
ENABLE_VULKAN := $(DETECT_VULKAN)
ENABLE_CPU := 1

ifeq ($(BACKEND),auto)
  # keep detection
else ifeq ($(BACKEND),all)
  ENABLE_METAL := 1
  ENABLE_OPENCL := 1
  ENABLE_CUDA := 1
  ENABLE_HIP := 1
  ENABLE_VULKAN := 1
else ifeq ($(BACKEND),cpu)
  ENABLE_METAL :=
  ENABLE_OPENCL :=
  ENABLE_CUDA :=
  ENABLE_HIP :=
  ENABLE_VULKAN :=
else ifeq ($(BACKEND),metal)
  ENABLE_METAL := 1
  ENABLE_OPENCL :=
  ENABLE_CUDA :=
  ENABLE_HIP :=
  ENABLE_VULKAN :=
else ifeq ($(BACKEND),opencl)
  ENABLE_METAL :=
  ENABLE_OPENCL := 1
  ENABLE_CUDA :=
  ENABLE_HIP :=
  ENABLE_VULKAN :=
else ifeq ($(BACKEND),cuda)
  ENABLE_METAL :=
  ENABLE_OPENCL :=
  ENABLE_CUDA := 1
  ENABLE_HIP :=
  ENABLE_VULKAN :=
else ifeq ($(BACKEND),hip)
  ENABLE_METAL :=
  ENABLE_OPENCL :=
  ENABLE_CUDA :=
  ENABLE_HIP := 1
  ENABLE_VULKAN :=
else ifeq ($(BACKEND),rocm)
  ENABLE_METAL :=
  ENABLE_OPENCL :=
  ENABLE_CUDA :=
  ENABLE_HIP := 1
  ENABLE_VULKAN :=
else ifeq ($(BACKEND),vulkan)
  ENABLE_METAL :=
  ENABLE_OPENCL :=
  ENABLE_CUDA :=
  ENABLE_HIP :=
  ENABLE_VULKAN := 1
else
  $(error BACKEND must be one of: auto, all, cpu, opencl, metal, cuda, hip, vulkan)
endif

ifeq ($(ENABLE_METAL),1)
  ifneq ($(UNAME_S),Darwin)
    $(error Metal backend requires macOS (BACKEND=metal on $(UNAME_S)))
  endif
endif
ifeq ($(ENABLE_CUDA),1)
  ifeq ($(wildcard $(CUDA_PATH)/include/cuda.h),)
    $(error CUDA headers not found under $(CUDA_PATH)/include (set CUDA_PATH or use BACKEND=cpu/opencl/metal/hip/vulkan))
  endif
endif
ifeq ($(ENABLE_HIP),1)
  ifeq ($(UNAME_S),Darwin)
    $(error HIP backend requires Linux + ROCm (BACKEND=hip on $(UNAME_S)))
  endif
  ifeq ($(wildcard $(ROCM_PATH)/include/hip/hip_runtime.h),)
    $(error HIP headers not found under $(ROCM_PATH)/include (set ROCM_PATH or use BACKEND=cpu))
  endif
  ifeq ($(wildcard $(ROCM_PATH)/include/hip/hiprtc.h),)
    $(error hiprtc headers not found under $(ROCM_PATH)/include/hip (set ROCM_PATH or use BACKEND=cpu))
  endif
endif
ifeq ($(ENABLE_VULKAN),1)
  ifeq ($(VULKAN_FOUND),)
    $(error Vulkan headers/library not found (set VULKAN_SDK, install vulkan-loader + vulkan-headers, or use BACKEND without vulkan))
  endif
endif

# ---------------------------------------------------------------------------------------------
# Toolchain & source layout (src/core + src/backends -> build/obj)
# ---------------------------------------------------------------------------------------------
CXXFLAGS += -O3 -std=c++17 -Wall -Wextra -pthread
DEPFLAGS := -MMD -MP
INC_FLAGS := -Isrc/core -Isrc/backends
GCRYPT_CFLAGS := $(shell pkg-config --cflags libgcrypt 2>/dev/null || libgcrypt-config --cflags 2>/dev/null)
GCRYPT_LIBS   := $(shell pkg-config --libs libgcrypt 2>/dev/null || libgcrypt-config --libs 2>/dev/null || echo -lgcrypt)
DL_LIBS := $(if $(filter Linux,$(UNAME_S)),-ldl)

OBJ_DIR := build/obj
CORE_SRCS := src/core/fast_25519.cpp \
             src/core/gpg_helper.cpp \
             src/core/sha1_precomp.cpp \
             src/core/pattern_compiler.cpp \
             src/backends/gpu_runner.cpp
CORE_OBJS := $(patsubst %.cpp,$(OBJ_DIR)/%.o,$(CORE_SRCS))
PIC_CORE_OBJS := $(patsubst %.cpp,$(OBJ_DIR)/%.pic.o,$(CORE_SRCS))

TARGET := gpg-fingerprint-filter-gpu
PLUGIN_DIR := backends
PLUGIN_EXT := $(if $(filter Darwin,$(UNAME_S)),.dylib,.so)
PLUGIN_DEFINES := -DGPG_FILTER_PLUGIN=1

APP_DEFINES := -DENABLE_CPU=1
MAIN_OBJS := $(OBJ_DIR)/src/main.o $(OBJ_DIR)/src/backends/cpu_runner.o
STATIC_LINK :=

ifeq ($(STATIC_BACKENDS),1)
  ifeq ($(ENABLE_METAL),1)
    APP_DEFINES += -DENABLE_METAL=1
    MAIN_OBJS += $(OBJ_DIR)/src/backends/metal_runner.o
    STATIC_LINK += -framework Foundation -framework Metal
  endif
  ifeq ($(ENABLE_OPENCL),1)
    APP_DEFINES += -DENABLE_OPENCL=1
    MAIN_OBJS += $(OBJ_DIR)/src/backends/opencl_runner.o
    ifeq ($(UNAME_S),Darwin)
      STATIC_LINK += -framework OpenCL
    else
      STATIC_LINK += $(shell pkg-config --libs OpenCL 2>/dev/null || echo -lOpenCL)
    endif
  endif
  ifeq ($(ENABLE_CUDA),1)
    APP_DEFINES += -DENABLE_CUDA=1
    MAIN_OBJS += $(OBJ_DIR)/src/backends/cuda_runner.o
    STATIC_LINK += -L$(CUDA_PATH)/lib64 -L$(CUDA_PATH)/lib -L$(CUDA_PATH)/lib64/stubs -L$(CUDA_PATH)/lib/stubs \
                   -Wl,-rpath,$(CUDA_PATH)/lib64 -lnvrtc -lcuda
  endif
  ifeq ($(ENABLE_HIP),1)
    APP_DEFINES += -DENABLE_HIP=1
    MAIN_OBJS += $(OBJ_DIR)/src/backends/hip_runner.o
    STATIC_LINK += -L$(ROCM_PATH)/lib -Wl,-rpath,$(ROCM_PATH)/lib -lamdhip64 -lhiprtc
  endif
  ifeq ($(ENABLE_VULKAN),1)
    APP_DEFINES += -DENABLE_VULKAN=1
    MAIN_OBJS += $(OBJ_DIR)/src/backends/vulkan_runner.o
    STATIC_LINK += $(VULKAN_LIB) $(SHADERC_LIBS)
  endif
endif

METAL_PLUGIN    := $(PLUGIN_DIR)/libgpg_backend_metal$(PLUGIN_EXT)
OPENCL_PLUGIN   := $(PLUGIN_DIR)/libgpg_backend_opencl$(PLUGIN_EXT)
CUDA_PLUGIN     := $(PLUGIN_DIR)/libgpg_backend_cuda$(PLUGIN_EXT)
HIP_PLUGIN      := $(PLUGIN_DIR)/libgpg_backend_hip$(PLUGIN_EXT)
VULKAN_PLUGIN   := $(PLUGIN_DIR)/libgpg_backend_vulkan$(PLUGIN_EXT)
PLUGIN_TARGETS := $(if $(ENABLE_METAL),$(METAL_PLUGIN)) \
                  $(if $(ENABLE_CUDA),$(CUDA_PLUGIN)) \
                  $(if $(ENABLE_HIP),$(HIP_PLUGIN)) \
                  $(if $(ENABLE_OPENCL),$(OPENCL_PLUGIN)) \
                  $(if $(ENABLE_VULKAN),$(VULKAN_PLUGIN))
ifeq ($(STATIC_BACKENDS),1)
  PLUGIN_TARGETS :=
endif

ALL_OBJS := $(CORE_OBJS) $(MAIN_OBJS)
DEPS     := $(wildcard $(OBJ_DIR)/src/*.d $(OBJ_DIR)/src/core/*.d $(OBJ_DIR)/src/backends/*.d)

TEST_BIN  := build/test_all
TEST_SRCS := tests/test_all.cpp $(CORE_SRCS) src/backends/cpu_runner.cpp
ALL_HDRS  := $(wildcard src/core/*.hpp src/backends/*.hpp)

.PHONY: all clean test check redbook-check backend info help hip-mock vulkan-mock ablation-mock plugins lianghao
.DEFAULT_GOAL := all

all: $(TARGET) $(PLUGIN_TARGETS)

plugins: $(PLUGIN_TARGETS)

lianghao:
	@printf '\033[1;36m  [gpg-vanity]\033[0m  算力不够，玄学来凑——显卡风扇转得像直升机，只为给公钥凑个顺眼尾号。\n'

help:
	@echo "gpg-fingerprint-filter-gpu"
	@echo ""
	@echo "Targets:"
	@echo "  make                 build $(TARGET) (thin host + built-in cpu) + detected plugin modules"
	@echo "  make plugins         build only the hot-loadable backends/libgpg_backend_* modules"
	@echo "  make test            build and run the pure-CPU test suite"
	@echo "  make check           run test + hip-mock + vulkan-mock"
	@echo "  make hip-mock        compile+link the HIP backend against mock hip headers (-Werror)"
	@echo "  make vulkan-mock     compile+link the Vulkan backend against mock Vulkan headers (-Werror)"
	@echo "  make info            show detected backends, paths and flags"
	@echo "  make backend         print the enabled backends"
	@echo "  make clean           remove build/, backends/, and generated binaries"
	@echo ""
	@echo "Backend selection (BACKEND=...):"
	@echo "  auto (default)       enable every detected backend"
	@echo "  all                  force-enable cuda + metal + opencl + hip + vulkan (fails if an SDK is missing)"
	@echo "  metal|cuda|opencl|hip|vulkan   that GPU backend's module only (cpu is always built in)"
	@echo "  cpu                  thin host with the built-in CPU backend only"
	@echo ""
	@echo "Runtime: --backend auto|cuda|metal|opencl|hip|vulkan|vk|cpu  (hip == rocm; see --device-info)"
	@echo "Single-binary build: make STATIC_BACKENDS=1  (links the modules into the host)"

info:
	@echo "Configuration"
	@echo "  OS              : $(UNAME_S)"
	@echo "  CXX             : $(CXX)"
	@echo "  BACKEND         : $(BACKEND)"
	@echo "  STATIC_BACKENDS : $(if $(STATIC_BACKENDS),yes (modules linked into $(TARGET)),no (dlopen plugin modules))"
	@echo "  ENABLE_METAL    : $(if $(ENABLE_METAL),yes,no)"
	@echo "  ENABLE_OPENCL   : $(if $(ENABLE_OPENCL),yes,no)"
	@echo "  ENABLE_CUDA     : $(if $(ENABLE_CUDA),yes,no)  (CUDA_PATH=$(CUDA_PATH))"
	@echo "  ENABLE_HIP      : $(if $(ENABLE_HIP),yes,no)  (ROCM_PATH=$(ROCM_PATH))"
	@echo "  ENABLE_VULKAN   : $(if $(ENABLE_VULKAN),yes,no)  (VULKAN_SDK=$(VULKAN_PREFIX))"
	@echo "  ENABLE_CPU      : yes"
	@echo "  shaderc         : $(if $(SHADERC_DEFINE),yes,no (glslangValidator fallback at run time))"
	@echo "  C++ defines     : $(APP_DEFINES)"
	@echo "  libgcrypt flags : $(GCRYPT_CFLAGS) | $(GCRYPT_LIBS)"
	@echo "  link flags      : $(STATIC_LINK)"
	@echo "  target          : $(TARGET)"
	@echo "  plugin targets  : $(PLUGIN_TARGETS)"

backend:
	@echo "$(if $(ENABLE_METAL),metal )$(if $(ENABLE_CUDA),cuda )$(if $(ENABLE_HIP),hip )$(if $(ENABLE_OPENCL),opencl )$(if $(ENABLE_VULKAN),vulkan )cpu"

$(info [build] BACKEND=$(BACKEND) backends: $(if $(ENABLE_METAL),metal )$(if $(ENABLE_CUDA),cuda )$(if $(ENABLE_HIP),hip )$(if $(ENABLE_OPENCL),opencl )$(if $(ENABLE_VULKAN),vulkan )cpu$(if $(PLUGIN_TARGETS),  [plugins: $(notdir $(PLUGIN_TARGETS))],  [static]))

# ---- Host objects ---------------------------------------------------------------------------
$(CORE_OBJS) $(OBJ_DIR)/src/main.o $(OBJ_DIR)/src/backends/cpu_runner.o: $(OBJ_DIR)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) -c -o $@ $(CXXFLAGS) $(INC_FLAGS) $(APP_DEFINES) $(DEPFLAGS) $(GCRYPT_CFLAGS) $<

$(OBJ_DIR)/src/backends/cuda_runner.o: src/backends/cuda_runner.cpp
	@mkdir -p $(dir $@)
	$(CXX) -c -o $@ $(CXXFLAGS) $(INC_FLAGS) $(APP_DEFINES) $(DEPFLAGS) $(GCRYPT_CFLAGS) -I$(CUDA_PATH)/include $<

$(OBJ_DIR)/src/backends/metal_runner.o: src/backends/metal_runner.mm
	@mkdir -p $(dir $@)
	$(CXX) -c -o $@ $(CXXFLAGS) $(INC_FLAGS) $(APP_DEFINES) $(DEPFLAGS) $(GCRYPT_CFLAGS) -fobjc-arc $<

$(OBJ_DIR)/src/backends/opencl_runner.o: src/backends/opencl_runner.cpp
	@mkdir -p $(dir $@)
	$(CXX) -c -o $@ $(CXXFLAGS) $(INC_FLAGS) $(APP_DEFINES) $(DEPFLAGS) $(GCRYPT_CFLAGS) \
		-Wno-deprecated-declarations $<

$(OBJ_DIR)/src/backends/hip_runner.o: src/backends/hip_runner.cpp
	@mkdir -p $(dir $@)
	$(CXX) -c -o $@ $(CXXFLAGS) $(INC_FLAGS) $(APP_DEFINES) $(DEPFLAGS) $(GCRYPT_CFLAGS) -I$(ROCM_PATH)/include $<

$(OBJ_DIR)/src/backends/vulkan_runner.o: src/backends/vulkan_runner.cpp
	@mkdir -p $(dir $@)
	$(CXX) -c -o $@ $(CXXFLAGS) $(INC_FLAGS) $(APP_DEFINES) $(DEPFLAGS) $(GCRYPT_CFLAGS) $(VULKAN_INC) $(SHADERC_CFLAGS) $(SHADERC_DEFINE) $<

$(TARGET): $(ALL_OBJS)
	$(CXX) -o $@ $(CXXFLAGS) $(LDFLAGS) $(ALL_OBJS) $(GCRYPT_LIBS) $(STATIC_LINK) $(DL_LIBS)

# ---- Plugin modules -------------------------------------------------------------------------
$(OBJ_DIR)/src/core/%.pic.o: src/core/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) -c -o $@ $(CXXFLAGS) $(INC_FLAGS) -fPIC $(PLUGIN_DEFINES) $(DEPFLAGS) $(GCRYPT_CFLAGS) $<

$(OBJ_DIR)/src/backends/gpu_runner.pic.o: src/backends/gpu_runner.cpp
	@mkdir -p $(dir $@)
	$(CXX) -c -o $@ $(CXXFLAGS) $(INC_FLAGS) -fPIC $(PLUGIN_DEFINES) -DGPG_FILTER_NO_REGISTRY=1 $(DEPFLAGS) $(GCRYPT_CFLAGS) $<

$(OBJ_DIR)/src/backends/metal_runner.plugin.o: src/backends/metal_runner.mm
	@mkdir -p $(dir $@)
	$(CXX) -c -o $@ $(CXXFLAGS) $(INC_FLAGS) -fPIC $(PLUGIN_DEFINES) $(DEPFLAGS) $(GCRYPT_CFLAGS) -fobjc-arc $<

$(OBJ_DIR)/src/backends/opencl_runner.plugin.o: src/backends/opencl_runner.cpp
	@mkdir -p $(dir $@)
	$(CXX) -c -o $@ $(CXXFLAGS) $(INC_FLAGS) -fPIC $(PLUGIN_DEFINES) $(DEPFLAGS) $(GCRYPT_CFLAGS) \
		-Wno-deprecated-declarations $<

$(OBJ_DIR)/src/backends/cuda_runner.plugin.o: src/backends/cuda_runner.cpp
	@mkdir -p $(dir $@)
	$(CXX) -c -o $@ $(CXXFLAGS) $(INC_FLAGS) -fPIC $(PLUGIN_DEFINES) $(DEPFLAGS) $(GCRYPT_CFLAGS) -I$(CUDA_PATH)/include $<

$(OBJ_DIR)/src/backends/hip_runner.plugin.o: src/backends/hip_runner.cpp
	@mkdir -p $(dir $@)
	$(CXX) -c -o $@ $(CXXFLAGS) $(INC_FLAGS) -fPIC $(PLUGIN_DEFINES) $(DEPFLAGS) $(GCRYPT_CFLAGS) -I$(ROCM_PATH)/include $<

$(OBJ_DIR)/src/backends/vulkan_runner.plugin.o: src/backends/vulkan_runner.cpp
	@mkdir -p $(dir $@)
	$(CXX) -c -o $@ $(CXXFLAGS) $(INC_FLAGS) -fPIC $(PLUGIN_DEFINES) $(DEPFLAGS) $(GCRYPT_CFLAGS) $(VULKAN_INC) $(SHADERC_CFLAGS) $(SHADERC_DEFINE) $<

$(PLUGIN_DIR):
	mkdir -p $@

$(METAL_PLUGIN): $(OBJ_DIR)/src/backends/metal_runner.plugin.o $(PIC_CORE_OBJS) | $(PLUGIN_DIR)
	$(CXX) -shared -o $@ $(CXXFLAGS) $(LDFLAGS) $< $(PIC_CORE_OBJS) \
		$(GCRYPT_LIBS) -framework Foundation -framework Metal

$(OPENCL_PLUGIN): $(OBJ_DIR)/src/backends/opencl_runner.plugin.o $(PIC_CORE_OBJS) | $(PLUGIN_DIR)
	$(CXX) -shared -o $@ $(CXXFLAGS) $(LDFLAGS) $< $(PIC_CORE_OBJS) \
		$(GCRYPT_LIBS) $(if $(filter Darwin,$(UNAME_S)),-framework OpenCL)

$(CUDA_PLUGIN): $(OBJ_DIR)/src/backends/cuda_runner.plugin.o $(PIC_CORE_OBJS) | $(PLUGIN_DIR)
	$(CXX) -shared -o $@ $(CXXFLAGS) $(LDFLAGS) $< $(PIC_CORE_OBJS) $(GCRYPT_LIBS) \
		-L$(CUDA_PATH)/lib64 -L$(CUDA_PATH)/lib -L$(CUDA_PATH)/lib64/stubs -L$(CUDA_PATH)/lib/stubs \
		-Wl,-rpath,$(CUDA_PATH)/lib64 -lnvrtc -lcuda

$(HIP_PLUGIN): $(OBJ_DIR)/src/backends/hip_runner.plugin.o $(PIC_CORE_OBJS) | $(PLUGIN_DIR)
	$(CXX) -shared -o $@ $(CXXFLAGS) $(LDFLAGS) $< $(PIC_CORE_OBJS) $(GCRYPT_LIBS) \
		-L$(ROCM_PATH)/lib -Wl,-rpath,$(ROCM_PATH)/lib -lamdhip64 -lhiprtc

$(VULKAN_PLUGIN): $(OBJ_DIR)/src/backends/vulkan_runner.plugin.o $(PIC_CORE_OBJS) | $(PLUGIN_DIR)
	$(CXX) -shared -o $@ $(CXXFLAGS) $(LDFLAGS) $< $(PIC_CORE_OBJS) \
		$(GCRYPT_LIBS) $(VULKAN_LIB) $(SHADERC_LIBS)

# ---- Tests ----------------------------------------------------------------------------------
$(TEST_BIN): $(TEST_SRCS) $(ALL_HDRS) Makefile
	@mkdir -p $(dir $@)
	$(CXX) -o $@ $(CXXFLAGS) $(INC_FLAGS) -DENABLE_CPU=1 $(LDFLAGS) $(GCRYPT_CFLAGS) $(TEST_SRCS) $(GCRYPT_LIBS) $(DL_LIBS)

test: $(TEST_BIN)
	CXX="$(CXX)" ./$(TEST_BIN)

HIP_MOCK_DEFINES := -DENABLE_HIP=1 -DENABLE_CPU=1 -DENABLE_CUDA=0 -DENABLE_METAL=0 -DENABLE_OPENCL=0 -DENABLE_VULKAN=0
HIP_MOCK_BIN := build/hip_mock_check

hip-mock:
	@mkdir -p $(dir $(HIP_MOCK_BIN))
	$(CXX) -std=c++17 -O1 -Wall -Wextra -Werror -pthread $(INC_FLAGS) $(GCRYPT_CFLAGS) \
		-I tests/mock $(HIP_MOCK_DEFINES) \
		src/main.cpp src/backends/hip_runner.cpp src/backends/cpu_runner.cpp $(CORE_SRCS) \
		-o $(HIP_MOCK_BIN) $(GCRYPT_LIBS) $(DL_LIBS)
	@echo "hip-mock: compiled and linked hip_runner.cpp + main.cpp with mock hip headers"

VULKAN_MOCK_DEFINES := -DENABLE_VULKAN=1 -DENABLE_CPU=1 -DENABLE_CUDA=0 -DENABLE_METAL=0 -DENABLE_OPENCL=0 -DENABLE_HIP=0
VULKAN_MOCK_BIN := build/vulkan_mock_check

vulkan-mock:
	@mkdir -p $(dir $(VULKAN_MOCK_BIN))
	$(CXX) -std=c++17 -O1 -Wall -Wextra -Werror -pthread $(INC_FLAGS) $(GCRYPT_CFLAGS) \
		-I tests/mock $(VULKAN_MOCK_DEFINES) \
		src/main.cpp src/backends/vulkan_runner.cpp src/backends/cpu_runner.cpp $(CORE_SRCS) \
		-o $(VULKAN_MOCK_BIN) $(GCRYPT_LIBS) $(DL_LIBS)
	@echo "vulkan-mock: compiled and linked vulkan_runner.cpp + main.cpp with mock Vulkan headers"

ABLATION_MOCK_DEFINES := -DENABLE_CPU=1 -DGPG_PIPELINE_SLOTS=2 -DGPG_CUDA_USE_LOP3=0 \
                         -DGPG_CUDA_USE_FUNNEL=0 -DGPG_UNROLL_EXTRA_CHUNKS=0 -DGPG_EARLY_EXIT_MODE=3
ABLATION_MOCK_BIN := build/ablation_mock_check

ablation-mock:
	@mkdir -p $(dir $(ABLATION_MOCK_BIN))
	$(CXX) -std=c++17 -O1 -Wall -Wextra -Werror -pthread $(INC_FLAGS) $(GCRYPT_CFLAGS) \
		$(ABLATION_MOCK_DEFINES) \
		tests/test_all.cpp src/backends/cpu_runner.cpp $(CORE_SRCS) \
		-o $(ABLATION_MOCK_BIN) $(GCRYPT_LIBS) $(DL_LIBS)
	CXX="$(CXX)" ./$(ABLATION_MOCK_BIN) >/dev/null
	@echo "ablation-mock: compiled and passed test_all with non-default compile-time ablation macros"

redbook-check:
	./scripts/check-redbook.sh

check: test hip-mock vulkan-mock ablation-mock

clean:
	-rm -rf $(TARGET) $(PLUGIN_DIR) build tests/test_all tests/hip_mock_check tests/vulkan_mock_check

-include $(DEPS)
