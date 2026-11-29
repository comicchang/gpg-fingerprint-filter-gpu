// Minimal stand-in for <hip/hip_runtime.h>, used ONLY by `make hip-mock` / the CI
// header-less compile-link check of hip_runner.cpp + main.cpp on machines without ROCm.
// Every entry point is a static inline no-op, so the mock needs no driver library: the check
// proves the real translation units compile clean under -Wall -Wextra -Werror and link, it does
// not exercise any HIP behaviour.
#ifndef _OMP_MOCK_HIP_RUNTIME_H_
#define _OMP_MOCK_HIP_RUNTIME_H_

#include <cstddef>

#ifdef __cplusplus
extern "C" {
#endif

typedef int hipError_t;

enum { hipSuccess = 0 };

typedef void *hipStream_t;
typedef void *hipDeviceptr_t;
typedef struct ihipModule *hipModule_t;
typedef struct ihipFunction *hipFunction_t;

#define hipStreamNonBlocking 0x01u
#define hipHostMallocDefault 0x00u

typedef struct hipDeviceProp_t {
    char name[256];
    char gcnArchName[256];
    int multiProcessorCount;
    int warpSize;
} hipDeviceProp_t;

static inline hipError_t hipInit(unsigned int flags) {
    (void)flags;
    return hipSuccess;
}

static inline hipError_t hipGetDeviceCount(int *count) {
    (void)count;
    return hipSuccess;
}

static inline hipError_t hipGetDeviceProperties(hipDeviceProp_t *prop, int device) {
    (void)prop;
    (void)device;
    return hipSuccess;
}

static inline hipError_t hipSetDevice(int device) {
    (void)device;
    return hipSuccess;
}

static inline const char *hipGetErrorString(hipError_t err) {
    (void)err;
    return "mock hip error";
}

static inline hipError_t hipStreamCreateWithFlags(hipStream_t *stream, unsigned int flags) {
    (void)stream;
    (void)flags;
    return hipSuccess;
}

static inline hipError_t hipStreamSynchronize(hipStream_t stream) {
    (void)stream;
    return hipSuccess;
}

static inline hipError_t hipStreamDestroy(hipStream_t stream) {
    (void)stream;
    return hipSuccess;
}

static inline hipError_t hipMalloc(void **ptr, size_t size) {
    (void)ptr;
    (void)size;
    return hipSuccess;
}

static inline hipError_t hipMemset(void *dst, int value, size_t size) {
    (void)dst;
    (void)value;
    (void)size;
    return hipSuccess;
}

static inline hipError_t hipMemsetAsync(void *dst, int value, size_t size, hipStream_t stream) {
    (void)dst;
    (void)value;
    (void)size;
    (void)stream;
    return hipSuccess;
}

static inline hipError_t hipFree(void *ptr) {
    (void)ptr;
    return hipSuccess;
}

static inline hipError_t hipHostMalloc(void **ptr, size_t size, unsigned int flags) {
    (void)ptr;
    (void)size;
    (void)flags;
    return hipSuccess;
}

static inline hipError_t hipHostFree(void *ptr) {
    (void)ptr;
    return hipSuccess;
}

static inline hipError_t hipMemcpyDtoHAsync(void *dst, hipDeviceptr_t src, size_t size,
                                            hipStream_t stream) {
    (void)dst;
    (void)src;
    (void)size;
    (void)stream;
    return hipSuccess;
}

static inline hipError_t hipModuleLoadData(hipModule_t *module, const void *image) {
    (void)module;
    (void)image;
    return hipSuccess;
}

static inline hipError_t hipModuleGetFunction(hipFunction_t *func, hipModule_t module,
                                              const char *name) {
    (void)func;
    (void)module;
    (void)name;
    return hipSuccess;
}

static inline hipError_t hipModuleLaunchKernel(hipFunction_t func, unsigned int gridDimX,
                                               unsigned int gridDimY, unsigned int gridDimZ,
                                               unsigned int blockDimX, unsigned int blockDimY,
                                               unsigned int blockDimZ, unsigned int sharedMemBytes,
                                               hipStream_t stream, void **kernelParams,
                                               void **extra) {
    (void)func;
    (void)gridDimX;
    (void)gridDimY;
    (void)gridDimZ;
    (void)blockDimX;
    (void)blockDimY;
    (void)blockDimZ;
    (void)sharedMemBytes;
    (void)stream;
    (void)kernelParams;
    (void)extra;
    return hipSuccess;
}

static inline hipError_t hipModuleUnload(hipModule_t module) {
    (void)module;
    return hipSuccess;
}

#ifdef __cplusplus
}
#endif

#endif
