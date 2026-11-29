// Minimal stand-in for <hip/hiprtc.h>, used ONLY by `make hip-mock` / the CI header-less
// compile-link check of hip_runner.cpp on machines without ROCm (see hip/hip_runtime.h).
#ifndef _OMP_MOCK_HIPRTC_H_
#define _OMP_MOCK_HIPRTC_H_

#include <cstddef>

#ifdef __cplusplus
extern "C" {
#endif

typedef int hiprtcResult;

enum { HIPRTC_SUCCESS = 0 };

typedef struct ihiprtcProgram *hiprtcProgram;

static inline hiprtcResult hiprtcCreateProgram(hiprtcProgram *prog, const char *src,
                                               const char *name, int numHeaders,
                                               const char *const *headers,
                                               const char *const *includeNames) {
    (void)prog;
    (void)src;
    (void)name;
    (void)numHeaders;
    (void)headers;
    (void)includeNames;
    return HIPRTC_SUCCESS;
}

static inline hiprtcResult hiprtcDestroyProgram(hiprtcProgram *prog) {
    (void)prog;
    return HIPRTC_SUCCESS;
}

static inline hiprtcResult hiprtcCompileProgram(hiprtcProgram prog, int numOptions,
                                                const char *const *options) {
    (void)prog;
    (void)numOptions;
    (void)options;
    return HIPRTC_SUCCESS;
}

static inline hiprtcResult hiprtcGetProgramLogSize(hiprtcProgram prog, size_t *logSizeRet) {
    (void)prog;
    (void)logSizeRet;
    return HIPRTC_SUCCESS;
}

static inline hiprtcResult hiprtcGetProgramLog(hiprtcProgram prog, char *log) {
    (void)prog;
    (void)log;
    return HIPRTC_SUCCESS;
}

static inline hiprtcResult hiprtcGetCodeSize(hiprtcProgram prog, size_t *codeSizeRet) {
    (void)prog;
    (void)codeSizeRet;
    return HIPRTC_SUCCESS;
}

static inline hiprtcResult hiprtcGetCode(hiprtcProgram prog, char *code) {
    (void)prog;
    (void)code;
    return HIPRTC_SUCCESS;
}

static inline const char *hiprtcGetErrorString(hiprtcResult result) {
    (void)result;
    return "mock hiprtc error";
}

#ifdef __cplusplus
}
#endif

#endif
