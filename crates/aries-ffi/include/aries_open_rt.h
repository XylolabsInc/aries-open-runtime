/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Mobilint ARIES Open Runtime - C ABI Header (libaries_open_rt)
 *
 * Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
 */

#ifndef ARIES_OPEN_RT_H
#define ARIES_OPEN_RT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct AriesOpenRuntime AriesOpenRuntime;
typedef struct AriesOpenModel   AriesOpenModel;

typedef enum AriesOpenStatus {
    ARIES_OPEN_OK              = 0,
    ARIES_OPEN_ERR_NULL_PTR    = -1,
    ARIES_OPEN_ERR_INVALID_ARG = -2,
    ARIES_OPEN_ERR_IO          = -3,
    ARIES_OPEN_ERR_RUNTIME     = -4,
    ARIES_OPEN_ERR_BUF_TOO_SMALL = -5
} AriesOpenStatus;

typedef enum AriesOpenCoreMode {
    ARIES_OPEN_MODE_AUTO    = 0,
    ARIES_OPEN_MODE_SINGLE  = 1,
    ARIES_OPEN_MODE_MULTI   = 2,
    ARIES_OPEN_MODE_GLOBAL4 = 3,
    ARIES_OPEN_MODE_GLOBAL8 = 4
} AriesOpenCoreMode;

typedef struct AriesOpenTelemetry {
    int32_t temp_c;
    int32_t temp_misc_c;
    float   power_w;
    float   voltage_v;
    float   current_a;
    int32_t npu_clock_mhz;
    int32_t noc_clock_mhz;
    int32_t fan_duty_percent;
    int32_t chip_id;
    int32_t active_fds;
    uint32_t dram_gb;
    uint32_t fast_abi_version;
} AriesOpenTelemetry;

typedef struct AriesOpenMxqInfo {
    uint16_t format_version;
    uint16_t num_inputs;
    uint16_t num_outputs;
    uint16_t num_kv_caches;
    uint32_t model_tag_id;
    uint32_t static_blob_count;
    uint32_t instruction_blob_count;
    uint64_t file_size;
    uint64_t ddr_required_bytes;
} AriesOpenMxqInfo;

/* Returns static NUL-terminated library version string. */
const char *aries_open_rt_version(void);

/* Returns thread-local NUL-terminated error message from the last failed call. */
const char *aries_open_rt_last_error(void);

/* Inspect an .mxq file on disk without opening hardware. */
int32_t aries_open_rt_inspect_mxq(const char *path,
                                  int32_t verify_checksums,
                                  AriesOpenMxqInfo *out_info);

/* Open a simulated in-process MockDevice runtime handle. */
AriesOpenRuntime *aries_open_rt_open_mock(void);

/* Open a real Linux /dev/aries<N> runtime handle. */
AriesOpenRuntime *aries_open_rt_open_device(const char *device_path);

/* Close and release a runtime handle. */
void aries_open_rt_close(AriesOpenRuntime *rt);

/* Read hardware or mock telemetry into out_tel. */
int32_t aries_open_rt_telemetry(const AriesOpenRuntime *rt, AriesOpenTelemetry *out_tel);

/* Load an .mxq model into NPU DDR under the requested core mode. */
AriesOpenModel *aries_open_rt_load_model(const AriesOpenRuntime *rt,
                                         const char *mxq_path,
                                         int32_t core_mode);

/* Unload a model and free its on-card NPU DDR allocation. */
void aries_open_rt_unload_model(AriesOpenModel *model);

/* Query input/output tensor counts and per-tensor logical float32 element counts. */
int32_t aries_open_rt_input_count(const AriesOpenModel *model);
size_t  aries_open_rt_input_len(const AriesOpenModel *model, size_t input_index);
int32_t aries_open_rt_output_count(const AriesOpenModel *model);
size_t  aries_open_rt_output_len(const AriesOpenModel *model, size_t output_index);

/* Run synchronous FP32 inference (quantize -> DMA -> NPU -> DMA -> dequantize). */
int32_t aries_open_rt_infer_f32(const AriesOpenModel *model,
                                const float *input,
                                size_t input_len,
                                float *output,
                                size_t output_cap,
                                size_t *out_written);

/* Run synchronous FP32 inference returning all output tensors into caller-provided buffers. */
int32_t aries_open_rt_infer_f32_multi(const AriesOpenModel *model,
                                      const float *input,
                                      size_t input_len,
                                      float *const *outputs,
                                      const size_t *output_caps,
                                      size_t num_outputs,
                                      size_t *out_written);

/* Run synchronous FP32 inference with multiple inputs and multiple outputs. */
int32_t aries_open_rt_infer_multi_f32(const AriesOpenModel *model,
                                      const float *const *inputs,
                                      const size_t *input_lens,
                                      size_t num_inputs,
                                      float *const *outputs,
                                      const size_t *output_caps,
                                      size_t num_outputs,
                                      size_t *out_written);

/* Enable ARIES Open Profiler on rt (interval_ms = 0 disables background telemetry polling). */
int32_t aries_open_rt_profile_start(AriesOpenRuntime *rt, uint64_t interval_ms);

/* Stop profiling and telemetry polling while retaining captured trace data for export. */
int32_t aries_open_rt_profile_stop(AriesOpenRuntime *rt);

/* Export captured Perfetto / Chrome Trace Event Format JSON to out_path. */
int32_t aries_open_rt_profile_export_trace(const AriesOpenRuntime *rt, const char *out_path);

/* Allocate a JSON ProfileSummary string (caller must free with aries_open_rt_free_string). */
char *aries_open_rt_profile_summary_json(const AriesOpenRuntime *rt, size_t top_n);

/* Free a string returned by aries_open_rt_profile_summary_json. */
void aries_open_rt_free_string(char *ptr);

#ifdef __cplusplus
}
#endif

#endif /* ARIES_OPEN_RT_H */
