#ifndef STEELIX_H
#define STEELIX_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define STEELIX_ABI_VERSION 1u

typedef struct SteelixSession SteelixSession;
typedef int32_t SteelixStatus;

enum {
    STEELIX_OK = 0,
    STEELIX_INVALID_ARGUMENT = 1,
    STEELIX_RUNTIME_ERROR = 2,
    STEELIX_PANIC = 3
};

enum { STEELIX_CPU = 0, STEELIX_WGPU = 1 };

/* Values match ONNX TensorProto.DataType. Booleans occupy one byte (0 or 1). */
enum {
    STEELIX_FLOAT32 = 1,
    STEELIX_UINT8 = 2,
    STEELIX_INT32 = 6,
    STEELIX_INT64 = 7,
    STEELIX_BOOL = 9
};

typedef struct {
    const char *name;
    const size_t *dims;
    size_t rank;
} SteelixShape;

/* Zero-initialize. Use named shapes to resolve symbolic dimensions at load.
 * A nonzero batch_size sets the leading dimension of every input.
 * Include that same batch in each supplied shape. */
typedef struct {
    uint32_t backend;
    size_t batch_size;
    const SteelixShape *shapes;
    size_t shape_count;
} SteelixOptions;

/* Contiguous, row-major values. len always counts elements, including batch. */
typedef struct {
    const void *data;
    size_t len;
    uint32_t dtype;
} SteelixTensor;

typedef struct {
    const char *name;
    const size_t *shape;
    size_t rank;
    size_t len;
    uint32_t dtype;
} SteelixTensorInfo;

typedef struct {
    const char *device;
    size_t input_count;
    const SteelixTensorInfo *inputs;
    size_t output_count;
    const SteelixTensorInfo *outputs;
} SteelixModelInfo;

/* Check the ABI against STEELIX_ABI_VERSION before using any structs.
 * Keep the shared library loaded for the life of the process. */
uint32_t steelix_abi_version(void);
const char *steelix_version(void);

/* Call after a failed status. Valid until the next failure on this thread
 * or thread exit. All strings are NUL-terminated UTF-8. Never free them. */
const char *steelix_last_error(void);

/* Writable output slots must be aligned and disjoint from all other
 * arguments and session storage. Never write through a borrowed pointer.
 * All arrays must be readable for their declared counts. */

/* Paths and input names are NUL-terminated UTF-8 on all platforms.
 * Pass NULL options for CPU and the model's declared dimensions. Options,
 * shapes, names and model bytes need only stay valid until open returns.
 * The file loader resolves external weights relative to the model. Keep
 * those files unchanged until close. The memory loader needs embedded weights.
 * On failure *out is NULL. Close each successful handle exactly once. */
SteelixStatus steelix_open(const char *path, const SteelixOptions *options,
                           SteelixSession **out);
SteelixStatus steelix_open_memory(const uint8_t *bytes, size_t len,
                                  const SteelixOptions *options,
                                  SteelixSession **out);

/* Borrowed declarations in graph order, valid until close. NULL for a NULL handle.
 * Zero can mean an unknown output dimension. steelix_run returns flat data
 * and its actual length, without per-run dimensions. */
const SteelixModelInfo *steelix_info(const SteelixSession *session);

/* One caller at a time per session, including reads of borrowed results.
 * inputs must match the order, element counts and types in steelix_info.
 * Input buffers must be aligned, readable and unchanged during this call.
 * They cannot alias this session's storage. Use 0 or 1 for BOOL inputs.
 * A successful call sets *outputs to output_count descriptors.
 * The descriptors and data remain valid until the next run attempt or close.
 * Copy results you need to keep. On failure *outputs is NULL.
 * After STEELIX_PANIC the session may only be closed. */
SteelixStatus steelix_run(SteelixSession *session, const SteelixTensor *inputs,
                          size_t input_count, const SteelixTensor **outputs);

/* NULL is a no-op. No outstanding reads or calls during destruction. */
void steelix_close(SteelixSession *session);

#ifdef __cplusplus
}
#endif
#endif
