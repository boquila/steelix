#include "steelix.h"
#include <stdio.h>
#include <string.h>

// Keep checks active when a release build defines NDEBUG.
#define CHECK(expr) do {                                                 \
    if (!(expr)) {                                                       \
        fprintf(stderr, "%s:%d: %s failed\n", __FILE__, __LINE__, #expr); \
        return 1;                                                        \
    }                                                                    \
} while (0)

static int port_matches(const SteelixTensorInfo *port, const char *name, size_t width) {
    return port && port->name && strcmp(port->name, name) == 0 &&
           port->dtype == STEELIX_FLOAT32 && port->len == width &&
           port->rank == 2 && port->shape &&
           port->shape[0] == 1 && port->shape[1] == width;
}

static int exercise(SteelixSession *session, uint32_t backend) {
    const SteelixModelInfo *info = steelix_info(session);
    CHECK(info && info->device && *info->device);
    CHECK((strcmp(info->device, "CPU") == 0) == (backend == STEELIX_CPU));
    CHECK(info->input_count == 1 && port_matches(info->inputs, "x", 2));
    CHECK(info->output_count == 1 && port_matches(info->outputs, "y", 3));

    float x[] = {2, -3};
    const SteelixTensor input = {x, 2, STEELIX_FLOAT32};
    const SteelixTensor *out = NULL;
    CHECK(steelix_run(session, &input, 1, &out) == STEELIX_OK);
    CHECK(out && out->data && out->len == 3 && out->dtype == STEELIX_FLOAT32);
    float saved[3];
    memcpy(saved, out->data, sizeof(saved));

    // Failed attempts must not expose stale output views.
    const int64_t ids[] = {2, -3};
    const SteelixTensor invalid[] = {
        {x, 1, STEELIX_FLOAT32}, {ids, 2, STEELIX_INT64}, {NULL, 2, STEELIX_FLOAT32}
    };
    for (size_t i = 0; i < sizeof(invalid) / sizeof(invalid[0]); ++i) {
        out = &input;
        CHECK(steelix_run(session, &invalid[i], 1, &out) != STEELIX_OK);
        CHECK(!out && steelix_last_error() && *steelix_last_error());
    }
    CHECK(steelix_run(session, NULL, 0, &out) != STEELIX_OK);
    CHECK(steelix_run(session, NULL, 1, &out) != STEELIX_OK);
    CHECK(steelix_run(session, &input, 1, NULL) != STEELIX_OK);
    CHECK(steelix_run(NULL, &input, 1, &out) != STEELIX_OK);

    x[0] = -1;
    x[1] = 4;
    CHECK(steelix_run(session, &input, 1, &out) == STEELIX_OK);
    CHECK(out && out->data && out->len == 3 && out->dtype == STEELIX_FLOAT32);
    const float *y = (const float *)out->data;
    CHECK(y[0] == 16 && y[1] == 18 && y[2] == 20);
    CHECK(saved[0] == -9 && saved[1] == -11 && saved[2] == -13);
    CHECK(port_matches(info->outputs, "y", 3));
    return 0;
}

int main(int argc, char **argv) {
    CHECK(argc == 2 || (argc == 3 && strcmp(argv[2], "wgpu") == 0));
    CHECK(steelix_abi_version() == STEELIX_ABI_VERSION);
    CHECK(steelix_version() && *steelix_version());
    steelix_close(NULL);
    CHECK(!steelix_info(NULL));

    SteelixSession *session = NULL;
    CHECK(steelix_open(NULL, NULL, &session) != STEELIX_OK && !session);
    CHECK(steelix_open(argv[1], NULL, NULL) != STEELIX_OK);
    CHECK(steelix_open_memory(NULL, 1, NULL, &session) != STEELIX_OK && !session);
    size_t dims[] = {1, 3};
    const SteelixShape shape = {"x", dims, 2};
    SteelixOptions options = {STEELIX_CPU, 0, &shape, 1};
    CHECK(steelix_open(argv[1], &options, &session) != STEELIX_OK && !session);

    dims[1] = 2;
    options.batch_size = 3;
    CHECK(steelix_open(argv[1], &options, &session) == STEELIX_INVALID_ARGUMENT && !session);
    options.batch_size = 0;
    options.backend = argc == 3 ? STEELIX_WGPU : STEELIX_CPU;
    CHECK(steelix_open(argv[1], &options, &session) == STEELIX_OK && session);
    CHECK(exercise(session, options.backend) == 0);
    steelix_close(session);

    // The tiny fixture fits in this buffer. The caller can reuse it after open.
    uint8_t bytes[1024];
#ifdef _MSC_VER
    FILE *file = NULL;
    CHECK(fopen_s(&file, argv[1], "rb") == 0);
#else
    FILE *file = fopen(argv[1], "rb");
#endif
    CHECK(file);
    size_t len = fread(bytes, 1, sizeof(bytes), file);
    CHECK(len && feof(file) && !ferror(file));
    CHECK(fclose(file) == 0);
    session = NULL;
    CHECK(steelix_open_memory(bytes, len, NULL, &session) == STEELIX_OK && session);
    memset(bytes, 0, len);
    CHECK(exercise(session, STEELIX_CPU) == 0);
    steelix_close(session);
    return 0;
}
