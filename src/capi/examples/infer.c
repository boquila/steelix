#include "steelix.h"
#include <stdio.h>

static int infer(SteelixSession *session) {
    const SteelixModelInfo *model = steelix_info(session);
    if (!model || model->input_count != 1 || model->output_count != 1 ||
        model->inputs[0].dtype != STEELIX_FLOAT32 || model->inputs[0].len != 2 ||
        model->outputs[0].dtype != STEELIX_FLOAT32 || model->outputs[0].len != 3) {
        fprintf(stderr, "Expected the bundled linear.onnx model\n");
        return 1;
    }

    const float x[] = {2, -3};
    const SteelixTensor input = {x, 2, STEELIX_FLOAT32};
    const SteelixTensor *outputs = NULL;
    if (steelix_run(session, &input, 1, &outputs) != STEELIX_OK) {
        fprintf(stderr, "%s\n", steelix_last_error());
        return 1;
    }

    // The session owns the results. Read them before the next run or close.
    const float *y = (const float *)outputs[0].data;
    printf("%s [%g, %g, %g]\n", model->outputs[0].name, y[0], y[1], y[2]);
    return 0;
}

#ifdef _WIN32
#include <windows.h>
int wmain(int argc, wchar_t **argv) {
#else
int main(int argc, char **argv) {
#endif
    if (argc != 2) {
        fprintf(stderr, "Usage: infer linear.onnx\n");
        return 1;
    }
#ifdef _WIN32
    // Allow three UTF-8 bytes for every UTF-16 code unit on the command line.
    char path[3 * 32768];
    if (!WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, argv[1], -1,
                             path, sizeof(path), NULL, NULL)) {
        fprintf(stderr, "Cannot convert path to UTF-8\n");
        return 1;
    }
#else
    const char *path = argv[1];
#endif
    if (steelix_abi_version() != STEELIX_ABI_VERSION) {
        fprintf(stderr, "Steelix library and header are incompatible\n");
        return 1;
    }
    printf("Steelix %s\n", steelix_version());

    SteelixSession *session = NULL;
    if (steelix_open(path, NULL, &session) != STEELIX_OK) {
        fprintf(stderr, "%s\n", steelix_last_error());
        return 1;
    }
    int status = infer(session);
    steelix_close(session);
    return status;
}
