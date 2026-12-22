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

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "Usage: infer linear.onnx\n");
        return 1;
    }
    if (steelix_abi_version() != STEELIX_ABI_VERSION) {
        fprintf(stderr, "Steelix library and header are incompatible\n");
        return 1;
    }
    printf("Steelix %s\n", steelix_version());

    SteelixSession *session = NULL;
    if (steelix_open(argv[1], NULL, &session) != STEELIX_OK) {
        fprintf(stderr, "%s\n", steelix_last_error());
        return 1;
    }
    int status = infer(session);
    steelix_close(session);
    return status;
}
