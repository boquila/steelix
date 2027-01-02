fn prepare_op(op: u32) {
    state.tasks = 0u;
    if op <= OP_TopK { prepare_index(op); }
    else if op <= OP_Softmax { prepare_math(op); }
    else { prepare_ops(op); }
}

fn evaluate(op: u32, i: u32) {
    if op <= OP_TopK { eval_index(op,i); }
    else if op <= OP_Softmax { eval_math(op,i); }
    else { eval_ops(op,i); }
}
