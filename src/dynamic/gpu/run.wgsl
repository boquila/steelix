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

fn end_step(p: u32) -> u32 {
    let list = p + 23u + code[p+1u] + code[p+2u];
    let end = list + code[p+3u];
    for (var j = list; j < end; j++) { release(state.tensors[code[j]]); }
    return end;
}

fn begin_step() -> bool {
    if cmd.w == 0u {
        atomicStore(&state.error, 0u);
        state.head = state.heap;
        data[state.head] = arrayLength(&data) - state.head;
        data[state.head+1u] = 0u;
    } else if atomicLoad(&state.error) == 0u {
        _ = end_step(cmd.w-1u);
    }
    groups(0u,1u,1u);
    return atomicLoad(&state.error) == 0u && cmd.y != OP_Loop;
}

fn check_step() {
    if atomicLoad(&state.error) != 0u {
        for (var j = 0u; j < 17u; j++) { stage_groups(j,0u,1u,1u); }
    }
}

@compute @workgroup_size(1)
fn prepare() {
    if begin_step() { prepare_op(cmd.y); }
    check_step();
}

@compute @workgroup_size(1)
fn prepare_signal() {
    if begin_step() {
        if cmd.y == OP_LSTM { prepare_lstm(); }
        else if cmd.y == OP_STFT { prepare_stft(); }
        else if cmd.y == OP_Resize { prepare_resize(); }
        else { prepare_conv(); }
    }
    check_step();
}

@compute @workgroup_size(128)
fn compute(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x + id.y*65535u*128u;
    if i < state.tasks { evaluate(cmd.y,i); }
}

// Execute a loop in a single workgroup. Storage barriers make a body's
// results visible to all lanes before the next operator reads them.
var<workgroup> running: u32;
var<workgroup> scalar_max: u32;
@compute @workgroup_size(128)
fn iterate(@builtin(local_invocation_index) lane: u32) {
    let n = inputs();
    let m = outputs();
    let ids = cmd.x+23u+n+m+code[cmd.x+3u];
    let body = ids+n+n-1u;
    let limit = arg(0u);
    let initial = arg(1u);
#if NATIVE_64
    var condition = i64(1);
    if lane == 0u && atomicLoad(&state.error) == 0u {
        if limit.kind != I64 || limit.len != 1u || (initial.kind != 0u && (initial.kind != BOOL || initial.len != 1u)) { fail(); }
        running = u32(initial.kind == 0u || read_i(initial,0u) != 0);
#else
    var condition = I_ONE;
    if lane == 0u && atomicLoad(&state.error) == 0u {
        if limit.kind != I64 || limit.len != 1u || (initial.kind != 0u && (initial.kind != BOOL || initial.len != 1u)) { fail(); }
        running = u32(initial.kind == 0u || !i_eq(read_i(initial,0u),I_ZERO));
#endif
        for (var j = 0u; j < m; j++) { view(j,arg(2u+j)); }
    }
    storageBarrier();
#if NATIVE_64
    for (var step = 0li; ; step++) {
        if lane == 0u {
            if atomicLoad(&state.error) != 0u || step >= read_i(limit,0u) { running = 0u; }
#else
    for (var step = I_ZERO; ; step = i_add(step,I_ONE)) {
        if lane == 0u {
            if atomicLoad(&state.error) != 0u || !i_lt(step,read_i(limit,0u)) { running = 0u; }
#endif
        }
        if workgroupUniformLoad(&running) == 0u { break; }
        if lane == 0u {
            var t: Tensor;
            t.kind = I64;
            let it = reserve(t);
            if it.len != 0u { put_i(it,0u,step); }
            state.tensors[code[ids]] = it;
            t.kind = BOOL;
            let cond = reserve(t);
            if cond.len != 0u { put_i(cond,0u,condition); }
            state.tensors[code[ids+1u]] = cond;
            for (var j = 0u; j < m; j++) { state.tensors[code[ids+2u+j]] = dst(j); }
        }
        body_pc = body;
        for (var j = 0u; j < cmd.z; j++) {
            let op = op_code();
            if lane == 0u {
                if atomicLoad(&state.error) == 0u { prepare_op(op); }
                scalar_max = u32(op == OP_ArgMax && state.tasks == 1u && atomicLoad(&state.error) == 0u);
            }
            storageBarrier();
            if workgroupUniformLoad(&scalar_max) != 0u { argmax(lane); }
            else if atomicLoad(&state.error) == 0u {
                for (var i = lane; i < state.tasks; i+=128u) { evaluate(op,i); }
            }
            storageBarrier();
            if lane == 0u && atomicLoad(&state.error) == 0u { _ = end_step(body_pc); }
            body_pc += 23u+inputs()+outputs()+code[body_pc+3u];
        }
        body_pc = 0u;
        if lane == 0u && atomicLoad(&state.error) == 0u {
            let cond = state.tensors[code[ids+n]];
            if cond.kind != BOOL || cond.len != 1u { fail(); }
            condition = read_i(cond,0u);
#if NATIVE_64
            if initial.kind != 0u { running = u32(condition != 0); }
#else
            if initial.kind != 0u { running = u32(!i_eq(condition,I_ZERO)); }
#endif
            release(cond);
            for (var j = 0u; j < m; j++) { save(j,state.tensors[code[ids+n+1u+j]]); }
        }
        storageBarrier();
    }
}

// Dispatch counts are dead after the last operation. Reuse their buffer
// to pack the output ports. Report a larger size if this input needs it.
@compute @workgroup_size(128)
fn publish(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) grid: vec3u) {
    let error = atomicLoad(&state.error);
    if error != 0u {
        if id.x == 0u { indirect[0] = error; }
        return;
    }
    var off = 1u;
    for (var i = 0u; i < cmd.y; i++) {
        let t = state.tensors[code[cmd.x+i]];
        let words = t.len * select(1u,2u,wide(t));
        if off+11u+words > 0x7fffffffu {
            if id.x == 0u { indirect[0] = 0xffffffffu; }
            return;
        }
        if off+11u+words <= arrayLength(&indirect) {
            if id.x == 0u {
                indirect[off] = t.kind;
                indirect[off+1u] = t.rank;
                indirect[off+2u] = t.len;
                for (var k = 0u; k < t.rank; k++) { indirect[off+3u+k] = t.dims[k]; }
            }
            for (var j = id.x; j < words; j+=128u*grid.x) {
                indirect[off+11u+j] = data[t.base+j];
            }
        }
        off += 11u+words;
    }
    if id.x == 0u { indirect[0] = select(0u,0x80000000u | off,off > arrayLength(&indirect)); }
}

// For a single result the whole workgroup shares the reduction.
fn argmax(lane: u32) {
    let a = arg(0u);
    let last = (attr(7u) & 4) != 0;
    var best = INDEX_END;
#if NATIVE_64
    var key = -INDEX_MAX-1li;
#else
    var key = I_MIN;
#endif
    for (var j = lane; j < a.len; j += 128u) {
        let v = index_key(a,j);
        let id = select(j,a.len-1u-j,last);
        if index_before(v,id,key,best,true) { best = id; key = v; }
    }
    index_keys[lane] = key;
    index_ids[lane] = best;
    workgroupBarrier();
    for (var step = 64u; step > 0u; step /= 2u) {
        if lane < step {
            let v = index_keys[lane+step];
            let j = index_ids[lane+step];
            if index_before(v,j,key,best,true) {
                best = j;
                key = v;
                index_keys[lane] = v;
                index_ids[lane] = j;
            }
        }
        workgroupBarrier();
    }
#if NATIVE_64
    if lane == 0u { put_i(dst(0u),0u,i64(select(best,a.len-1u-best,last))); }
#else
    if lane == 0u { put_i(dst(0u),0u,i_u(select(best,a.len-1u-best,last))); }
#endif
}
