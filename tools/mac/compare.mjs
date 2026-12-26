// Run from the repository root. The workers own all timers.
import { readFileSync, writeFileSync, mkdirSync, rmSync, readdirSync } from 'node:fs';
import { spawnSync, execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import assert from 'node:assert/strict';
import { printCase } from './print.mjs';
import os from 'node:os';

const read = path => JSON.parse(readFileSync(path));
const hash = data => createHash('sha256').update(data).digest('hex');
const config = read('tools/mac/run.json');
const catalog = read('tools/study.json').models;
const feeds = read('docs/hub-results.json');
const dir = 'target/mac/input';
const bin = 'target/mac/release/';
const sides = ['baseline', 'candidate', 'ort-bench'];
if (config.previous) sides.push('previous');
const report = { config, hardware: { cpu: os.cpus()[0].model, arch: os.arch(), cores: os.cpus().length,
  ram: os.totalmem(), os: os.version() }, cases: [] };
const linux = process.platform === 'linux';
const save = () => writeFileSync('cpu.json', JSON.stringify(report, null, 2));

// PCG64 state for the Hub study's seed 42. Check every feed against the published hash.
function feed(shape) {
  let state = 274674114334540486603088602300644985544n;
  const floats = new Float32Array(shape.reduce((a,b) => a*b));
  for (let i=0; i<floats.length; i+=2) {
    state = BigInt.asUintN(128, state*47026247687942121848144207491837523525n + 332724090758049132448979897138935081983n);
    const x = BigInt.asUintN(64, state ^ (state >> 64n)), r = state >> 122n;
    const v = (x >> r) | (x << (64n-r));
    floats[i] = Number((v >> 8n) & 0xffffffn) / 16777216;
    floats[i+1] = Number((v >> 40n) & 0xffffffn) / 16777216;
  }
  if (shape.length === 2) for (let i=0; i<floats.length; i++) floats[i] = floats[i]*2-1;
  return floats;
}

function prepare(model, batch) {
  const spec = catalog[model];
  const shape = [batch, ...spec.shape.slice(1)];
  const source = dir + '/' + spec.sha256;
  if (batch === config.batches[0])
    execFileSync('curl', ['-fsSL','--retry','3',spec.source,'-o',source]);
  const start = spec.offset || 0;
  const graph = readFileSync(source).subarray(start, start + spec.length);
  assert.equal(hash(graph), spec.sha256);
  const input = feed(shape);
  assert.equal(hash(input), feeds[model].input_sha256[batch]);
  writeFileSync(dir+'/model.onnx',graph);
  writeFileSync(dir+'/input.bin',input);
  writeFileSync(dir+'/input-shape.json',JSON.stringify(shape));
  return {model, batch, shape, graph:spec.sha256, input:hash(input), trials:{}, checks:{}, summary:{}};
}

function run(row, side, mode, control=false) {
  const env = {...process.env, BENCH_WARMUP:config.startup ? '1' : '2'};
  const ort = side === 'ort-bench';
  if (control) env.ORT_CPU_NO_OPT = '1';
  delete env.STEELIX_BENCH_CPU_ISA;
  if (!ort && config.cpu_isa === 'avx2') env.STEELIX_BENCH_CPU_ISA = 'avx2';
  if (ort && row.batch > 1 && !catalog[row.model].native) env.ORT_SEQUENTIAL = '1';
  if (mode === 'check') {
    env.SAVE_OUTPUTS = '1';
    for (const f of readdirSync(dir)) if (/^(outputs\.json|out\d+\.bin)$/.test(f)) rmSync(dir+'/'+f);
  }
  const worker = bin+side+(mode === 'allocations' ? '-alloc' : '');
  const args = [worker,dir,'cpu',String(config.threads),mode === 'timing' ? String(config.runs) : mode === 'check' || config.startup ? '1' : '10',
    mode === 'allocations' ? mode : 'timing'];
  if (mode === 'memory') args.unshift('/usr/bin/time',...(linux ? ['-f','rss-kib=%M'] : ['-l']));
  const p = spawnSync(args.shift(),args,{env, encoding:'utf8',timeout:180000});
  if (p.status !== 0) throw Error(side+': '+ (p.error || p.stderr));
  if (ort) report.ort = p.stderr.split('\n').find(s=>s.includes('ORT Build Info'));
  const result = JSON.parse(p.stdout);
  assert.equal(result.device,'CPU');
  if (!ort) {
    const expected = config.cpu_isa === 'avx2' && config[side] === '74097df250466fc97209e92a1aabf1ef9d486f36'
      ? 'generic' : config.cpu_isa;
    if (expected !== 'auto') assert.equal(result.cpu_isa,expected);
    report.engines[side] ??= result.cpu_isa;
    assert.equal(result.cpu_isa, report.engines[side]);
  }
  if (mode === 'memory') return linux ? Number(p.stderr.match(/rss-kib=(\d+)/)[1])*1024
    : Number(p.stderr.match(/(\d+)\s+maximum resident set size/)[1]);
  if (mode === 'timing') {
    assert.equal(result.latency_ns.length,config.runs);
    assert.ok(result.elapsed_ns > 0 && result.latency_ns.every(t=>t>0));
  }
  if (mode !== 'check') return result;
  return read(dir+'/outputs.json').map(([name,shape],i)=>{
    const data = readFileSync(dir+'/out'+i+'.bin');
    assert.equal(data.length,shape.reduce((a,b)=>a*b)*4);
    return {name,shape,values:new Float32Array(data.buffer,data.byteOffset,data.length/4)};
  });
}

function compare(outputs, ref) {
  assert.ok(ref.length > 0);
  assert.equal(outputs.length,ref.length);
  return outputs.map(({name,shape,values},i)=>{
    assert.deepEqual([name,shape],[ref[i].name,ref[i].shape]);
    let outside = 0, max_abs = 0;
    for (let j=0; j<values.length; j++) {
      const expected = ref[i].values[j], d = Math.abs(values[j]-expected);
      if (!Number.isFinite(d) || d>0.0001+0.0001*Math.abs(expected)) outside++;
      max_abs = Math.max(max_abs,d);
    }
    return {name,shape,outside,max_abs,...(values.length<=4 ? {actual:[...values],reference:[...ref[i].values]} : {})};
  });
}
function median(list) {
  list.sort((a,b)=>a-b);
  return (list[Math.floor(list.length/2)] + list[Math.floor((list.length-1)/2)])/2;
}
function summarize(row,side) {
  const trials = row.trials[side];
  const ms = f => median(trials.map(t=>f(t)/1e6));
  const tail = p => ms(t=>[...t.latency_ns].sort((a,b)=>a-b)[Math.ceil(t.latency_ns.length*p)-1]);
  return {inputs_s:median(trials.map(t=>row.batch*1e9*config.runs/t.elapsed_ns)),
    load_ms:ms(t=>t.load_ns),first_ms:ms(t=>t.load_first_ns),warm_ms:ms(t=>median([...t.latency_ns])),
    p95_ms:tail(.95),p99_ms:tail(.99)};
}
mkdirSync(dir,{recursive:true});
console.log(report.hardware);
try {
  assert.equal(os.arch(), config.cpu_isa === 'neon' ? 'arm64' : 'x64');
  if (linux) {
    const flags = readFileSync('/proc/cpuinfo','utf8').match(/^flags\s+: (.*)$/m)[1].split(' ');
    report.hardware.features = flags.filter(f=>['avx2','fma','avx512f'].includes(f));
    if (config.cpu_isa==='avx2') assert(flags.includes('avx2') && flags.includes('fma'));
  }
  report.engines = {'ort-bench':'auto'};
  report.workers = Object.fromEntries(sides.map(s=>[s,hash(readFileSync(bin+s))]));
  for (const model of config.models) for (const batch of config.batches) {
    const row = prepare(model,batch);
    report.cases.push(row);
    console.log(model,'batch',batch,'CPU,',config.threads,'threads');
    const ref = run(row,'ort-bench','check');
    let control;
    for (const side of sides.filter(s=>s!=='ort-bench')) {
      const actual = run(row,side,'check');
      row.checks[side] = compare(actual,ref);
      if (row.checks[side].some(r=>r.outside)) {
        control ??= run(row,'ort-bench','check',true);
        row.control ??= {ort_vs_unoptimized:compare(ref,control)};
        row.control[side] = compare(actual,control);
        console.error(side,row.checks[side]);
        process.exitCode = 1;
      }
    }
    for (let t=0;t<config.trials;t++) {
      const start = t % sides.length;
      const order = sides.slice(start).concat(sides.slice(0,start));
      if (Math.floor(t / sides.length) % 2) order.reverse();
      for (const side of order) (row.trials[side] ??= []).push(run(row,side,'timing'));
      if (config.startup || (config.full && t < sides.length)) {
        row.peak_rss_bytes ??= {};
        for (const side of order) (row.peak_rss_bytes[side] ??= []).push(run(row,side,'memory'));
      }
      save();
    }
    for (const side of sides) {
      const s = row.summary[side] = summarize(row,side);
      if (config.startup) s.peak_rss_bytes = median([...row.peak_rss_bytes[side]]);
      if (config.full) {
        s.peak_rss_bytes = median([...row.peak_rss_bytes[side]]);
        s.allocations = run(row,side,'allocations').allocation_counters;
      }
    }
    printCase(row,config);
    save();
  }
  report.status = process.exitCode ? 'differences' : 'complete';
} catch (e) {
  report.error = String(e);
  throw e;
} finally { save(); }
