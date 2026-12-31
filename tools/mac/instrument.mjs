// Apply the distribution's CPU cap only to a disposable runtime checkout.
// The published pre-AVX2 revision has feature checks spread over several
// modules. With AVX-512 hidden it must report "generic", never "avx2".
import { readFileSync, writeFileSync, existsSync, readdirSync } from 'node:fs';
import assert from 'node:assert/strict';
import { join } from 'node:path';

const cpu = join(process.argv[2], 'src/cpu');
const entry = join(cpu,'mod.rs');
const read = path => readFileSync(path,'utf8');
if (existsSync(join(cpu,'benchmark.rs'))) {
  assert(read(entry).includes('pub mod benchmark;'));
  process.exit(0);
}
const legacy = !existsSync(join(cpu,'avx512.rs'));
let adapter = read('src/cpu/benchmark.rs').replaceAll('\r\n','\n');
if (legacy) {
  assert.equal(process.argv[3],'74097df250466fc97209e92a1aabf1ef9d486f36','Unknown legacy CPU dispatch');
  adapter = adapter.replace('if super::narrow::enabled() {\n            return Ok("avx2");\n        }','return Ok("generic");')
    .replace('super::narrow::enabled()', 'std::arch::is_aarch64_feature_detected!("neon")');
}
const check = 'is_x86_feature_detected!("avx512f")';
let count = 0;
for (const name of readdirSync(cpu,{recursive:true}).filter(n=>n.endsWith('.rs'))) {
  const path = join(cpu,name), source = read(path);
  const hits = source.split(check).length-1;
  if (hits) {
    count+=hits;
    writeFileSync(path,source.replaceAll(check,'crate::cpu::benchmark::wide()'));
  }
}
assert(legacy ? count === 64 : [1,2].includes(count),'Review changed runtime CPU dispatch before measuring');
writeFileSync(join(cpu,'benchmark.rs'),adapter);
writeFileSync(entry,read(entry)+'\npub mod benchmark;\n');
