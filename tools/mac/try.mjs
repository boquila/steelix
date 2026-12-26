// Run from the steelix-bench checkout after pushing the runtime branch.
import { execFileSync } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import assert from 'node:assert/strict';
import { printCase } from './print.mjs';

const git = (...args) => execFileSync('git', args, {encoding:'utf8'}).trim();
const gh = (...args) => execFileSync('gh', args, {encoding:'utf8'}).trim();
function results(id) {
  assert(/^\d+$/.test(id), 'Expected a numeric run ID');
  const api = 'repos/{owner}/{repo}/actions/';
  const list = JSON.parse(gh('api',api+'runs/'+id+'/artifacts'));
  const artifact = list.artifacts.find(a => ['cpu.json','mac-cpu.json'].includes(a.name) && !a.expired);
  assert(artifact, 'No available CPU report for run '+id);
  // The workflow uploads one unarchived JSON file.
  const raw = gh('api',api+'artifacts/'+artifact.id+'/zip');
  const report = JSON.parse(raw);
  mkdirSync('target',{recursive:true});
  const file = 'target/'+(report.hardware.arch==='arm64'?'mac':'linux')+'-'+id+'.json';
  writeFileSync(file,raw+'\n');
  console.log(file, report.hardware.cpu, report.config.threads+' threads');
  for (const row of report.cases) printCase(row,report.config);
  assert.equal(report.status,'complete',report.error || 'Check output differences in '+file);
}
const args = process.argv.slice(2);
if (args[0] === '--result') {
  results(args[1]);
  process.exit(0);
}
const { parseArgs } = await import('node:util');
const { values, positionals } = parseArgs({args,allowPositionals:true,options:{
  'cpu-isa':{type:'string',default:'neon'}, models:{type:'string',default:'yolov11n'},
  full:{type:'boolean'}, startup:{type:'boolean'}, repeat:{type:'boolean'},
  batches:{type:'string'}, rotations:{type:'string'}, runs:{type:'string'}
}});
const isa = values['cpu-isa'], full=!!values.full, startup=!!values.startup;
const [candidate, previous] = positionals;
assert(candidate && positionals.length<=2 && !(full && startup) && ['neon','avx2','auto'].includes(isa),
  'Usage: node tools/mac/try.mjs CANDIDATE [PREVIOUS] [--cpu-isa neon|avx2|auto] [--models name,name] [--batches 1,4,8] [--rotations 2] [--full | --startup] [--repeat]');
const models = values.models.split(',');
const catalog = JSON.parse(readFileSync('tools/study.json')).models;
assert(models.every(m=>Object.hasOwn(catalog,m)),'Use Hub model IDs from tools/study.json');
const batches = values.batches?.split(',').map(Number) ?? (full || startup ? [1,4,8] : [1]);
const feeds = JSON.parse(readFileSync('docs/hub-results.json'));
assert(new Set(batches).size === batches.length && batches.every(b =>
  Number.isSafeInteger(b) && b>0 && models.every(m=>feeds[m]?.input_sha256?.[b])),
  'Provide distinct batches with verified inputs for each model');
const rotations = Number(values.rotations ?? (startup ? 2 : 1));
assert(Number.isSafeInteger(rotations) && rotations>0, 'Use a positive number of rotations');
assert.equal(git('branch','--show-current'), 'steelix-bench');
assert.equal(git('status','--porcelain'), '', 'Commit or stash local edits first');
git('fetch','origin','main','steelix-bench');
assert.equal(git('rev-parse','HEAD'), git('rev-parse','origin/steelix-bench'));
const resolve = ref => git('rev-parse','--verify','--end-of-options',ref+'^{commit}');
const path = 'tools/mac/run.json';
const plan = JSON.parse(readFileSync(path));
plan.models = models;
plan.cpu_isa = isa;
plan.repeat = values.repeat ? Date.now() : undefined;
plan.baseline = resolve('origin/main');
plan.candidate = resolve(candidate);
plan.previous = previous ? resolve(previous) : undefined;
plan.full = full;
plan.startup = startup || undefined;
plan.batches = batches;
plan.trials = (previous ? 4 : 3) * rotations;
plan.runs = startup ? 1 : Number(values.runs ?? 5);
assert(Number.isSafeInteger(plan.runs) && plan.runs>0, 'Use a positive number of timed calls');
writeFileSync(path,JSON.stringify(plan,null,2)+'\n');
git('add',path);
assert(git('diff','--cached','--name-only'), 'Same settings. Use --repeat to run again.');
git('commit','-m',(isa==='neon'?'Mac':'Linux')+' CPU '+isa+' comparison for '+plan.candidate.slice(0,10));
git('push','origin','steelix-bench');
const sha = resolve('HEAD');
for (let i=0; i<30; i++) {
  await new Promise(resolve=>setTimeout(resolve,3000));
  const [run] = JSON.parse(gh('run','list','--workflow','mac-cpu.yml','--commit',sha,'--json','databaseId,url'));
  if (!run) continue;
  console.log(run.url);
  // Keep the measurements and raw differences even when accuracy fails.
  execFileSync('gh',['run','watch',String(run.databaseId),'--compact','--interval','15'],{stdio:'inherit'});
  results(run.databaseId);
  process.exit(0);
}
throw Error('No CPU run found for '+sha);
