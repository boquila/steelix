// Run from the steelix-bench checkout after pushing the runtime branch.
import { execFileSync } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import assert from 'node:assert/strict';

const git = (...args) => execFileSync('git', args, {encoding:'utf8'}).trim();
const gh = (...args) => execFileSync('gh', args, {encoding:'utf8'}).trim();
function results(id) {
  assert(/^\d+$/.test(id), 'Expected a numeric run ID');
  const api = 'repos/{owner}/{repo}/actions/';
  const list = JSON.parse(gh('api',api+'runs/'+id+'/artifacts'));
  const artifact = list.artifacts.find(a => a.name === 'mac-cpu.json' && !a.expired);
  assert(artifact, 'No available mac-cpu.json for run '+id);
  // The workflow uploads one unarchived JSON file.
  const raw = gh('api',api+'artifacts/'+artifact.id+'/zip');
  const report = JSON.parse(raw);
  mkdirSync('target',{recursive:true});
  const file = 'target/mac-'+id+'.json';
  writeFileSync(file,raw+'\n');
  console.log(file, report.hardware.cpu, report.config.threads+' threads');
  for (const row of report.cases) {
    console.log(row.model,'batch',row.batch,'· CPU inputs/s ↑  warm median ms ↓');
    const best = Math.max(...Object.values(row.summary).map(s=>s.inputs_s));
    for (const [side,s] of Object.entries(row.summary)) {
      const name = side === 'ort-bench' ? 'ONNX Runtime' : 'Steelix '+side;
      console.log(name.padEnd(18),'#'.repeat(Math.round(s.inputs_s/best*24)).padEnd(24),
        s.inputs_s.toFixed(2),s.warm_ms.toFixed(2)+' ms');
    }
    if (row.summary.candidate) {
      const ratios = Object.entries(row.summary).filter(([side])=>side!=='candidate')
        .map(([side,s])=>(row.summary.candidate.inputs_s/s.inputs_s).toFixed(2)+'× vs '+(side==='ort-bench'?'ONNX Runtime':side));
      console.log('Candidate throughput',ratios.join(', '));
    }
  }
  assert.equal(report.status,'complete',report.error || 'Check output differences in '+file);
}
const args = process.argv.slice(2);
if (args[0] === '--result') {
  results(args[1]);
  process.exit(0);
}
const full = args.includes('--full');
const startup = args.includes('--startup');
const [candidate, previous] = args.filter(a => !['--full','--startup'].includes(a));
assert(candidate && !(full && startup), 'Usage: node tools/mac/try.mjs CANDIDATE [PREVIOUS] [--full | --startup]');
assert.equal(git('branch','--show-current'), 'steelix-bench');
assert.equal(git('status','--porcelain'), '', 'Commit or stash local edits first');
git('fetch','origin','main','steelix-bench');
assert.equal(git('rev-parse','HEAD'), git('rev-parse','origin/steelix-bench'));
const resolve = ref => git('rev-parse','--verify','--end-of-options',ref+'^{commit}');
const path = 'tools/mac/run.json';
const plan = JSON.parse(readFileSync(path));
plan.baseline = resolve('origin/main');
plan.candidate = resolve(candidate);
plan.previous = previous ? resolve(previous) : undefined;
plan.full = full;
plan.startup = startup || undefined;
plan.batches = full ? [1,4,8] : startup ? [4,8] : [1];
plan.trials = (previous ? 4 : 3) * (startup ? 2 : 1);
plan.runs = startup ? 1 : 5;
writeFileSync(path,JSON.stringify(plan,null,2)+'\n');
git('add',path);
assert(git('diff','--cached','--name-only'), 'Same inputs. Use Re-run all jobs on the previous Mac CPU run.');
git('commit','-m','Mac CPU comparison for '+plan.candidate.slice(0,10));
git('push','origin','steelix-bench');
const sha = resolve('HEAD');
for (let i=0; i<30; i++) {
  await new Promise(resolve=>setTimeout(resolve,3000));
  const [run] = JSON.parse(gh('run','list','--workflow','mac-cpu.yml','--commit',sha,'--json','databaseId,url'));
  if (!run) continue;
  console.log(run.url);
  execFileSync('gh',['run','watch',String(run.databaseId),'--exit-status','--compact','--interval','15'],{stdio:'inherit'});
  results(run.databaseId);
  process.exit(0);
}
throw Error('No Mac run found for '+sha);
