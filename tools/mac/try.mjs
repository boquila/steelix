// Run from the steelix-bench checkout after pushing the runtime branch.
import { execFileSync } from 'node:child_process';
import { readFileSync, writeFileSync } from 'node:fs';
import assert from 'node:assert/strict';

const git = (...args) => execFileSync('git', args, {encoding:'utf8'}).trim();
const gh = (...args) => execFileSync('gh', args, {encoding:'utf8'}).trim();
const args = process.argv.slice(2);
const full = args.includes('--full');
const [candidate, previous] = args.filter(a => a !== '--full');
assert(candidate, 'Usage: node tools/mac/try.mjs CANDIDATE [PREVIOUS] [--full]');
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
plan.batches = full ? [1,4,8] : [1];
plan.trials = previous ? 4 : 3;
plan.runs = 5;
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
  const log = gh('run','view',String(run.databaseId),'--log');
  for (const line of log.split('\n')) if (line.includes('Compare Steelix revisions') && /batch |inputs\/s| ms$/.test(line)) console.log(line.split('Z ').at(-1));
  process.exit(0);
}
throw Error('No Mac run found for '+sha);
