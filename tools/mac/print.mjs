export function printCase(row, config) {
  const entries = Object.entries(row.summary);
  const label = side => side === 'ort-bench' ? 'ONNX Runtime auto' :
    'Steelix '+side+' '+(row.trials[side]?.[0]?.cpu_isa || '');
  const bar = (value,best) => '#'.repeat(Math.round(value/best*20)).padEnd(20);
  console.log(row.model,'batch',row.batch,'· CPU',config.threads,'threads');
  if (config.startup) {
    for (const [key,title,unit] of [['load_ms','Median load ms ↓',1],['peak_rss_bytes','Median peak RAM MiB ↓',1048576]]) {
      console.log(title);
      const max = Math.max(...entries.map(([,s])=>s[key]));
      for (const [side,s] of entries)
        console.log(label(side).padEnd(18),bar(s[key],max),(s[key]/unit).toFixed(2));
    }
    return;
  }
  console.log('CPU inputs/s ↑  warm median ms ↓');
  const best = Math.max(...entries.map(([,s])=>s.inputs_s));
  for (const [side,s] of entries)
    console.log(label(side).padEnd(18),bar(s.inputs_s,best),s.inputs_s.toFixed(2),s.warm_ms.toFixed(2)+' ms');
  if (row.summary.candidate) {
    const ratios = entries.filter(([side])=>side!=='candidate')
      .map(([side,s])=>(row.summary.candidate.inputs_s/s.inputs_s).toFixed(2)+'× vs '+label(side));
    console.log('Candidate throughput',ratios.join(', '));
  }
}
