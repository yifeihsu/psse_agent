"""Linux integration smoke. All paths, commands, records and devices are temporary."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

from research.hpc.minimal_gr_b_20261208 import test_round6_audit as fixtures, test_dual_gpu as devices

HERE = Path(__file__).resolve().parent
REMOTE = "/scratch/yx3882/minimal_gr_b_20261208"
FAKE_DRIVER = r"""
import json, os, sys
from pathlib import Path
r=Path(os.environ['WORK'])/'out/seed_20261202/G-R'
def read(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x))
m=read(r/'manifest.json')
i=m['iteration'];phase=m['phase'];d=r/('iteration_%03d'%i);d.mkdir(exist_ok=True)
assert 3<=i<=5 and sys.argv[4]==phase
shard=sys.argv[6] if '--shard' in sys.argv else None
assert os.environ['CUDA_VISIBLE_DEVICES']==('7' if shard and int(shard.split('/')[0])%2 else '5')
assert os.environ['OMP_NUM_THREADS']==os.environ['MKL_NUM_THREADS']==('6' if shard else '16')
assert os.environ['PSSE_GR_PREFIX_CACHE']==os.environ['PSSE_GR_CACHE_FROZEN']=='0'
if shard:
 assert phase in ('rollout','evaluate')
 (d/(phase+shard[0])).touch()
 sys.exit(0)
if phase!='update':assert all((d/(phase+str(s))).exists() for s in range(4))
if phase=='rollout':
 from hashlib import sha256
 roots=[f'r{i}_{j}' for j in range(32)]
 save(d/'roots.json',roots)
 x=dict(roots=roots)
 save(d/'paired_context.json',dict(x,sha256=sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()))
 m['phase']='update'
elif phase=='update':
 prev=r/('iteration_%03d'%(i-1))
 adapter=d/'adapter';adapter.mkdir()
 for f in [adapter/'adapter_config.json',adapter/'adapter_model.safetensors',d/'optimizer.pt']:save(f,{})
 save(d/'update_report.json',dict(iteration=i,adapter_in=m['current_adapter'],adapter_out=str(adapter),
      integrity=dict(ok=True),counterfactual=dict(weights=read(r/'calibration.json')['weights']),
      optimizer=dict(steps_before=8*i-7,steps_after=8*i+1,carried_from=str(prev/'optimizer.pt'))))
 m['phase']='evaluate'
else:
 adapter=str(d/'adapter')
 save(d/'evaluation.json',dict(read(r/'baseline/evaluation.json'),iteration=i,adapter=adapter))
 m['history'].append(dict(iteration=i,adapter=adapter))
 m.update(current_adapter=adapter,iteration=i+1,phase='rollout')
save(r/'manifest.json',m)
"""

@unittest.skipUnless(sys.platform.startswith("linux"), "uses Bash, flock and fake Linux scheduler commands")
class Launcher(unittest.TestCase):
    def test_stage_release_and_three_rounds(self):
        self.exercise(staged=True)

    def test_direct_admission_and_three_rounds(self):
        self.exercise(staged=False)

    def exercise(self, staged):
        fixture = fixtures.AuditTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        w, src, cell = fixture.work, fixture.src, fixture.cell
        # The fixture gets a new preflight ancestor with a stand-in driver.
        (src/'torch.py').write_text(devices.TORCH)
        (src/'research/minimal_env/rl_train.py').write_text(FAKE_DRIVER)
        for p in [src/'research',src/'research/minimal_env']:
            (p/'__init__.py').touch()
        base = fixture.commit()
        meta = json.loads(fixture.preflight.read_text())
        meta.pop('sha256')
        fixtures.signed(fixture.preflight,dict(meta,commit=base))
        for name in ('dual_gpu.py','round6_audit.py','round6_runtime.py','round6_env.sh',
                     'submit_round6_2gpu.sh','train_round6_2gpu.sbatch'):
            body=(HERE/name).read_text().replace(REMOTE,str(w)).replace(
                '/scratch/yx3882/.conda/envs/gemma4_research_5104/bin/python',sys.executable)
            (cell/name).write_text(body)
        fixture.commit()
        def stub(name,body):
            f=w/name
            f.write_text('#!/bin/bash\nset -eu\n'+body+'\n')
            f.chmod(0o755)
        stub('squeue','if [[ "$*" == *grB41-GR* && -e "$WORK/busy" ]]; then echo "7 RUNNING"; fi')
        stub('sbatch',r'''test -z "${CUDA_VISIBLE_DEVICES+x}"
echo "$*" >> "$WORK/submissions"
wc -l < "$WORK/submissions"''')
        stub('scontrol','''if [[ $1 == show ]]; then
 echo "JobName=grB25-GR JobState=PENDING Command=$CELL/train_round6_2gpu.sbatch"
else
 test "$*" = "release 1"; touch "$WORK/released"
fi''')
        stub('nvidia-smi','''case "$1" in
 --query-gpu=uuid,memory.total) printf '%s, 97887\\n%s, 97887\\n' "$A" "$B";;
 --query-gpu=uuid,name,*) printf '%s, Mock, 1200, 97887, 71\\n%s, Mock, 1100, 97887, 72\\n' "$A" "$B";;
 --query-compute-apps=*) printf '%s, 111, 1100\\n%s, 222, 1200\\n' "$A" "$B";;
 *) exit 9;;
esac''')
        env=dict(os.environ,PATH=str(w)+':'+os.environ['PATH'],A=devices.A,B=devices.B,
                 USER='test',CUDA_VISIBLE_DEVICES='5,7',SLURM_JOB_ID='1',SLURM_CPUS_PER_TASK='24',
                 SLURM_GPUS_ON_NODE='2',GR_MAX_WORKERS_PER_GPU='4',PYTHONDONTWRITEBYTECODE='1')
        def call(script,*args,ok=True):
            proc=subprocess.run(['bash',str(cell/script),*args],env=env,text=True,
                                capture_output=True,timeout=90)
            self.assertEqual(proc.returncode==0,ok,proc.stdout+proc.stderr)
            return proc.stdout
        submit='submit_round6_2gpu.sh'
        (w/'busy').touch()
        if staged:
            call(submit,'--stage')
        else:
            call(submit,ok=False)
            (w/'busy').unlink()
            call(submit)
        jobs=(w/'submissions').read_text().splitlines()
        self.assertEqual(len(jobs),6)
        self.assertEqual('--hold' in jobs[0],staged)
        self.assertIn('afternotok:1:2:3:4:5',jobs[-1])
        if staged:
            call(submit,'--release',ok=False)
            self.assertFalse((w/'released').exists())
            (w/'busy').unlink()
            call(submit,'--release')
            self.assertTrue((w/'released').exists())
        else:
            self.assertFalse((w/'released').exists())
        log=call('train_round6_2gpu.sbatch','first')
        self.assertIn('Verified +25, +33 and +41',log)
        fixture.invoke('6 rollout')
        attempt=next((w/'audit/launch_round6').glob('1-0-*'))
        sample=json.loads((attempt/'gpu.jsonl').read_text().splitlines()[0])
        self.assertEqual(set(sample['devices']),{devices.A,devices.B})
        self.assertEqual(len(list(attempt.glob('*.log'))),24)
        call(submit)
        self.assertEqual((w/'submissions').read_text().splitlines(),jobs)

if __name__=='__main__':
    unittest.main()
