"""Local Linux dry run with two fake GPUs and a deliberately busy G-R sibling."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from research.hpc.minimal_gr_b_20261208 import test_dual_gpu as devices

HERE = Path(__file__).resolve().parent
BASE = "/scratch/yx3882/minimal_gr_b_20261208"

AUDIT = """
import json,os,sys
from pathlib import Path
p=Path(os.environ["A_AUDIT"])
if sys.argv[1]=='state':
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    print((p/'phase').read_text() if (p/'phase').exists() else '0 baseline')
else:
    assert os.environ['CUDA_VISIBLE_DEVICES']=='5' and os.environ['OMP_NUM_THREADS']=='16'
    if sys.argv[1]=='preflight':
        for n in ('preflight.json','driver_check.json'):(p/n).write_text('{}')
    else:(p/'checked').touch()
"""

DRIVER = """
import os,sys
from pathlib import Path
p=Path(os.environ['A_AUDIT'])
assert (p/'checked').exists()
assert sys.argv[1:3]==['--config',os.environ['CFG']] and sys.argv[3]=='--phase'
i,phase=((p/'phase').read_text() if (p/'phase').exists() else '0 baseline').split()
assert phase==sys.argv[4]
assert os.environ['PSSE_GR_PREFIX_CACHE']==os.environ['PSSE_GR_CACHE_FROZEN']=='0'
gpu=os.environ['CUDA_VISIBLE_DEVICES']
t=os.environ['OMP_NUM_THREADS']
assert t==os.environ['MKL_NUM_THREADS']
if '--shard' in sys.argv:
    j,n=map(int,sys.argv[6].split('/'))
    assert phase in ('rollout','evaluate') and n==6
    assert gpu==('5' if j%2==0 else '7') and t=='4'
    (p/f'{i}-{phase}-{j}').touch()
else:
    assert gpu=='5' and t=='16'
    if phase in ('rollout','evaluate'):
        assert all((p/f'{i}-{phase}-{j}').exists() for j in range(6))
    stage={'baseline':'rollout','rollout':'update','update':'evaluate','evaluate':'rollout'}[phase]
    (p/'phase').write_text(f"{int(i)+(phase=='evaluate')} {stage}")
"""


class ScreenedLaunch(unittest.TestCase):
    def test_config_exact_delta_and_resources(self):
        expected = json.loads((HERE/'G-R.json').read_text())
        expected['output_dir'] = BASE + '/out/seed_20261202/A'
        expected['forks'] = {'enabled': False}
        expected['scalar_training']['arm'] = 'A'
        del expected['scalar_training']['improve_ratio']
        self.assertIsNone(expected['scalar_training']['first_batch_from'])
        self.assertEqual((HERE/'A.json').read_text(), json.dumps(expected, indent=2)+'\n')
        script = (HERE/'train_screened_a.sbatch').read_text()
        for option in ('constraint=h200|rtx6000|b200','gres=gpu:2','cpus-per-task=24','mem=192G'):
            self.assertIn('#SBATCH --'+option,script)
        self.assertNotIn('--partition',script)

    @unittest.skipUnless(sys.platform.startswith('linux'), 'requires Bash and flock')
    def test_independent_six_round_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = Path(tmp)
            src = w/'source_A'
            cell = src/'research/hpc/minimal_gr_b_20261208'
            cell.mkdir(parents=True)
            audit = w/'audit/screened_A'
            audit.mkdir(parents=True)
            original = w/'out/seed_20261202/G-R'
            original.mkdir(parents=True)
            (original/'manifest.json').write_text('untouched')
            for n in ('screened_a_env.sh','check_screened_a.sbatch','submit_screened_a.sh',
                      'train_screened_a.sbatch','dual_gpu.py','screened_a_runtime.py',
                      'round6_runtime.py','round6_audit.py','A.json','G-R.json'):
                text = (HERE/n).read_text().replace(BASE, tmp).replace(
                    '/scratch/yx3882/.conda/envs/gemma4_research_5104/bin/python',sys.executable)
                (cell/n).write_text(text)
            (cell/'screened_a_audit.py').write_text(AUDIT)
            (src/'torch.py').write_text(devices.TORCH)
            mod=src/'research/minimal_env'
            mod.mkdir()
            (mod/'rl_train.py').write_text(DRIVER)
            (mod/'__init__.py').touch()
            (mod.parent/'__init__.py').touch()
            def stub(name, body):
                f=w/name
                f.write_text('#!/bin/bash\nset -eu\n'+body+'\n')
                f.chmod(0o755)
            stub('squeue','[[ "$*" == *"-n grB25-A "* ]] || exit 2')
            stub('sacct','echo "COMPLETED|0:0"')
            stub('sbatch','echo "$*" >> "$A_AUDIT/jobs"; wc -l < "$A_AUDIT/jobs"')
            stub('git','echo mock')
            stub('nvidia-smi', '''case "$1" in
 --query-gpu=uuid,memory.total) printf '%s, 120000\\n%s, 120000\\n' "$A" "$B";;
 --query-gpu=uuid,name,*) printf '%s, Mock, 1200, 120000, 71\\n%s, Mock, 1100, 120000, 72\\n' "$A" "$B";;
 --query-compute-apps=*) exit 0;;
 *) exit 9;;
esac''')
            env=dict(os.environ,PATH=tmp+':'+os.environ['PATH'],A=devices.A,B=devices.B,
                     USER='test',SLURM_JOB_ID='1',SLURM_CPUS_PER_TASK='24',SLURM_GPUS_ON_NODE='2',
                     GR_MAX_WORKERS_PER_GPU='4',SLURM_TMPDIR=tmp,CUDA_VISIBLE_DEVICES='5,7')
            def call(script,*args,ok=True,**extra):
                proc=subprocess.run(['bash',str(cell/script),*args],env=dict(env,**extra),
                                    text=True,capture_output=True,timeout=120)
                self.assertEqual(proc.returncode==0,ok,proc.stdout+proc.stderr)
            (audit/'check.id').write_text('123')
            call('submit_screened_a.sh',ok=False)
            call('check_screened_a.sbatch',CUDA_VISIBLE_DEVICES='5')
            call('submit_screened_a.sh')
            call('submit_screened_a.sh',ok=False)
            jobs=(audit/'jobs').read_text().splitlines()
            self.assertEqual(len(jobs),6)
            self.assertIn('afternotok:1:2:3:4:5',jobs[-1])
            call('train_screened_a.sbatch','first')
            self.assertEqual((audit/'phase').read_text(),'6 rollout')
            self.assertEqual(len(list(audit.glob('*-rollout-*'))),36)
            self.assertEqual(len(list(audit.glob('*-evaluate-*'))),36)
            self.assertEqual((original/'manifest.json').read_text(),'untouched')
            self.assertFalse((w/'audit/launch_round6').exists())


if __name__=='__main__':
    unittest.main()
