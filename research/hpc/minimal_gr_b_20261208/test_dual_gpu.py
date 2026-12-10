"""Run with python3 -m unittest research.hpc.minimal_gr_b_20261208.test_dual_gpu on Linux.

No scheduler, model, GPU or SSH access is required. All subprocesses use a tiny
local driver and a fake CUDA inventory, including a deliberately remapped host.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from research.hpc.minimal_gr_b_20261208 import dual_gpu as gpu

A = "GPU-11111111-1111-1111-1111-111111111111"
B = "GPU-22222222-2222-2222-2222-222222222222"
C = "GPU-33333333-3333-3333-3333-333333333333"

TORCH = """
import os, types
token = os.environ['CUDA_VISIBLE_DEVICES']
assert token and ',' not in token
class cuda:
    @staticmethod
    def device_count():
        return int(os.getenv('FAKE_COUNT',1))
    @staticmethod
    def get_device_properties(i):
        assert i == 0
        u = {'5': os.environ['B'], '7': os.environ['A']}.get(token,token)
        return types.SimpleNamespace(uuid=u[4:],name='Mock '+u,total_memory=97887*2**20)
"""

DRIVER = """
import os,json,sys,time
from pathlib import Path
p=Path(os.environ['TEST_WORK'])
assert __name__=='__main__'
assert sys.argv[1:3]==['--config',str(p/'frozen.json')]
assert sys.argv[3]=='--phase'
assert os.environ['PSSE_GR_PREFIX_CACHE']==os.environ['PSSE_GR_CACHE_FROZEN']=='0'
assert os.environ['MKL_NUM_THREADS']==os.environ['OMP_NUM_THREADS']
shard=sys.argv[6] if '--shard' in sys.argv else 'single'
slot=shard.split('/')[0]
case_ids=[]
if slot!='single':
    i,n=map(int,shard.split('/'))
    case_ids=list(range(i,32 if sys.argv[4]=='rollout' else 300,n))
else:
    # Closure may only run once all siblings have finished writing.
    assert all((p/(z.name+'.done')).exists() for z in p.glob('*.start'))
(p/(slot+'.start')).write_text(json.dumps(dict(token=os.environ['CUDA_VISIBLE_DEVICES'],
    omp=int(os.environ['OMP_NUM_THREADS']),phase=sys.argv[4],ids=case_ids,pid=os.getpid())))
if os.getenv('FAIL') and slot=='1':
    end=time.monotonic()+5
    while not (p/'0.start').exists() and time.monotonic()<end:time.sleep(.01)
    raise SystemExit(17)
if os.getenv('HANG') or (os.getenv('FAIL') and slot=='0'):time.sleep(30)
(p/(slot+'.start.done')).touch()
"""


class Counts(unittest.TestCase):
    def test_hardware_sizes_and_cap(self):
        with patch.dict(os.environ, GR_MAX_WORKERS_PER_GPU="4"):
            for phase in ("rollout", "evaluate"):
                self.assertEqual([gpu.workers_per_gpu(m, phase)
                                  for m in (81559, 89999, 90000, 97887, 143771, 183359, 400000)],
                                 [1, 1, 2, 2, 3, 4, 4])
            self.assertEqual(gpu.workers_per_gpu(120000, "rollout"), 2)
            self.assertEqual(gpu.workers_per_gpu(120000, "rollout", beam=False), 3)
            self.assertEqual(gpu.workers_per_gpu(156000, "rollout", beam=False), 4)
            self.assertEqual(gpu.workers_per_gpu(89999, "rollout", beam=False), 1)
            self.assertEqual(gpu.workers_per_gpu(120000, "evaluate"), 3)
            os.environ["GR_MAX_WORKERS_PER_GPU"] = "2"
            self.assertEqual(gpu.workers_per_gpu(156000, "rollout", beam=False), 2)
            self.assertEqual(gpu.workers_per_gpu(183359, "evaluate"), 2)
            os.environ["GR_MAX_WORKERS_PER_GPU"] = "0"
            with self.assertRaises(ValueError):
                gpu.workers_per_gpu(183359, "rollout")


@unittest.skipUnless(sys.platform.startswith("linux"), "requires Linux process groups and executable fake nvidia-smi")
class Isolation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        p = self.p = Path(tmp.name)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(p)
        mod = p / "research/minimal_env"
        mod.mkdir(parents=True)
        for d in (mod, mod.parent):
            (d / "__init__.py").touch()
        (mod / "rl_train.py").write_text(DRIVER)
        (p / "torch.py").write_text(TORCH)
        smi = p / "nvidia-smi"
        smi.write_text(
            '#!/bin/sh\ncase "$1" in\n'
            '--query-gpu=index) printf "5\\n7\\n"; if [ "$EXTRA" = 1 ]; then echo 3; fi ;;\n'
            '--query-gpu=uuid,memory.total) printf "%s, 143771\\n%s, 97887\\n%s, 24000\\n" "$A" "$B" "$C" ;;\n'
            '*) exit 1;;\nesac\n'
        )
        smi.chmod(0o755)
        env = patch.dict(os.environ, TEST_WORK=str(p), PATH=str(p)+os.pathsep+os.environ["PATH"],
                         PYTHONPATH=str(p)+os.pathsep+str(Path(gpu.__file__).parent),
                         CUDA_VISIBLE_DEVICES="", GR_ALLOCATED_DEVICES="5,7", A=A, B=B, C=C,
                         SLURM_JOB_ID="mock", SLURM_CPUS_PER_TASK="24", GR_MAX_WORKERS_PER_GPU="4",
                         PSSE_GR_PREFIX_CACHE="1", PSSE_GR_CACHE_FROZEN="1", PYTHONDONTWRITEBYTECODE="1")
        env.start()
        self.addCleanup(env.stop)
        for key in ("FAIL", "HANG", "EXTRA", "FAKE_COUNT"):
            os.environ.pop(key, None)

    def launch(self, allocation, phase, **options):
        gpu.run_phase(allocation, self.p/'frozen.json', 3, phase, self.p/'logs', **options)

    def reset_events(self):
        for f in self.p.glob("*.start*"):
            f.unlink()

    def test_discovery_uses_physical_uuids_and_smaller_allocated_memory(self):
        self.assertEqual(gpu.discover(), gpu.Allocation(("5", "7"), 97887, (B, A)))
        os.environ["GR_ALLOCATED_DEVICES"] = ""
        self.assertEqual(gpu.discover().devices, ("5", "7"))
        os.environ["EXTRA"] = "1"
        with self.assertRaises(RuntimeError):
            gpu.discover()
        for tokens in ("5", "5,5", "5,7,3", "5,", "5,"+B):
            os.environ["GR_ALLOCATED_DEVICES"] = tokens
            with self.assertRaises(RuntimeError):
                gpu.discover()
        os.environ["GR_ALLOCATED_DEVICES"] = A+","+B
        self.assertEqual(gpu.discover().uuids, (A,B))

    def test_round_robin_coverage_thread_counts_closure_and_logging(self):
        for m, n, phase, options in ((81559,2,"rollout",{}),(97887,4,"evaluate",{}),
                                     (143771,6,"rollout",{}),(183359,8,"evaluate",{}),
                                     (120000,6,"rollout",dict(beam=False))):
            self.reset_events()
            a = gpu.Allocation(("5","7"),m,(B,A))
            self.launch(a, phase, **options)
            seen=[]
            for j in range(n):
                record = json.loads((self.p/f"{j}.start").read_text())
                self.assertEqual((record['token'],record['omp'],record['phase']), (a.devices[j%2],24//n,phase))
                seen.extend(record['ids'])
                log = self.p/'logs'/f"mock-round003-{phase}-{j}of{n}.log"
                # Repeated phase/shard combinations append to the same log.
                entry = json.loads(log.read_text().splitlines()[-1])
                self.assertEqual((entry['pid'],entry['uuid'],entry['device_count'],entry['shard']),
                                 (record['pid'],a.uuids[j%2],1,f"{j}/{n}"))
            self.assertEqual(sorted(seen),list(range(32 if phase=="rollout" else 300)))
            close=json.loads((self.p/'single.start').read_text())
            self.assertEqual((close['token'],close['omp']),('5',16))

    def test_preflight_and_recheck_are_verified_singletons(self):
        script = self.p / 'audit smoke.py'
        script.write_text("""
import os, sys, torch
from pathlib import Path
assert __name__ == '__main__'
assert Path(sys.argv[0]).resolve() == Path(__file__).resolve()
assert os.environ['CUDA_VISIBLE_DEVICES'] == '5' and torch.cuda.device_count() == 1
assert os.environ['OMP_NUM_THREADS'] == os.environ['MKL_NUM_THREADS'] == '16'
assert os.environ['PSSE_GR_PREFIX_CACHE'] == os.environ['PSSE_GR_CACHE_FROZEN'] == '0'
Path('audit-started').write_text(sys.argv[1])
if sys.argv[1] == 'recheck':
    raise SystemExit(19)
""")
        a = gpu.Allocation(("5", "7"), 97887, (B, A))
        gpu.run_preflight(a, script)
        self.assertEqual((self.p / 'audit-started').read_text(), 'preflight')
        with self.assertRaises(subprocess.CalledProcessError) as failure:
            gpu.run_preflight(a, script, 'recheck')
        self.assertEqual(failure.exception.returncode, 19)
        self.assertEqual((self.p / 'audit-started').read_text(), 'recheck')
        (self.p / 'audit-started').unlink()
        with self.assertRaises(subprocess.CalledProcessError):
            gpu.run_preflight(gpu.Allocation(("5", "7"), 97887, (A, B)), script)
        self.assertFalse((self.p / 'audit-started').exists())

    def test_singletons_and_wrong_mapping(self):
        a = gpu.Allocation((B,A),97887,(B,A))
        for phase in ("baseline","update"):
            self.reset_events()
            self.launch(a,phase)
            self.assertEqual(len(list(self.p.glob('*.start'))),1)
            row=json.loads((self.p/'single.start').read_text())
            self.assertEqual((row['token'],row['omp'],row['phase']),(B,16,phase))
        self.reset_events()
        with self.assertRaises(RuntimeError):
            self.launch(gpu.Allocation(("5","7"),97887,(A,B)),"update")
        os.environ['FAKE_COUNT']='2'
        with self.assertRaises(RuntimeError):
            self.launch(a,"update")
        self.assertFalse((self.p/'single.start').exists())

    def test_failing_later_shard_stops_hung_sibling_and_blocks_close(self):
        os.environ['FAIL']='1'
        start=time.monotonic()
        with self.assertRaisesRegex(RuntimeError,'exited 17'):
            self.launch(gpu.Allocation(("5","7"),97887,(B,A)),"rollout")
        self.assertLess(time.monotonic()-start,15)
        self.assertFalse((self.p/'single.start').exists())
        pid=json.loads((self.p/'0.start').read_text())['pid']
        with self.assertRaises(ProcessLookupError):
            os.kill(pid,0)

    def test_termination_stops_workers_without_closure(self):
        os.environ['HANG']='1'
        cmd = ("import dual_gpu as g,os; from pathlib import Path; "
               "p=Path(os.environ['TEST_WORK']); g.run_phase(g.discover(),p/'frozen.json',3,'evaluate',p/'logs')")
        proc=subprocess.Popen([sys.executable,'-c',cmd],cwd=self.p)
        try:
            end=time.monotonic()+10
            while len(list(self.p.glob('*.start')))<4 and time.monotonic()<end:
                time.sleep(.02)
            self.assertEqual(len(list(self.p.glob('*.start'))),4)
            proc.terminate()
            self.assertEqual(proc.wait(timeout=10),143)
            self.assertFalse((self.p/'single.start').exists())
            for f in self.p.glob('*.start'):
                with self.assertRaises(ProcessLookupError):
                    os.kill(json.loads(f.read_text())['pid'],0)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=10)


if __name__ == "__main__":
    unittest.main()
