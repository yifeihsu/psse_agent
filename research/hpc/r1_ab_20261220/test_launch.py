"""Driver, scheduling, GPU isolation, fail-closed barriers, and pairing tests without Slurm."""
import json,os,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch

import design, devices, experiment, report, run_pair, submit
from research.minimal_env import rl_train as rt
from research.minimal_env.gr_configs import TEMPLATE
from design import ARMS


def fake(i,mem):
    return devices.GPU("GPU-00000000-0000-0000-0000-00000000000"+str(i),"NVIDIA H200",mem,i)


class Launch(unittest.TestCase):
    def test_config(self):
        t=design.read(TEMPLATE)
        t.update(advantage_scale="none",initial_adapter=str(design.A41),temperature=1.)
        cfg=experiment.config_objects(t,design.ROOT)
        a,b=[rt.MinimalRLConfig(**cfg[name])for name in ARMS]
        for x in (a,b):
            x.validate()
            self.assertEqual(x.evaluate_every,1)
            self.assertEqual(x.samples_per_root,8)
            self.assertEqual(x.max_actions,16)
        self.assertEqual(b.scalar_training["first_batch_from"],a.output_dir)
        for key in ("initial_adapter","training_suite","development_suite","seed","reward","rows","update"):
            self.assertEqual(getattr(a,key),getattr(b,key))
        self.assertEqual(a.scalar_training["arm"],"A")
        self.assertEqual(b.scalar_training["arm"],"R1-B")
        self.assertFalse(a.fork_settings().enabled)
        self.assertTrue(b.fork_settings().scalar_only)
        b.scalar_training["first_batch_from"]=None
        with self.assertRaises(ValueError):b.validate()

    def test_shards(self):
        for mem,n in ((80000,2),(96000,4),(142000,6),(181000,8)):
            gs=[fake(i,mem) for i in range(2)]
            for op in ["rollout","evaluate"]:
                run=[]
                with patch.object(devices,"_run",side_effect=lambda g,f,k,**kw:run.extend(f(i,k)for i in range(k))),\
                     patch.object(run_pair,"cursor",side_effect=[(1,op),(1,"done")]),patch.object(run_pair,"run_cpu")as finish:
                    run_pair.group(gs,"R1-B",op,1)
                self.assertEqual([a[-1] for a in run],[f"{j}/{n}"for j in range(n)])
                finish.assert_called_once_with(op,"R1-B",1,"finish")

    def test_failure_stops(self):
        with patch.object(devices,"shards",side_effect=RuntimeError("failure")),\
             patch.object(run_pair,"cursor",return_value=(0,"rollout")),patch.object(run_pair,"run_cpu") as close:
            with self.assertRaises(RuntimeError):run_pair.group([],"R1-A","rollout",0)
            close.assert_not_called()

    def test_independent_optimizers(self):
        gs=[fake(i,181000)for i in range(2)]
        calls=[]
        def start(cmd,**kw):
            class Proc:
                pid=10
                def poll(self):return 0
            calls.append((cmd,kw["env"]))
            return Proc()
        with tempfile.TemporaryDirectory()as folder,patch.object(run_pair,"LOG",Path(folder)),\
             patch.dict(os.environ,CUDA_VISIBLE_DEVICES="",SLURM_CPUS_PER_TASK="24"),\
             patch.object(devices.subprocess,"Popen",side_effect=start),\
             patch.object(run_pair,"cursor",side_effect=[(0,"update")]*2+[(0,"evaluate")]*2):
            run_pair.update(gs,0)
        self.assertEqual(len(calls),2)
        for i,(cmd,env)in enumerate(calls):
            self.assertEqual(cmd[-4:],["update",ARMS[i],"0","single"])
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"],gs[i].uuid)
            self.assertEqual(env["OMP_NUM_THREADS"],"12")
            self.assertNotIn("WORLD_SIZE",env)

    def test_recovery_warm_eval_spreads_remaining_306_cases(self):
        for ready in ARMS:
            calls=[]
            def collect(gs,command,**kw):
                calls.extend(command(j,2)for j in range(2))
            with patch.object(devices,"shards",side_effect=collect),\
                 patch.object(run_pair,"cursor",side_effect=[(1,"evaluate" if arm==ready else "update")
                             for arm in ARMS]+[(1,"evaluate")]*3):
                run_pair.update([fake(i,96000)for i in range(2)],1)
            early=calls[ARMS.index(ready)]
            self.assertEqual(early[-4:-1],["evaluate",ready,"1"])
            self.assertEqual(calls[1-ARMS.index(ready)][-1],"single")
            offset,stride=map(int,early[-1].split("/"))
            warm=list(range(offset,306,stride))
            for end in range(len(warm)+1):
                done=set(warm[:end])
                for n in (2,4,6,8):
                    parts=[set(range(j,306,n))-done for j in range(n)]
                    self.assertEqual(set.union(done,*parts),set(range(306)))
                    self.assertEqual(sum(map(len,parts))+len(done),306)
                    load=[sum(map(len,parts[k::2]))for k in range(2)]
                    self.assertLessEqual(abs(load[0]-load[1]),1)
                    self.assertLessEqual(max(map(len,parts))-min(map(len,parts)),2)

    def test_accounting_and_dependencies(self):
        records="12|PREEMPTED|0:0|402|gr111|0|1\n12|COMPLETED|0:0|131|gr011|1|2"
        with patch.object(submit,"output",return_value=records):
            self.assertEqual(submit.account("12")[1],"COMPLETED")
        with patch.object(submit,"add",side_effect=["12","13"])as call,patch.object(submit,"sha",return_value="p"):
            submit.pair(0,"p")
            gpu=call.call_args_list[0].args[2]
            self.assertIn("--gres=gpu:2",gpu)
            self.assertIn("--constraint=a100|h100|h200|rtx6000|b200",gpu)
            self.assertFalse(any("--partition" in z for z in gpu))
            self.assertIn("--dependency=afterany:12",call.call_args_list[1].args[2])

    def test_pairing(self):
        d=report.paired({"x":0,"y":1},{"x":1,"y":0})
        self.assertEqual((d["wins"],d["losses"],d["net"]),(["y"],["x"],0))
        with self.assertRaises(RuntimeError):report.paired({"a":1},{"b":1})
        with self.assertRaises(RuntimeError):report.evaluation([],["a"])

    def test_roster(self):
        plan=design.read(Path(__file__).parent/"draws.json")
        ids=sum(plan["draws"],[])
        self.assertEqual(len(ids),len(set(ids)))
        self.assertEqual(len(ids),64)
        self.assertFalse(set(ids)&set(plan["excluded"]))


if __name__=="__main__":unittest.main()
