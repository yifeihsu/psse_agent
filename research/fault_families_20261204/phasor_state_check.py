"""Are a root's phasors the true state or the estimate of its noisy SCADA vector?

Sum over SCADA channels of ((reading - value implied by the positive-sequence phasors on the operator's model) / sigma)^2.
True-state phasors: about the number of channels (122).  Phasors of the fitted state: about the estimate's own
chi-square (95 degrees of freedom).
"""
import json, sys
import numpy as np
repo, study = sys.argv[1:3]
sys.path.insert(0, repo); sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import cond
from psse_env.minimal.kernel import NumericalKernel
from pypower.makeYbus import makeYbus
kernel = NumericalKernel(derived_case_dir=f"{study}/derived")
out = {}
for suite in sys.argv[3:]:
    for root in json.load(open(suite, encoding="utf-8")):
        family = root["grouping"]["scenario_family"]
        if family not in ("no_error", "telemetry_no_disturbance"):
            continue
        ex = root["execution"]
        state = {"case": ex["case"], "measurements": ex["measurements"], "metadata": ex["metadata"]}
        case = cond.Case(kernel.providers, state)
        seq = case.sequence_voltages()
        v1 = np.array([seq[n][1] for n in case.bus_numbers])
        internal = case.internal
        ybus, yf, yt = makeYbus(internal["baseMVA"], internal["bus"], internal["branch"])
        s_bus = v1 * np.conj(np.asarray(ybus @ v1).ravel())
        f = internal["branch"][:, 0].astype(int); t = internal["branch"][:, 1].astype(int)
        s_f = v1[f] * np.conj(np.asarray(yf @ v1).ravel()); s_t = v1[t] * np.conj(np.asarray(yt @ v1).ravel())
        implied = np.r_[np.abs(v1), s_bus.real, s_bus.imag, s_f.real, s_f.imag, s_t.real, s_t.imag]
        r = (case.z - implied) / case.sigma
        keep = np.ones(len(r), bool); keep[[int(i) for i in case.exact]] = False
        est = kernel.estimate(state)
        out.setdefault(family, []).append((float(np.sum(r[keep] ** 2)), float(est["chi_square"]), int(keep.sum())))
for family, values in out.items():
    a = np.array(values)
    print(f"{family:26s} n {len(a):3d} | sum of squares against the phasors: median {np.median(a[:,0]):.1f} | the estimate's own chi-square: median {np.median(a[:,1]):.1f} | channels compared {int(a[0,2])} | correlation of the two {np.corrcoef(a[:,0], a[:,1])[0,1]:.3f}")
