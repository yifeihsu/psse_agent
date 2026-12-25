"""Independent acceptance of the frozen inputs immediately before requesting any GPU."""
from design import ROOT, ARMS, read, sha, save, check, THRESHOLD, pin_model
import rosters


def main():
    pin_model()
    spec = read(ROOT/"protocol.json")
    for path,h in spec["files"].items():
        check(sha(path)==h, path)
    audit = read(ROOT/"audit/rosters.json")
    chosen = audit["selected"]
    family = {k:x["family"] for k,x in chosen.items()}
    scores = {k:x["initial"] for k,x in chosen.items()}
    check(len(chosen)==256 and sum(v<THRESHOLD for v in scores.values())==128,"unbalanced roster")
    rosters.validate(spec["draws"],family,scores)
    checks = {}
    for name in ARMS:
        p = ROOT/"audit"/(name+".driver-check.log")
        result = read(p)
        check(result["ok"] and result["development_cases"] == 306 and result["training_cases"] == 256
              and result["episodes_per_iteration"] == 256 and result["evaluate_every"] == 1
              and result["cases_drawn_for_the_first_iteration"] == len(spec["draws"][name][0])
              and result["scalar_training"]["ordered_draws"] == spec["draws"][name]
              and read(ROOT/(name+".json"))["scalar_training"]["ordered_draws"] == spec["draws"][name],
              "driver check or schedule failed for "+name)
        checks[name] = sha(p)
    save(ROOT/"audit/ready.json",dict(protocol=sha(ROOT/"protocol.json"),checks=checks))
    print("ALL_CHECKS_PASSED",sha(ROOT/"protocol.json"),flush=True)


if __name__=="__main__":
    main()
