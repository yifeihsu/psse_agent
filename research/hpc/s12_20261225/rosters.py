"""Deterministic blocking before any policy update. Training sees the IDs only."""
from __future__ import annotations

from collections import Counter, defaultdict
import math

from design import PLAN, SEED, THRESHOLD, RANGES, check, digest


class Shortage(ValueError):
    """A new wave is required, never sample with replacement to fill a hole."""


def tie(*args):
    return digest([SEED, *args])


def quotas(counts, band):
    """Allocate 32 complete quartets closest to the declared case mix, subject to support."""
    capacity = {f: counts.get(f, 0) // 4 for f in PLAN}
    if sum(capacity.values()) < 32:
        raise Shortage(f"{band}: {sum(capacity.values())}/32 quartets available")
    n = sum(PLAN.values())
    q = {f: min(1, capacity[f]) for f in PLAN}
    while sum(q.values()) < 32:
        # Largest deficit minimizes the incremental squared error to target shares.
        f = min((f for f in PLAN if q[f] < capacity[f]),
                key=lambda f: (n * q[f] - 32 * PLAN[f], tie(band, f)))
        q[f] += 1
    return q


def block(eligible, values, band):
    counts = {f: len(keys) for f, keys in eligible.items()}
    q = quotas(counts, band)
    groups = []
    for f in sorted(PLAN, key=lambda f: tie("class", band, f)):
        want = q[f]
        if not want:
            continue
        pool = sorted(eligible[f], key=lambda k: tie("keep", k))
        # Drop a random remainder of at most three, then match neighbors by starting score.
        pool = sorted(pool[:4 * (len(pool) // 4)], key=lambda k: values[k])
        n = len(pool) // 4
        offset = int(tie("offset", f, band), 16) % n
        selected = [(n * j + offset) // want for j in range(want)]
        for j in sorted(selected, key=lambda j: tie("pair", f, band, j)):
            groups.append(pool[4*j:4*j+4])
    result = []
    for b in (0, 1):
        # Alternation balances every family across consecutive rounds to within one.
        half = groups[b::2]
        check(len(half) == 16, "wrong half size")
        cols = [[] for _ in range(4)]
        totals = [0.] * 4
        for g in sorted(half, key=lambda g: (values[g[0]] - values[g[-1]], tie(g))):
            # Greedily offset a higher column total with a lower member of the next quartet.
            order = sorted(range(4), key=lambda c: (-totals[c], tie("tie", g, c)))
            for c, k in zip(order, g):
                cols[c].append(k)
                totals[c] += values[k]
        # Avoid feeding sorted difficulty into the trainer. One common permutation per block.
        slots = sorted(range(16), key=lambda j: tie("order", band, b, j))
        result.append([[col[j] for j in slots] for col in cols])
    return result, q


def build(family, values):
    check(set(values) == set(family) and set(family.values()) <= set(PLAN), "return/label coverage")
    check(all(type(v) in (int, float) and math.isfinite(v) for v in values.values()), "invalid score")
    tables = {"low": defaultdict(list), "high": defaultdict(list)}
    for k, v in values.items():
        tables["low" if v < THRESHOLD else "high"][family[k]].append(k)
    low, ql = block(tables["low"], values, "low")
    high, qh = block(tables["high"], values, "high")
    fresh = [low[b][j] + high[b][j] for j in range(4) for b in range(2)]
    draws = dict(shared8=fresh[:2], wide4=[fresh[i] + fresh[i+2] for i in (0, 1)],
                 repeat8=fresh[:2]*4, fresh8=fresh)
    validate(draws, family, values)
    stats = {}
    for arm, rows in draws.items():
        stats[arm] = [
            dict(unique=len(set(row)), low=sum(values[k] < THRESHOLD for k in row),
                 mean=math.fsum(values[k] for k in row)/len(row),
                 low_mean=math.fsum(values[k] for k in row if values[k] < THRESHOLD)/(len(row)//2),
                 high_mean=math.fsum(values[k] for k in row if values[k] >= THRESHOLD)/(len(row)//2),
                 classes=dict(Counter(family[k] for k in row))) for row in rows]
    return dict(draws=draws, quota=dict(low=ql, high=qh), stats=stats,
                counts={b:{f:len(d.get(f,[])) for f in PLAN} for b,d in tables.items()})


def validate(draws, family, values):
    check(set(draws) == set(RANGES), "missing condition")
    for arm, rows in draws.items():
        k = 4 if arm == "wide4" else 8
        check(len(rows) == RANGES[arm][1], "wrong number of rounds")
        for row in rows:
            check(len(row) == len(set(row)) == 256//k and set(row) <= set(values), "case budget")
            check(sum(values[x] < THRESHOLD for x in row) == 128//k, "stratum imbalance")
    a, b, r, f = (draws[k] for k in ("shared8", "wide4", "repeat8", "fresh8"))
    check(r == a * 4 and f[:2] == a and b == [f[i] + f[i+2] for i in (0,1)], "paired schedule")
    check(len({k for row in f for k in row}) == 256, "unexpected repeats")
    for i, row in enumerate(f):
        for x, y in zip(row, r[i]):
            check(family[x] == family[y] and (values[x] < THRESHOLD) == (values[y] < THRESHOLD),
                  "per-position strata differ")
