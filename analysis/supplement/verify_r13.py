"""R13 post hoc summaries of frozen paired predictions. Python 3.10+, no packages.
Default: verify the stored exports. --write refreshes only r13_*.csv beside this file.
Use evidence/verify.py and supplement/verify_r12.py for independent source checks.
"""
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import median
import argparse
import csv
import io
import random

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "evidence"
SEED, REPS = 20261216, 10000
OUTCOME = ("boundary", "should_change", "local_joint", "all16_joint")
ARMS = ("noB", "B")
RULES = {"0100": "ALL/ALL", "1000": "ANY/ANY"}
# In graphs.csv, keep the b prefix. Slots 9..12 are the four local items.
SLOTS = {"boundary": 10, "should_change": 9, "ordinary_true": 11, "ordinary_false": 12}


def read(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(name, table, write):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=table[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
    path = HERE / ("r13_" + name + ".csv")
    if write:
        path.write_text(out.getvalue(), encoding="utf-8", newline="")
    assert path.read_text(encoding="utf-8") == out.getvalue(), path
    print("PASS", path.name, len(table))


def pct(count, n):
    return str((Decimal(100) * Decimal(str(count)) / n).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def quantile(a, k):
    """Linear interpolation at percentile k/1000, using sorted integer counts."""
    j, r = divmod((len(a)-1) * k, 1000)
    return Decimal(a[j]*(1000-r) + a[j+1]*r) / 1000


def score(row, arm):
    x, y = row[arm], row["gold"]
    assert len(x) == len(y) == 17 and x[0] == y[0] == "b"
    assert set(y[1:]) <= set("01") and set(x[1:]) <= set("01x")
    c, b = (x[i] == y[i] for i in (9, 10))
    return (b, c, b and c, x == y)


def main(write):
    observations = read("graphs.csv")
    cells = {(r["graph"], r["pair"]): r for r in observations}
    graphs = sorted({r["graph"] for r in observations})
    checks = {r["pair"]: r for r in read("pairs.csv")}
    pairs = list(checks)
    g, p = len(graphs), len(pairs)
    assert (g, p) == (64, 12) and len(cells) == len(observations) == g*p
    assert Counter(r[a].count("x") for a in ARMS for r in observations) == {0: 1534, 1: 2}
    scores = {(gr, pr, a): score(cells[gr, pr], a) for gr in graphs for pr in pairs for a in ARMS}

    # The same 12 paired contrasts remain together each time we draw a graph.
    per_graph, per_pair = [], []
    for gr in graphs:
        rec = {"graph": gr}
        for i, m in enumerate(OUTCOME):
            rec[m] = sum(scores[gr, pr, "B"][i] - scores[gr, pr, "noB"][i] for pr in pairs)
        per_graph.append(rec)
    for pr in pairs:
        rec = {"pair": pr}
        for i, m in enumerate(OUTCOME):
            n, b = (sum(scores[gr, pr, a][i] for gr in graphs) for a in ARMS)
            assert (n,b,b-n) == tuple(int(checks[pr][m+"_"+key]) for key in (*ARMS,"delta"))
            rec.update({m+"_noB": n, m+"_B": b, m+"_delta_n": b-n, m+"_pp": pct(b-n,g)})
        per_pair.append(rec)

    rng = random.Random(SEED)
    draws = {m: [] for m in OUTCOME}
    for _ in range(REPS):
        sample = [per_graph[rng.randrange(g)] for _ in range(g)]
        for m in OUTCOME:
            draws[m].append(sum(rec[m] for rec in sample))
    results = []
    for m in OUTCOME:
        n,b = (sum(x[m+"_"+a] for x in per_pair) for a in ARMS)
        diff = [x[m+"_delta_n"] for x in per_pair]
        assert sum(diff) == sum(x[m] for x in per_graph) == b-n
        dist = sorted(draws[m])
        lo,hi = quantile(dist,25),quantile(dist,975)
        rec = dict(metric=m, N=g*p, noB=n, B=b, noB_pct=pct(n,g*p), B_pct=pct(b,g*p),
                   diff_n=b-n, mean_pp=pct(b-n,g*p), median_pp=pct(median(diff),g),
                   up=sum(x>0 for x in diff), tie=diff.count(0), down=sum(x<0 for x in diff),
                   ci_low_units=lo, ci_high_units=hi, ci_low_pp=pct(lo,g*p), ci_high_pp=pct(hi,g*p))
        results.append(rec)
    assert [(x["ci_low_units"],x["ci_high_units"]) for x in results] == [(590,633),(-70,-37),(528,582),(475,526)]
    save("effects", results, write)
    save("pair_effects", per_pair, write)
    save("graph_deltas", per_graph, write)
    # Store a discrete distribution for the mean difference in units of 100/768 pp.
    save("bootstrap_histogram", [dict(metric=m, units=k, replicates=v) for m in OUTCOME
         for k,v in sorted(Counter(draws[m]).items())], write)

    bias = []
    groups = [(name, [pr for pr in pairs if pr.startswith(code+"_")]) for code,name in RULES.items()]
    groups.extend((pr, [pr]) for pr in pairs)
    for group, members in groups:
        assert len(members) == (6 if group in RULES.values() else 1)
        for role, slot in SLOTS.items():
            rows = [cells[gr,pr] for pr in members for gr in graphs]
            gold = {r["gold"][slot] for r in rows}
            assert len(gold) == 1
            item = dict(group=group, role=role, gold=gold.pop(), N=len(rows))
            for a in ARMS:
                cnt = Counter(r[a][slot] for r in rows)
                for key, token in (("true","1"),("false","0"),("invalid","x")):
                    item[a+"_"+key] = cnt[token]
                item[a+"_true_pct"] = pct(cnt["1"], len(rows))
            item["delta_true_pp"] = pct(item["B_true"]-item["noB_true"], len(rows))
            bias.append(item)
    eq = [r for r in bias if r['group']=="1000_direct_43"]
    assert [(r["noB_true"],r["B_true"]) for r in eq] == [(10,58),(1,36),(64,64),(0,0)]
    save("true_rates", bias, write)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Leave assertions enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    main(parser.parse_args().write)
