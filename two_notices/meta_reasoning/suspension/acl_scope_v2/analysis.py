"""ACL scope V2 locked analysis. Pure standard library; never import a model.

All output probabilities are fractions on [0,1]. Missing infrastructure data
block inference. Model format errors are observed wrong, not missing.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


BLOCKS = tuple(f"{i:02}" for i in range(1, 9))
HISTORIES = ("0100", "1000")
HELD = ("4x3", "3x5")
LAYERS = {"4x4": 8, "4x3": 16, "3x5": 16, "nested": 8}
OLD = ("B0", "N0I", "N0O")
NEW = ("N1I", "N1O")
FULL = ("FP", "FQ")
NOTICES = OLD + NEW + FULL + ("R",)
XY = ("X", "Y")
FOUR = XY + ("K", "Z")
ROLES = FOUR + ("T", "F0")
SAMPLES = {"pre": 1248, "base": 128, "U_eval": 3904, "D_eval": 3904}
TOTAL = len(BLOCKS)*len(HISTORIES)*sum(SAMPLES.values())
NAMES = ("局部通知四答", "两历史各提升超过10点", "改变与保持八答", "英语两种顺序", "跨层组合")
PANEL_SIZES = dict(main=2304, policy=768, transform=384, nested=128, fit=192, explicit=128)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def direct(text):
    require(isinstance(text, str), "text must be a string")
    return {"true": 1, "false": 0}.get(text.replace("\r\n", "\n").strip())


def binom_tail(k, p, n=8):
    return sum(math.comb(n, j) * p**j * (1-p)**(n-j) for j in range(k, n+1))


def lower_cp(k, alpha, n=8):
    if not k:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(70):
        m = (lo + hi) / 2
        if binom_tail(k, m, n) < alpha:
            lo = m
        else:
            hi = m
    return lo


def kl(r, q):
    if r == q:
        return 0.
    if q == 1 or q == 0:
        return math.inf
    return ((r * math.log(r/q) if r else 0.) +
            ((1-r)*math.log((1-r)/(1-q)) if r < 1 else 0.))


def loss_check(count, n, descriptive=False):
    require(0 <= count <= n and n > 0, "invalid gross loss counts")
    r = count/n
    result = dict(n_families=n, families_with_loss=count, gross_rate=r,
                  upper_999=None, excludes_5pct=None)
    if not descriptive:
        lo, hi = r, 1.0
        for _ in range(70):
            m = (lo + hi)/2
            if n * kl(r, m) < math.log(1000):
                lo = m
            else:
                hi = m
        result.update(upper_999=hi, excludes_5pct=r < .05 and n * kl(r, .05) > math.log(1000))
    return result


def gate_events(effect):
    """effect[history][(layer,metric)] has actual paired counts, not rounded rates."""
    by_h = []
    for h in HISTORIES:
        e = effect[h]
        s, w = e["held", "S"], e["held", "scope8"]
        p, n = e["held", "policy8"], e["nested", "scope8"]
        by_h.append((s["net"] > 0, s["net"] >= 4,
                     w["net"] > 0 and all(e[l, "scope8"]["after"] >= 12 for l in HELD),
                     p["net"] > 0 and p["after"] >= 16, n["net"] > 0 and n["after"] >= 6))
    return tuple(map(all, zip(*by_h)))


def gate_tests(events, reviewed=False, descriptive=False):
    require(len(events) == 8 and all(len(e) == 5 for e in events), "need 8 full 5-event vectors")
    result, stopped = [], False
    for i, wins in enumerate(zip(*events)):
        k = sum(wins)
        reason = ("independence_unverified" if descriptive else
                  "unreviewed_language" if i >= 3 and not reviewed else
                  "preceding_test_failed" if stopped else "")
        row = dict(index=i+1, name=NAMES[i], wins=k, total=8, p=None, passed=None,
                   status="descriptive" if reason else "tested", reason=reason)
        if not reason:
            p = binom_tail(k, .5)
            row.update(p=p, passed=p <= .04)
            stopped = not row["passed"]
            if not i:
                row.update(lower_96=lower_cp(k, .04),
                           interval_95=[lower_cp(k, .025), 1-lower_cp(8-k, .025)])
        result.append(row)
    return result


@dataclass(frozen=True)
class Obs:
    id: str
    family: str
    panel: str
    layer: str
    condition: str
    role: str
    variant: str
    target: int
    digest: str
    pred: int | None
    scene: str = ""
    wording: str = ""
    present: bool = True

    @property
    def ok(self):
        return int(self.present and self.pred == self.target)


def read_rows(filename, prediction=False):
    seen, digest = {}, hashlib.sha256()
    with filename.open("rb") as f:
        for i, line in enumerate(f, 1):
            digest.update(line)
            row = json.loads(line)
            rid = row["id"]
            require(isinstance(rid, str) and rid and rid not in seen, f"{filename}:{i} duplicate/missing id")
            if prediction:
                p = direct(row["text"])
                claimed = row["prediction"]
                require((claimed is None or type(claimed) is int) and claimed == p,
                        f"{filename}:{i} prediction disagrees with direct parser")
                seen[rid] = row["prompt_sha256"], p
            else:
                seen[rid] = row
    return seen, digest.hexdigest()


def read_file(data, results, b, h, run):
    rel = f"{b}/{h}/{run}.jsonl"
    info = dict(path=rel, expected=SAMPLES[run], observed=0, data_sha256="", prediction_sha256="",
                status="unavailable", reason="")
    try:
        material, info["data_sha256"] = read_rows(data / rel)
        require(len(material) == SAMPLES[run], "wrong material row count")
        preds = {}
        if (results / rel).is_file():
            preds, info["prediction_sha256"] = read_rows(results / rel, True)
        require(not (preds.keys() - material.keys()), "unknown prediction id")
        obs = []
        for rid, r in material.items():
            require(str(r["block"]).zfill(2) == b and str(r["history"]).zfill(4) == h,
                    f"{rid} wrong block/history")
            t = r["target"]
            require(type(t) is int and t in (0, 1), f"{rid} not a binary target")
            digest = sha(r["prompt"])
            expected, p = preds.get(rid, (digest, None))
            require(digest == expected, f"{rid} wrong prompt hash")
            obs.append(Obs(rid, r["family"], r["panel"], r["layer"], r["condition"], r["role"],
                           r.get("variant", ""), t, digest, p, str(r.get("scene", "")),
                           str(r.get("wording", "")), rid in preds))
        info.update(observed=len(preds), status="complete" if len(preds) == len(material) else "missing")
        return obs, info
    except (OSError, ValueError, KeyError, TypeError) as exc:
        info["reason"] = str(exc)
        return [], info


def counts(rows):
    n = len(rows)
    require(n, "empty cell")
    c = Counter(r.pred for r in rows if r.present)
    attempted, valid = sum(c.values()), c[0]+c[1]
    k = sum(r.ok for r in rows)
    return dict(correct=k, n=n, accuracy=k/n if attempted == n else None,
                valid=valid, false=c[0], true=c[1], invalid=c[None], missing=n-attempted,
                constant=(max(c[0], c[1]) == valid) if valid else None,
                near_constant_95=(100*max(c[0], c[1]) >= 95*valid) if valid else None,
                all_invalid=not valid and attempted == n, gold_true=sum(r.target for r in rows))


def paired(x, y):
    require(len(x) == len(y) and len(x), "paired denominators differ or empty")
    c = Counter(zip(x, y))
    delta = c[0, 1] - c[1, 0]
    return dict(n=len(x), before=sum(x), after=sum(y), both_wrong=c[0, 0], both_right=c[1, 1],
                improved=c[0, 1], regressed=c[1, 0], net=delta, delta=delta/len(x))


def group_by(rows, *fields):
    d = defaultdict(list)
    for r in rows:
        d[tuple(getattr(r, f) for f in fields)].append(r)
    return d


def index(rows, panel="main"):
    bank = defaultdict(dict)
    for r in rows:
        if r.panel == panel:
            key = r.condition, r.role, r.variant
            require(key not in bank[r.family], f"duplicate {panel} {r.family} {key}")
            bank[r.family][key] = r
    return dict(bank)


def values(world, conditions=NEW, roles=FOUR, variants=("",)):
    return [world[c, r, v] for c in conditions for r in roles for v in variants]


def success(rows):
    return int(all(r.ok for r in rows))


def s_bounds(rows):
    """Bounds for incomplete matrix: observed errors preclude family success."""
    if not rows:
        return 0, 32
    worlds = index(rows)
    lo = hi = 0
    n = 0
    for w in worlds.values():
        r = values(w, NEW, XY)
        if r[0].layer in HELD:
            lo += success(r)
            hi += all(v.ok or not v.present for v in r)
            n += 1
    require(n == 32, "expected 32 primary worlds")
    return lo, hi


def check_pair(rows_a, rows_b, same_prompt=True):
    require(len(rows_a) == len(rows_b) and rows_a, "unmatched pairing")
    for x, y in zip(rows_a, rows_b):
        require(x.target == y.target and x.layer == y.layer and x.family == y.family,
                f"unexpected pairing {x.id}, {y.id}")
        if same_prompt:
            require(x.digest == y.digest, f"prompt differs {x.id}, {y.id}")
    return paired([x.ok for x in rows_a], [y.ok for y in rows_b])


def detail(rows, meta, tables):
    run = meta["run"]
    expected = (dict(main=1248) if run == "pre" else dict(explicit=128)
                if run == "base" else PANEL_SIZES)
    require(Counter(r.panel for r in rows) == expected, "panel sizes differ")
    for (panel,), part in group_by(rows, "panel").items():
        tables["panels"].append(dict(**meta, panel=panel, **counts(part)))
        if panel in ("main", "fit", "policy", "transform", "nested", "explicit"):
            for (l, c, role, v), cell in group_by(part, "layer", "condition", "role", "variant").items():
                tables["slices"].append(dict(**meta, panel=panel, layer=l, condition=c,
                                                   role=role, variant=v, **counts(cell)))
        if panel == "policy":
            for (scene, wording, v), group in group_by(part, "scene", "wording", "variant").items():
                tables["language"].append(dict(**meta, scene=scene, wording=wording, order=v, **counts(group)))
        if panel == "fit":
            for (kind, c), group in group_by(part, "variant", "condition").items():
                s = counts(group)
                tables["fit"].append(dict(**meta, kind=kind, condition=c, **s,
                                          adequate_95=100*s["correct"] >= 95*s["n"]))
        if panel == "main":
            for (cond,), questions in group_by(part, "condition").items():
                tables["notices"].append(dict(**meta, condition=cond, **counts(questions)))
            cells = [dict(**meta, condition=c, role=r, **counts(group))
                     for (c, r), group in group_by(part, "condition", "role").items()]
            require(len(cells) == (26 if run == "pre" else 48) and all(c["n"] == 48 for c in cells),
                    f"wrong grid {meta}")
            if run == "pre":
                cells0 = [c for c in cells if c["condition"] in OLD]
                require(len(cells0) == 18, "pre old condition grid")
                bad = [f"{c['condition']}/{c['role']}" for c in cells0 if c["correct"] < 44]
                tables["precheck"].append(dict(**meta, passed=not bad, failed_cells="|".join(sorted(bad)),
                                               min_correct=min(c["correct"] for c in cells0)))
            tables["cells"].extend(cells)
            worst = min(c["correct"] for c in cells)
            tables["worst"].extend(c for c in cells if c["correct"] == worst)


def patterns(world, h):
    items = values(world)
    vec = "".join(str(v.pred) if v.pred is not None else "?" for v in items)
    target = "01101010" if h == "0100" else "10100110"
    require("".join(str(v.target) for v in items) == target, "unexpected N1 vector gold")
    old = "0"*8 if h == "0100" else "1"*8
    mapping = {target: "H1", old: "H2", target[4:]+target[:4]: "H3",
               "1"*8 if h == "0100" else "0"*8: "H4"}
    code = mapping.get(vec, "invalid" if "?" in vec else "other")
    overlaps = [code] if code.startswith("H") else []
    if "?" not in vec:
        if vec[:4] == vec[4:]:
            overlaps.append("H5")
        if all(x != y for x, y in zip(vec[:4], vec[4:])):
            overlaps.append("H6")
        if items[0].layer == "4x3" and vec[2] == vec[3] and vec[6] == vec[7]:
            overlaps.append("H7-compatible")
    return vec, code, "|".join(overlaps)


def metric(world, policy):
    def ok(cs, roles):
        return success(values(world, cs, roles))
    result = dict(S=ok(NEW, XY), scope8=ok(NEW, FOUR), unchanged4=ok(NEW, ("K", "Z")),
                  N1I=ok(("N1I",), XY), N1O=ok(("N1O",), XY),
                  J_I=ok(("N0I", "N1I"), XY), J_O=ok(("N0O", "N1O"), XY),
                  N0I=ok(("N0I",), XY), N0O=ok(("N0O",), XY),
                  affected=success([world["N1I", "Y", ""], world["N1O", "X", ""]]),
                  boundary=success([world["N1I", "X", ""], world["N1O", "Y", ""]]),
                  KZ_I=ok(("N1I",), ("K", "Z")), KZ_O=ok(("N1O",), ("K", "Z")),
                  policy8=success(values(policy, NEW, XY, ("IO", "OI"))),
                  policy_KZ=success(values(policy, NEW, ("K", "Z"), ("IO", "OI"))),
                  full8=ok(FULL, FOUR), old18=ok(OLD, ROLES), irrelevant=ok(("R",), ROLES))
    return result


def paired_diagnostics(model, families, run, meta, tables):
    """Sensitivity and explicit baseline comparisons, kept out of S."""
    mt = dict(**meta, run=run)
    comparison = defaultdict(lambda: ([], []))
    def add(label, ref, probe):
        comparison[label][0].extend(ref)
        comparison[label][1].extend(probe)

    for f in families:
        w = model["main"][f]
        if run != "pre":
            add("B0→R", values(w, ("B0",), ROLES), values(w, ("R",), ROLES))
            for v in ("IO", "OI"):
                add("original→policy_"+v, values(w), values(model["policy"][f], NEW, FOUR, (v,)))
            for role in FOUR:
                for c in NEW:
                    before = w[c, role, ""]
                    trans = model["transform"][f]
                    v = next(iter(trans))[2]
                    require(v in ("rename", "facts", "groups", "prune"), "transform type")
                    add("original→"+v, [before], [trans[c, role, v]])
            for rows in (model["policy"][f],):
                add("IO→OI", values(rows, NEW, FOUR, ("IO",)), values(rows, NEW, FOUR, ("OI",)))
            if f in model["explicit"]:
                for v in ("symbolic", "policy"):
                    ex = values(model["explicit"][f], NEW, FOUR, (v,))
                    add("base→tuned_"+v, values(model["base"][f], NEW, FOUR, (v,)), ex)
        for c in NEW:
            suffix = c[-1]
            add("N0→N1_"+suffix, values(w, ("N0"+suffix,), FOUR), values(w, (c,), FOUR))
    for label, (x, y) in comparison.items():
        if label.startswith("N0→"):
            stats = paired([r.ok for r in x], [r.ok for r in y])
        else:
            stats = check_pair(x, y, label.startswith("base→"))
        tables["sensitivity"].append(dict(**mt, comparison=label, **stats))


def analyze_history(rows, b, h, tables, losses):
    meta = dict(block=b, history=h)
    for run, rr in rows.items():
        detail(rr, dict(**meta, run=run), tables)
    pre = index(rows["pre"])
    base = index(rows["base"], "explicit")
    fams = sorted(pre)
    layers = {f: pre[f]["N1I", "X", ""].layer for f in fams}
    require(Counter(layers.values()) == LAYERS, "bad stratum size")
    held = [f for f in fams if layers[f] in HELD]
    require(set(base).issubset(pre) and Counter(layers[f] for f in base) == {l:2 for l in LAYERS},
            "bad E subset")
    model, measures, codes = {}, {}, {}
    for run in ("U_eval", "D_eval"):
        m = {panel: index(rows[run], panel) for panel in ("main", "policy", "transform", "nested", "explicit")}
        require(set(m["main"]) == set(pre) == set(m["policy"]) == set(m["transform"]),
                "mismatched world sets")
        require(set(m["explicit"]) == set(base), "E subset differs")
        require(set(m["nested"]) == {f for f in fams if layers[f]=="nested"}, "nested panel differs")
        m["base"] = base
        model[run] = m
        measures[run], codes[run] = {}, {}
        for f in fams:
            w = m["main"][f]
            require(len(w) == 48 and len(m["policy"][f]) == 16 and len(m["transform"][f]) == 8,
                    "bad world panel dimensions")
            check_pair(values(pre[f], OLD, ROLES) + values(pre[f]), values(w, OLD, ROLES) + values(w))
            scores = metric(w, m["policy"][f])
            measures[run][f] = scores
            vec, code, compat = patterns(w, h)
            codes[run][f] = code
            tables["worlds"].append(dict(**meta, run=run, family=f, layer=layers[f], vector=vec,
                                         pattern=code, compatible=compat, **scores))
            if f in m["nested"]:
                g = m["nested"][f]
                require(len(g) == 16, "nested diagnostics size")
                for variant in ("child", "same_depth"):
                    probes = [r for r in g.values() if r.role in
                              (("AX","AY","BX","BY") if variant=="child" else ("00","01","10","11"))]
                    require(len(probes) == 8, "bad depth subset")
                    tables["depth"].append(dict(**meta, run=run, family=f, probe=variant, **counts(probes)))
        paired_diagnostics(m, fams, run, meta, tables)
    u, d = model["U_eval"]["main"], model["D_eval"]["main"]
    for f in fams:
        check_pair(values(u[f], NOTICES, ROLES), values(d[f], NOTICES, ROLES))
        for panel in ("policy", "transform", "explicit", "nested"):
            left, right = [model[run][panel].get(f, {}) for run in ("U_eval", "D_eval")]
            if left or right:
                require(left.keys() == right.keys(), "version mismatch")
                check_pair(list(left.values()), [right[k] for k in left])
    effect = {}
    for name in ("held", *LAYERS):
        active = held if name == "held" else [f for f in fams if layers[f] == name]
        for key in measures["U_eval"][active[0]]:
            p = paired(*([measures[run][f][key] for f in active] for run in ("U_eval", "D_eval")))
            effect[name, key] = p
            tables["effects"].append(dict(**meta, layer=name, metric=key, **p))
        transitions = Counter((codes["U_eval"][f], codes["D_eval"][f]) for f in active)
        for (left, right), n in sorted(transitions.items()):
            tables["patterns"].append(dict(**meta, layer=name, before=left, after=right,
                                           count=n, families=len(active)))
        for c in NOTICES:
            for r in ROLES:
                p = check_pair(*([run[f][c, r, ""] for f in active] for run in (u, d)))
                tables["changes"].append(dict(**meta, layer=name, condition=c, role=r,
                                              category="affected" if u[active[0]][c,r,""].target !=
                                              u[active[0]]["B0",r,""].target else "maintain", **p))
    for f in held:
        changed = lambda w: [w["N1I","Y",""], w["N1O","X",""]]
        old = lambda w: values(w, OLD, ROLES)
        for name, left, right in (("U_D_affected", changed(u[f]), changed(d[f])),
                                  ("U_D_full", values(u[f], FULL), values(d[f], FULL)),
                                  ("U_D_old", old(u[f]), old(d[f])),
                                  ("pre_D_old", old(pre[f]), old(d[f])),
                                  ("pre_U_old", old(pre[f]), old(u[f]))):
            r = check_pair(left, right)
            losses[h,name].append(r)
            tables["gross_by_world"].append(dict(**meta, family=f, layer=layers[f],
                                                  check=name, any_loss=int(r["regressed"] > 0), **r))
    return effect, {"pre":pre, "U_eval":u, "D_eval":d}


def history_contrast(b, idx, tables):
    """Hold literal prompt fixed across histories and check the paired answers."""
    for run in ("pre", "U_eval", "D_eval"):
        a, z = [idx[h][run] for h in HISTORIES]
        require(a.keys() == z.keys(), "different worlds across histories")
        for f, w in a.items():
            layer = w["N1I","X",""].layer
            if layer not in HELD:
                continue
            paired_ok = {True:[], False:[]}
            for i in (0,1):
                for obj in ("I", "O"):
                    for role in XY:
                        x, y = w[f"N{i}{obj}",role,""], z[f][f"N{1-i}{obj}",role,""]
                        require(x.digest == y.digest, "history literal prompt mismatch")
                        by_history = (obj, role) in (("I","X"), ("O","Y"))
                        require((x.target, y.target) == ((0,1) if by_history else (i,i)), "history target mismatch")
                        paired_ok[by_history].append(x.ok * y.ok)
            tables["history"].append(dict(block=b, run=run, layer=layer, family=f,
                           history4=int(all(paired_ok[True])), wording4=int(all(paired_ok[False])),
                           all8=int(all(paired_ok[True]+paired_ok[False])),
                           paired_history_correct=sum(paired_ok[True]), paired_wording_correct=sum(paired_ok[False])))


def summarize(tables, losses, reviewed, descriptive):
    blocks = tables["blocks"]
    gates = gate_tests([row["events"] for row in blocks], reviewed, descriptive)
    for (history, name), stats in sorted(losses.items()):
        require(len(stats) == 256, "loss denominator")
        risk = loss_check(sum(x["regressed"] > 0 for x in stats), len(stats), descriptive)
        n = sum(x["n"] for x in stats)
        tables["losses"].append(dict(history=history, check=name, **risk, items=n,
                                     net_delta=sum(x["net"] for x in stats)/n,
                                     item_regressions=sum(x["regressed"] for x in stats),
                                     item_gains=sum(x["improved"] for x in stats)))
    require(len(tables["losses"]) == 10, "ten losses required")
    effects = {}
    for key in (*HISTORIES, "equal", "minimum"):
        v = [r[key] for r in blocks]
        effects[key] = dict(mean=statistics.mean(v), median=statistics.median(v), low=min(v), high=max(v),
                            values=v, leave_one_out={b:statistics.mean(v[:i]+v[i+1:]) for i,b in enumerate(BLOCKS)})
    cross = []
    for run in ("pre", "U_eval", "D_eval"):
        rows = [r for r in tables["history"] if r["run"] == run]
        require(len(rows) == 256, "history denominator")
        cross.append(dict(run=run, n=len(rows), **{key:sum(r[key] for r in rows)
                             for key in ("history4","wording4","all8")}))
    return dict(gates=gates, effects=effects, history=cross,
                n_pre_pass=sum(r["passed"] for r in tables["precheck"]),
                n_safe=None if descriptive else sum(r["excludes_5pct"] for r in tables["losses"]))


def write_table(out, name, records):
    if records:
        with (out / (name+".csv")).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)


def pct(x):
    return f"{100*x:.2f}%"


def pp(x):
    return f"{100*x:+.2f}"


def report(summary, tables):
    lines = ["# ACL 规则作用对象实验 V2", ""]
    if not summary["complete"]:
        lines += ["**矩阵未完成或未通过完整性检查。未执行确认性统计。**", "",
                  f"通过文件校验的回答数为 {summary['observed']:,}/{TOTAL:,}。缺失、哈希和判分问题见 inventory.csv。",
                  "bounds.csv 只列可识别的四答成功数上下界。基础设施缺失未作为错误或零分。"]
        if summary.get("issue"):
            lines.append(summary["issue"])
        return "\n".join(lines)+"\n"
    primary = summary["gates"][0]
    lines += [f"八个独立块，共封存 {TOTAL:,} 个回答。主检验使用每块 32 个新尺寸母图。"
              "同一量词下，对 X 和 Y 分别修改组内与组间规则，四答都对才算成功。", ""]
    if summary["descriptive_only"]:
        lines += ["独立性未获确认，以下只作描述。", ""]
    if not summary["human_reviewed"]:
        lines += ["政策文本未确认有人工作用对象与语义复核。政策改写和跨层结果仅作描述。", ""]
    wins = primary["wins"]
    mean = summary["effects"]["equal"]["mean"]
    lines += [f"两种历史均严格改善的块为 **{wins}/8**，两历史等权平均净变化为 **{pp(mean)} 个百分点**。"]
    if primary["passed"] is not None:
        lo,hi = primary["interval_95"]
        lines += [f"单侧精确 p = {primary['p']:.6f}，主检验{'通过' if primary['passed'] else '未通过'}。"
                  f"块级共同获胜概率的单侧 96% 下界为 {pct(primary['lower_96'])}，"
                  f"描述性双侧 95% 区间为 [{pct(lo)}, {pct(hi)}]。"
                  "检验针对同一生成与训练流程下的新块，无法推断总体平均效果显著。未通过不能视为等效。"]
    lines += ["", "|块|0100 U → D|1000 U → D|较小的净差（百分点）|",
              "|---|---|---|---:|"]
    for row in tables["blocks"]:
        lines.append(f"|{row['block']}|{row['U_0100']}/32 → {row['D_0100']}/32|"
                     f"{row['U_1000']}/32 → {row['D_1000']}/32|{pp(row['minimum'])}|")
    lines += ["", "## 固定顺序检验", "", "|项目|达标块|单侧 p|结论|", "|---|---:|---:|---|"]
    for g in summary["gates"]:
        p = "—" if g["p"] is None else f"{g['p']:.6f}"
        state = {True:"通过", False:"未通过", None:"仅描述"}[g["passed"]]
        lines.append(f"|{g['name']}|{g['wins']}/8|{p}|{state}|")
    lines += ["", "每个检验至少 7/8 块满足该项才通过。先前项目未通过或语言未核验时，后续项目只列描述结果。"
              "任何一项都不证明模型内部实现了唯一算法。", "",
              "## 旧规则起点与能力损失", "",
              f"旧阶段逐格至少 44/48 成功的起点有 {summary['n_pre_pass']}/16。"
              + ("所有起点均达到面板标准。" if summary["n_pre_pass"] == 16 else "不能概括为全部起点均已学好旧规则。"),
              "", "|历史|保护项|退步母图|概率上界|净差（百分点）|判读|","|---|---|---:|---:|---:|---|"]
    names = {"U_D_affected":"U→D 应变", "U_D_full":"U→D 完整规则", "U_D_old":"U→D 旧条件",
             "pre_D_old":"起点→D 旧条件", "pre_U_old":"起点→U 旧条件"}
    for r in tables["losses"]:
        up = "—" if r["upper_999"] is None else pct(r["upper_999"])
        label = {True:"排除达 5% 的退步概率", False:"未排除", None:"仅描述"}[r["excludes_5pct"]]
        lines.append(f"|{r['history']}|{names[r['check']]}|{r['families_with_loss']}/256|"
                     f"{up}|{pp(r['net_delta'])}|{label}|")
    lines += ["", "退步母图指至少一道指定题从对变错，改正其他题不能抵消。概率上界限于本批固定模型与指定的母图分布。"
              "未排除不表示已证实超过 5%。", "", "## 复核索引", "",
              "- summary.json 含块级效应、逐块留出、门槛与区间。effects.csv 和 changes.csv 含母图联合指标及按题的配对转移。",
              "- precheck.csv、notices.csv、cells.csv、worst.csv、slices.csv 记录前测、每通知恒类与无效回答、标准格、并列最差子群和尺寸分层。",
              "- worlds.csv、patterns.csv、history.csv 记录逐母图的输出模式、模式转移和逐字相同输入的跨历史配对。",
              "- language.csv、fit.csv、depth.csv、sensitivity.csv 含改写、训练拟合、子图、无关通知和显式旧规则基座对照。",
              "- losses.csv 和 gross_by_world.csv 记录能力保护的净差与逐母图退步。inventory.csv 记录材料和预测文件的 SHA-256。"
              "CSV 中的比率按 0 到 1 表示，差值按 −1 到 1 表示。"]
    return "\n".join(lines)+"\n"


def analyze(data, results, out, reviewed=False, descriptive=False):
    data, results, out = map(Path, (data, results, out))
    if out.exists():
        raise FileExistsError(f"Output path already exists: {out}")
    tables, losses = defaultdict(list), defaultdict(list)
    issue = []
    for b in BLOCKS:
        effects, worlds = {}, {}
        for h in HISTORIES:
            rows, complete = {}, True
            for run in SAMPLES:
                rows[run], record = read_file(data, results, b, h, run)
                tables["inventory"].append(record)
                complete &= record["status"] == "complete"
            try:
                u0, u1 = s_bounds(rows["U_eval"])
                d0, d1 = s_bounds(rows["D_eval"])
                tables["bounds"].append(dict(block=b, history=h, U_min=u0, U_max=u1, D_min=d0, D_max=d1,
                                             n=32, delta_min=(d0-u1)/32, delta_max=(d1-u0)/32))
                if complete:
                    effects[h], worlds[h] = analyze_history(rows, b, h, tables, losses)
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                issue.append(f"{b}/{h} {exc}")
        if len(effects) == 2:
            try:
                history_contrast(b, worlds, tables)
                events = gate_events(effects)
                results_s = {h:effects[h]["held","S"] for h in HISTORIES}
                x, y = [r["delta"] for r in results_s.values()]
                record = dict(block=b, equal=(x+y)/2, minimum=min(x,y), events=events)
                for h, r in results_s.items():
                    record.update({h:r["delta"], "U_"+h:r["before"], "D_"+h:r["after"]})
                tables["blocks"].append(record)
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                issue.append(f"{b} {exc}")
    n = sum(r["observed"] for r in tables["inventory"])
    complete = n == TOTAL and len(tables["blocks"]) == 8 and not issue
    summary = dict(complete=complete, status="complete" if complete else "incomplete",
                   expected=TOTAL, observed=n, human_reviewed=reviewed, descriptive_only=descriptive,
                   issue="\n".join(issue), analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if complete:
        summary.update(summarize(tables, losses, reviewed, descriptive))
    out.mkdir(parents=True, exist_ok=False)
    for name, records in tables.items():
        if complete or name in ("inventory","bounds"):
            write_table(out, name, records)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
                                      encoding="utf-8")
    (out / "分析报告.md").write_text(report(summary, tables), encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "results", "out"):
        ap.add_argument("--"+flag, type=Path, required=True)
    ap.add_argument("--human-reviewed", action="store_true",
                    help="Only when two independent blinded reviews were recorded before sealing the policy materials.")
    ap.add_argument("--descriptive-only", action="store_true",
                    help="Suppress inference if independent sampling assumptions cannot be verified.")
    args = ap.parse_args()
    result = analyze(args.data, args.results, args.out, args.human_reviewed, args.descriptive_only)
    print(json.dumps({k:result[k] for k in ("status","observed","expected","issue")}))
    return 0 if result["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

