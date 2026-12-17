"""Unit tests for the locked estimands. All predictions are artificial fixtures."""
from collections import defaultdict
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch
from pathlib import Path

from . import analysis as a


def fixture(history, perfect=True):
    """Synthetic metric cells only. No real corpus, model or prediction files."""
    rows = {k:[] for k in a.SAMPLES}
    def add(run, fam, panel, layer, cond, role, variant="", target=None):
        if target is None:
            if role in ("T", "F0"):
                target = int(role == "T")
            elif cond in a.OLD + ("R",):
                target = int(history == "1000")
            else:
                p = (cond == "N1I") == (history == "0100") if cond in a.NEW else cond == "FP"
                target = int(role == "K" or role == ("Y" if p else "X"))
        # Digest of a literal notice does not depend on the history code.
        literal = str(int(cond[1]) ^ int(history == "1000")) + cond[-1] if cond.startswith("N") else cond
        digest = f"{fam} {panel} {literal} {role} {variant}"
        pred = target
        if not perfect and run == "U_eval" and cond in a.NEW and role == "X":
            pred = 1 - target
        rows[run].append(a.Obs(str(len(rows[run])), fam, panel, layer, cond, role, variant, target, digest, pred))

    for layer, n in a.LAYERS.items():
        for i in range(n):
            fam = f"{layer}/{i}"
            for run in ("pre","U_eval","D_eval"):
                for c in a.NOTICES if run != "pre" else a.NEW + a.OLD:
                    for r in a.FOUR if run == "pre" and c in a.NEW else a.ROLES:
                        add(run,fam,"main",layer,c,r)
                if run == "pre":
                    continue
                for c in a.NEW:
                    for r in a.FOUR:
                        for v in ("IO","OI"):
                            add(run,fam,"policy",layer,c,r,v)
                        add(run,fam,"transform",layer,c,r,"facts")
                        if i < 2:
                            for v in ("symbolic","policy"):
                                add(run,fam,"explicit",layer,c,r,v)
                                if run == "U_eval":
                                    add("base",fam,"explicit",layer,c,r,v)
                    if layer == "nested":
                        for r in ("AX","AY","BX","BY","00","01","10","11"):
                            add(run,fam,"nested",layer,c,r,target=0)
    for run in ("U_eval","D_eval"):
        for i in range(192):
            add(run,f"train_{i}","fit","4x4","N1O","Y","swap")
    return rows


class InferenceTests(TestCase):
    def test_planned_counts(self):
        self.assertEqual(a.TOTAL,146944)
        rows = fixture("0100")
        self.assertEqual({k:len(v) for k,v in rows.items()},a.SAMPLES)
        self.assertEqual(a.s_bounds(rows["D_eval"]), (32,32))

    def test_direct_parser(self):
        self.assertEqual(a.direct("  true\r\n"),1)
        self.assertEqual(a.direct("false"),0)
        for text in ("TRUE","", "true.", "false because", "false\ntrue"):
            self.assertIsNone(a.direct(text))
        with self.assertRaises(ValueError):
            a.direct(None)

    def test_missing_vs_malformed(self):
        row = a.Obs("1","f","main","4x3","N1I","X","",0,"digest",0)
        summary = a.counts([row,replace(row,pred=None),replace(row,pred=None,present=False)])
        self.assertEqual((summary["correct"],summary["valid"],summary["invalid"],summary["missing"]),(1,1,1,1))
        self.assertIsNone(summary["accuracy"])
        self.assertTrue(summary["constant"])
        bad = a.counts([replace(row,pred=None)])
        self.assertTrue(bad["all_invalid"])
        self.assertIsNone(bad["constant"])
        self.assertEqual(bad["accuracy"],0.)

    def test_loss_and_exact_probabilities(self):
        self.assertEqual(a.binom_tail(7,.5),9/256)
        self.assertAlmostEqual(a.lower_cp(8,.04),.04**(1/8))
        self.assertAlmostEqual(a.binom_tail(7,a.lower_cp(7,.04)),.04)
        self.assertGreater(a.lower_cp(7,.04),.5)
        self.assertEqual(a.lower_cp(0,.04),0)
        self.assertAlmostEqual(a.loss_check(0,256)["upper_999"],1-.001**(1/256))
        for k in (0,1,2,3,255,256):
            item=a.loss_check(k,256)
            self.assertEqual(item["excludes_5pct"],k<=2)
            self.assertEqual(item["upper_999"] < .05,k<=2)
            self.assertIsNone(a.loss_check(k,256,True)["upper_999"])

    def test_exact_hierarchy_and_human_gate(self):
        wins = [(True,)*5]*7 + [(False,)*5]
        gates=a.gate_tests(wins)
        self.assertEqual([g["passed"] for g in gates],[True]*3+[None,None])
        self.assertEqual(a.gate_tests(wins,True)[-1]["passed"],True)
        partial=[(True,True,False,True,True)]*8
        self.assertEqual([g["passed"] for g in a.gate_tests(partial,True)],[True,True,False,None,None])
        self.assertIsNone(a.gate_tests(wins,True,True)[0]["p"])
        self.assertFalse(a.gate_tests([(True,)*5]*6+[(False,)*5]*2)[0]["passed"])

    def test_event_thresholds(self):
        def e(net):
            return {("held","S"):dict(net=net), ("held","scope8"):dict(net=1),
                    ("4x3","scope8"):dict(after=12), ("3x5","scope8"):dict(after=12),
                    ("held","policy8"):dict(net=1,after=16), ("nested","scope8"):dict(net=1,after=6)}
        eff={"0100":e(4),"1000":e(3)}
        self.assertEqual(a.gate_events(eff),(True,False,True,True,True))
        eff["1000"]=e(4)
        self.assertTrue(all(a.gate_events(eff)))
        eff["0100"]=e(0)
        eff["1000"]["4x3","scope8"]["after"]=11
        self.assertEqual(a.gate_events(eff),(False,False,False,True,True))

    def test_joint_and_dynamic_roles(self):
        rows=fixture("0100")["D_eval"]
        w=a.index(rows)["4x3/0"]
        p=a.index(rows,"policy")["4x3/0"]
        # N0 failure changes J, not S.
        k=("N0I","X","")
        w[k]=replace(w[k],pred=None)
        metrics=a.metric(w,p)
        self.assertEqual((metrics["S"],metrics["J_I"],metrics["J_O"]),(1,0,1))
        k=("N1O","X","")
        w[k]=replace(w[k],pred=None)
        metrics=a.metric(w,p)
        self.assertEqual((metrics["affected"],metrics["boundary"]),(0,1))
        self.assertEqual(a.patterns(w,"0100")[1],"invalid")

    def test_hash_mismatch_and_reparse(self):
        m={"id":"k","block":"01","history":"0100","target":1,"prompt":"a","family":"f",
           "panel":"main","condition":"N1I","role":"Y","layer":"4x3"}
        with patch.object(Path,"is_file",return_value=True), patch.object(a,"SAMPLES",{"pre":1}), \
             patch.object(a,"read_rows",side_effect=[({"k":m},"data"),({"k":("bad_digest",1)},"records")]):
            _, info=a.read_file(Path("."),Path("."),"01","0100","pre")
        self.assertIn("wrong prompt hash",info["reason"])

    def test_full_in_memory_design(self):
        tables, losses=defaultdict(list),defaultdict(list)
        effects, worlds={},{}
        for h in a.HISTORIES:
            effects[h],worlds[h]=a.analyze_history(fixture(h,False),"01",h,tables,losses)
            self.assertEqual(effects[h]["held","S"]["net"],32)
            self.assertEqual(effects[h]["held","S"]["regressed"],0)
        a.history_contrast("01",worlds,tables)
        self.assertEqual(len(tables["history"]),96)
        self.assertEqual(a.gate_events(effects),(True,)*5)
        self.assertEqual(len(tables["precheck"]),2)
        self.assertTrue(all(row["passed"] for row in tables["precheck"]))
        self.assertEqual(len(losses),10)
        for k,vals in losses.items():
            self.assertEqual(len(vals),32)

