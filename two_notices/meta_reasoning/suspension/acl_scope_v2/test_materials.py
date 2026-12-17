"""Model-free protocol invariants on a deterministic fixture unrelated to registered blocks."""
from collections import Counter, defaultdict
import unittest

from .materials import (CONFIG, CORE, EXPECTED, HISTORIES, LAYERS, LOCAL, OLD, ROLES,
                        TRANSFORMS, build)


class MaterialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = {h: build(123, "01", h) for h in HISTORIES}

    def test_accounting(self):
        for files in self.files.values():
            self.assertEqual({name: len(rows) for name, rows in files.items()}, EXPECTED)
            ids = set()
            for name, rows in files.items():
                by_key = {(x["family"], x["panel"], x["role"], x["condition"], x["variant"])
                          for x in rows}
                self.assertEqual(len(by_key), len(rows), name)
                for x in rows:
                    self.assertNotIn(x["id"], ids)
                    ids.add(x["id"])
                    self.assertNotIn(x["family"], x["prompt"])
            for branch in ("U", "D"):
                full = files["stage1"] + files[branch + "_train"]
                self.assertEqual([(x["step"], x["slot"]) for x in full],
                                 [(i // 4 + 1, i % 4 + 1) for i in range(2400)])
                self.assertEqual(len({x["prompt"] for x in full}), 2400)
                counts = Counter((x["condition"], x["target"]) for x in full)
                for condition, total in {"B0": 416, "N0I": 208, "N0O": 208, "N1I": 384,
                                         "N1O": 384, "FP": 384, "FQ": 384, "R": 32}.items():
                    self.assertEqual([counts[condition, i] for i in (0, 1)], [total // 2] * 2)
                self.assertFalse(any(x["layer"] in ("4x3", "3x5", "nested") for x in full))
                self.assertEqual(sum(x["role"] in ("X", "Y") and x["condition"] in LOCAL
                                     for x in full), 0 if branch == "U" else 512)
                final = files[branch + "_eval"]
                self.assertEqual(Counter(x["panel"] for x in final),
                                 dict(main=2304, policy=768, transform=384, nested=128,
                                      fit=192, explicit=128))
                training = {x["id"]: x for x in full}
                for x in final:
                    if x["panel"] == "fit":
                        y = training[x["source_id"]]
                        self.assertEqual((x["prompt"], x["target"]), (y["prompt"], y["target"]))
                    else:
                        self.assertTrue("-test-" in x["family"])

    def test_pairing(self):
        for files in self.files.values():
            u, d = files["U_train"], files["D_train"]
            for a, b in zip(u, d):
                for key in ("step", "slot", "target", "algo", "condition", "state", "family"):
                    self.assertEqual(a[key], b[key])
                if a["panel"] == "common":
                    self.assertEqual(a["prompt"], b["prompt"])
                else:
                    self.assertNotEqual(a["query"], b["query"])
                    self.assertEqual(a["prompt"].rsplit("Query:", 1)[0], b["prompt"].rsplit("Query:", 1)[0])
            for i in range(0, 1760, 4):
                def key(a):
                    return sorted((x["family"], x["query"], x["algo"], x["target"]) for x in a[i:i+4])
                self.assertEqual(key(u), key(d))
            for branch in (u, d):
                families, positions = defaultdict(list), Counter()
                for x in branch:
                    if x["panel"] == "swap":
                        families[x["family"]].append(x)
                        names = [q["id"] for q in x["state"]["results"]]
                        positions[x["profile"], x["role"], names.index(x["query"]),
                                  sorted(names).index(x["query"])] += 1
                self.assertEqual(len(families), 128)
                self.assertEqual(len(positions), 4 * 4 * 4 * 4)
                self.assertEqual(set(positions.values()), {4})
                first = Counter()
                for batch in families.values():
                    self.assertEqual(len(batch), 8)
                    first[batch[0]["algo"]] += 1
                    self.assertEqual(batch[0]["step"] + 1, batch[-1]["step"])
                    self.assertEqual(len({x["query"] for x in batch}), 4)
                self.assertEqual(first, {"P": 64, "Q": 64})
        for x, y, k, z in CONFIG["4x4"].values():
            self.assertEqual(sorted(x + y), sorted(k + z))
            self.assertEqual(len({sum(t) for t in (x, y, k, z)}), 1)

    def test_heldout(self):
        by_history = {}
        for h, files in self.files.items():
            rows = files["U_eval"]
            other = files["D_eval"]
            normal = {(x["family"], x["condition"], x["role"]): x for x in rows if x["panel"] == "main"}
            by_history[h] = normal
            for x, d in zip(rows, other):
                if x["panel"] == "fit":
                    continue
                self.assertEqual(x["prompt"], d["prompt"])
                if x["panel"] == "nested":
                    continue
                ref = normal[x["family"], x["condition"], x["role"]]
                if x["panel"] == "transform":
                    self.assertNotEqual(x["prompt"], ref["prompt"])
                self.assertEqual(x["target"], ref["target"])
                vector = {"P": "011010", "Q": "101010",
                          "ALL": "000010", "ANY": "111110"}[x["algo"]]
                self.assertEqual(x["target"], int(vector[ROLES.index(x["role"])]))
            for x in files["pre"]:
                self.assertEqual(x["prompt"], normal[x["family"], x["condition"], x["role"]]["prompt"])
            self.assertEqual({x["prompt"] for x in files["base"]},
                             {x["prompt"] for x in rows if x["panel"] == "explicit"})
            for layer, n in LAYERS.items():
                policy = Counter((x["scene"], x["wording"], x["variant"]) for x in rows
                                 if x["layer"] == layer and x["panel"] == "policy")
                self.assertEqual(len(policy), 16)
                self.assertEqual(set(policy.values()), {n})
                variants = Counter(x["variant"] for x in rows
                                   if x["layer"] == layer and x["panel"] == "transform")
                self.assertEqual(variants, {v: 2 * n for v in TRANSFORMS})
        for (family, cond, role), x in by_history["0100"].items():
            if cond not in LOCAL or role not in CORE:
                continue
            y = by_history["1000"][family, cond.replace("1", "0"), role]
            self.assertEqual(x["prompt"], y["prompt"])
            a = by_history["0100"][family, cond.replace("1", "0"), role]
            b = by_history["1000"][family, cond, role]
            self.assertEqual(a["prompt"], b["prompt"])
            if role in ("X", "Y"):
                differs = (role == "X") == (cond == "N1I")
                self.assertEqual(x["target"] != y["target"], differs)
                self.assertEqual(a["target"] != b["target"], differs)


if __name__ == "__main__":
    unittest.main()
