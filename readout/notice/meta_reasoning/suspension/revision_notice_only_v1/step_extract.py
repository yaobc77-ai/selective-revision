"""Pull "node X is valid / invalid" statements out of free-form reasoning text (author: Claude, 2026-11-12).

Deterministic pattern rules, no model.  Written while looking only at the development texts; the held-out
calibration sample was read by an independent reader and is compared in `step_check.py`.

A claim is (node id, verdict 1/0, rule name, character offset).  Rules:
  near    the node id (or a list of ids) is followed closely by a verdict word:
          "n7328 revoked false", "n4708, n3731 valid", "n3731 active true, no revoke -> valid"
  prefix  the verdict word stands directly before the id: "contains true n991 and n2851"
  group   the id is followed by exactly one bracketed group and then a verdict: "6253: [7230, 9796] false"
  final   the id is followed by several group verdicts and a concluded one:
          "n640: groups [..] any => false; [..] false => false", "n6911: true | false | false = false"
  revoke  a fact is named in a statement about revoking it and gets no explicit verdict there:
          "Revoke n7328 s0 v0 -> inactive".  Implied by the task (a revoked fact is invalid), not stated;
          kept under its own name so it can be left out.
Ids inside brackets are members, never subjects.  Questions, conditions ("if ..."), and restated state
("active=true") give no claim.  When a node gets several claims the last one is its final claim.
"""
from __future__ import annotations

import re

TOKEN = re.compile(r"""
  (?P<group>\[[^\[\]\n]*\])
 |(?P<arrow>=>|->|→|⇒|⟹)
 |(?P<num>\bn?\d{3,4}\b)
 |(?P<word>[A-Za-z]+(?:'[a-z]+)?)
 |(?P<end>[.!?\n;])
 |(?P<punct>[,:|=()&+/])
""", re.X)

VERDICT = {"valid": 1, "true": 1, "invalid": 0, "false": 0}
NEGATION = {"not", "no", "isn't", "aren't", "cannot", "can't", "never", "wasn't"}
CONCLUDE = {"so", "thus", "hence", "therefore", "gives", "yields", "making", "makes"}
# One of these earlier in the same clause makes what follows a condition or a supposition.
HYPOTHESIS = {"if", "suppose", "assume", "assuming", "whether", "unless", "would", "could", "might", "maybe", "perhaps"}
# One of these between the id and the verdict, or just before the id, means "not an assertion".
CONDITION = HYPOTHESIS | {"when", "need", "needs", "must", "requires", "require", "check", "compute", "determine",
                          "depends", "or", "query", "decide", "unknown", "until", "iff", "should"}
AFTER_VERDICT = {"if", "when", "iff", "only", "unless", "whether", "or"}
# "n6640 has invalid members" is about the members, not about n6640.
ATTRIBUTE = {"member", "members", "group", "groups", "support", "fact", "facts", "result", "results", "one", "ones"}
REVOKE_BLOCK = {"no", "not", "none", "without", "never", "nor", "isn't", "wasn't", "aren't"}
REVOKE_FILLER = {"of", "for", "on", "event", "events", "target", "targets", "are", "is", "fact", "facts"}
LIST_JOIN = {",", "&", "+", "/"}
NEAR_WORDS, ARROW_WORDS, SUBJECT_WORDS = 4, 12, 4


class Tok:
    __slots__ = ("kind", "text", "pos")

    def __init__(self, kind, text, pos):
        self.kind, self.text, self.pos = kind, text, pos


def tokens(text, ids):
    out = []
    for m in TOKEN.finditer(text):
        kind, raw = m.lastgroup, m.group()
        if kind == "num":
            node = raw if raw.startswith("n") else "n" + raw
            if node in ids:
                out.append(Tok("id", node, m.start()))
            continue
        out.append(Tok(kind, raw.lower() if kind == "word" else raw, m.start()))
    return out


def is_revoke(tok):
    return tok.kind == "word" and tok.text.startswith(("revok", "revoc"))


def verdict_at(toks, i):
    """Verdict of token i, or None.  "active=true" and "revoked: false" restate the state."""
    t = toks[i]
    if t.kind != "word" or t.text not in VERDICT:
        return None
    j, tight = i - 1, False
    while j >= 0 and toks[j].kind == "punct" and toks[j].text in "=:":
        j, tight = j - 1, True
    if j >= 0 and toks[j].kind == "word":
        if toks[j].text == "active" or (toks[j].text == "is" and j >= 1 and toks[j - 1].text == "active"):
            return None
        if tight and toks[j].text in ("revoked", "inactive"):
            return None
    value = VERDICT[t.text]
    words, k = [], i - 1                           # the words standing directly before, nothing else between
    while k >= 0 and toks[k].kind == "word" and len(words) < 2:
        words.insert(0, toks[k].text)
        k -= 1
    if words and (words[-1] in NEGATION or (len(words) >= 2 and words[-2] in NEGATION and words[-1] in ("be", "considered", "a", "yet", "longer"))):
        value = 1 - value
    return value


def split(toks, enders):
    """Index ranges of the pieces ended by one of `enders`, with the ending character."""
    out, start = [], 0
    for i, t in enumerate(toks):
        if t.kind == "end" and t.text in enders:
            out.append((start, i, t.text))
            start = i + 1
    out.append((start, len(toks), ""))
    return [p for p in out if p[1] > p[0]]


def hypothesis_from(toks, lo, hi):
    """Index of the first supposition word of the clause (claims after it are not assertions)."""
    for k in range(lo, hi):
        if toks[k].kind == "word" and toks[k].text in HYPOTHESIS:
            return k
    return hi


def id_list(toks, i, hi, joins):
    """Ids joined into a list starting at i: indexes of the members and the index after the last."""
    members, j = [i], i + 1
    while True:
        k = j
        while k < hi and ((toks[k].kind == "punct" and toks[k].text in joins) or toks[k].text == "and"):
            k += 1
        if k > j and k < hi and toks[k].kind == "id":
            members.append(k)
            j = k + 1
        else:
            return members, j


def settle(toks, k, hi):
    """The verdict token k as a conclusion: (index, value) or None.
    A verdict followed by "|", "or", "and" opens a run of group verdicts ("true | false = false"); the
    conclusion is then the last verdict, which must follow "=", an arrow or a concluding word."""
    nxt = toks[k + 1] if k + 1 < hi else None
    run = nxt is not None and ((nxt.kind == "punct" and nxt.text == "|") or
                               (nxt.text in ("or", "and") and k + 2 < hi and verdict_at(toks, k + 2) is not None))
    if run:
        if any(toks[g].kind == "id" for g in range(k, hi)):
            return None
        verdicts = [g for g in range(k, hi) if verdict_at(toks, g) is not None]
        g = verdicts[-1]
        mark = False
        for h in range(g - 1, k, -1):
            if (toks[h].kind == "punct" and toks[h].text == "|") or toks[h].text in ("or", "and"):
                break
            mark = mark or toks[h].kind == "arrow" or toks[h].text in CONCLUDE or (toks[h].kind == "punct" and toks[h].text == "=")
        if not mark:
            return None
        k = g
        nxt = toks[k + 1] if k + 1 < hi else None
    if nxt is not None and nxt.kind == "word" and (nxt.text in AFTER_VERDICT or nxt.text in ATTRIBUTE):
        return None
    return k, verdict_at(toks, k)


def scan_verdict(toks, k, hi):
    """Index of the verdict that closely follows position k, or None: at most NEAR_WORDS other words
    before it, or up to ARROW_WORDS when an arrow or a concluding word leads to it; no other id, no
    bracketed group and no condition word in between."""
    words, arrow = 0, False
    while k < hi:
        t = toks[k]
        if t.kind in ("id", "group"):
            return None
        if t.kind == "arrow":
            arrow = True
        elif t.kind == "word":
            if verdict_at(toks, k) is not None:
                if k + 1 < hi and toks[k + 1].kind == "id":
                    return None                             # the verdict belongs to the id after it
                if any(is_revoke(toks[h]) for h in range(k + 1, min(hi, k + 5))):
                    words += 1                              # "n1 true then revoked => false": not the conclusion
                    k += 1
                    continue
                return k if (words <= NEAR_WORDS or (arrow and words <= ARROW_WORDS)) else None
            if t.text in CONDITION:
                return None
            if t.text in CONCLUDE:
                arrow = True
            else:
                words += 1
        k += 1
    return None


def near_claims(toks, lo, hi, ender):
    claims = []
    if ender == "?":
        return claims
    supposed = hypothesis_from(toks, lo, hi)
    used = set()                                    # verdict tokens already given to an id
    i = lo
    while i < hi:
        if toks[i].kind != "id" or i > supposed:
            i += 1
            continue
        if i - 1 >= lo and (i - 1) not in used and verdict_at(toks, i - 1) is not None:
            members, j = id_list(toks, i, hi, LIST_JOIN)        # "also invalid n4103, n3356", "true n991 and n2851, n9234 false"
            if len(members) > 1 and j < hi and verdict_at(toks, j) is not None:
                members, j = members[:-1], members[-1]          # the last id has its own verdict
            for m in members:
                claims.append((toks[m].text, verdict_at(toks, i - 1), "prefix", toks[m].pos))
            i = j
            continue
        members, j = id_list(toks, i, hi, LIST_JOIN)
        before = [toks[k].text for k in range(max(lo, i - 3), i) if toks[k].kind == "word"]
        blocked = any(w in CONDITION for w in before)
        found = scan_verdict(toks, j, hi)
        if found is not None and not blocked:
            settled = settle(toks, found, hi)
            if settled:
                used.add(settled[0])
                for m in members:
                    claims.append((toks[m].text, settled[1], "near" if settled[0] == found else "final", toks[m].pos))
        i = j
    return claims


def revoke_claims(toks, lo, hi, ender, facts, taken):
    if ender == "?":
        return []
    supposed = hypothesis_from(toks, lo, hi)
    hit = []
    for k in range(lo, min(hi, supposed)):
        if not is_revoke(toks[k]):
            continue
        if any(toks[m].text in REVOKE_BLOCK for m in range(max(lo, k - 2), k) if toks[m].kind == "word"):
            continue
        m, words = k - 1, 0                                     # "n5199 active but revoked"
        while m >= lo and toks[m].kind != "id" and not (toks[m].kind == "punct" and toks[m].text == ",") and words < 4:
            words += toks[m].kind == "word"
            m -= 1
        if m >= lo and toks[m].kind == "id":
            hit.append(m)
            continue
        m, words = k + 1, 0                                     # "Revokes n1782, n2256", "Revoked: n3383, n4309"
        while m < hi and words < 3 and (toks[m].kind == "punct" or toks[m].text in REVOKE_FILLER):
            words += toks[m].kind == "word"
            m += 1
        if m < hi and toks[m].kind == "id":
            hit += id_list(toks, m, hi, LIST_JOIN)[0]
    return [(toks[m].text, 0, "revoke", toks[m].pos) for m in hit
            if toks[m].text in facts and (toks[m].text, toks[m].pos) not in taken]


def group_claims(toks, lo, hi, ender, taken):
    """Rules `group` and `final` for the first subject of a sentence that is followed by bracketed groups."""
    if ender == "?":
        return []
    supposed = hypothesis_from(toks, lo, hi)
    for i in range(lo, hi):
        if toks[i].kind != "id":
            continue
        k, words, conditional = i + 1, 0, False
        while k < hi and toks[k].kind not in ("group", "id") and verdict_at(toks, k) is None:
            words += toks[k].kind == "word"
            conditional = conditional or toks[k].text in CONDITION      # "n3769 depends on group [..] all valid"
            k += 1
        if k >= hi or toks[k].kind != "group" or words > SUBJECT_WORDS or conditional:
            continue
        if (toks[i].text, toks[i].pos) in taken or supposed < hi:
            return []
        groups = [g for g in range(k, hi) if toks[g].kind == "group"]
        others = [g for g in range(k, hi) if toks[g].kind == "id"]
        if len(groups) == 1:
            g = scan_verdict(toks, k + 1, hi)               # "n3714 support groups [..] all active true => valid"
            if g is not None:
                settled = settle(toks, g, hi)
                if settled:
                    return [(toks[i].text, settled[1], "group" if settled[0] == g else "final", toks[i].pos)]
            return []
        if not others:
            last = [g for g in range(k, hi) if verdict_at(toks, g) is not None]
            if last:
                g = last[-1]
                back = toks[max(k, g - 4):g]
                concluded = any(t.kind == "arrow" or t.text in CONCLUDE or (t.kind == "punct" and t.text == "=") for t in back)
                nxt = toks[g + 1].text if g + 1 < hi and toks[g + 1].kind == "word" else ""
                if concluded and nxt not in AFTER_VERDICT and nxt not in ATTRIBUTE:
                    return [(toks[i].text, verdict_at(toks, g), "final", toks[i].pos)]
        return []
    return []


def extract(text, ids, facts=()):
    """All claims in order of appearance: list of dict(node, verdict, rule, pos)."""
    toks = tokens(text, set(ids))
    facts = set(facts)
    claims = []
    for lo, hi, ender in split(toks, ".!?\n;"):
        found = near_claims(toks, lo, hi, ender)
        claims += found
        claims += revoke_claims(toks, lo, hi, ender, facts, {(n, p) for n, _, _, p in found})
    taken = {(node, pos) for node, _, _, pos in claims}
    for lo, hi, ender in split(toks, ".!?\n"):
        claims += group_claims(toks, lo, hi, ender, taken)
    claims.sort(key=lambda c: c[3])
    return [dict(node=n, verdict=v, rule=r, pos=p) for n, v, r, p in claims]


def final_claims(claims, skip=()):
    out = {}
    for c in claims:
        if c["rule"] not in skip:
            out[c["node"]] = c["verdict"]
    return out
