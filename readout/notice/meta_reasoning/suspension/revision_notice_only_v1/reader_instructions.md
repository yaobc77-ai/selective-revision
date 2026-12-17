# Instructions given to the independent reader (2026-11-12 trial)

Kept so the same instructions can be reused. The reader in the trial was a model agent, not a person. Machine paths are left out; everything else is as sent.

---

You are an independent reader. I am testing whether a simple pattern-matching program can pull "which node did the model say is valid / invalid" out of a language model's free-form reasoning text. I need a careful reading done by you as the reference to compare the program against. I have NOT shown you the program or its output on purpose, and you must not try to work out what the correct answers "should" be: record only what each text itself asserts.

## Input

A UTF-8 JSON file with a list of 24 objects: `index` (0..23), `node_ids` (the ids of all nodes in that puzzle, e.g. "n7230"), and `text` (the model's reasoning). Each puzzle has "facts" and "results"; a result has "support groups", each group is a bracketed list of members such as `[n7230, n9796]`; the model is deciding whether one queried result is valid. Texts vary a lot: some are long and careful, some are terse notes, a few are cut off mid-way or loop.

## What to record

For every text, every node about which the text **asserts a validity verdict as its own conclusion**, with the verdict: 1 = valid / true / holds, 0 = invalid / false / not valid / fails.

Rules:

1. Ids may be written without the leading "n" ("7230 false" means n7230). Only ids present in that item's `node_ids` count.
2. It must be an explicit verdict about the node, using a validity word (valid, invalid, true, false, not valid, holds, fails, or an obvious equivalent). Shorthand counts: "n1, n2 valid" asserts both; "n7328 revoked false" asserts n7328 is invalid; "6253: [7230, 9796] false" asserts n6253 is invalid.
3. NOT a claim: restating the given state ("n445 active=false", "n3731 active true"); saying a fact is "revoked" or "inactive" or "active" with no validity word; questions ("is n640 valid?"); conditions and hypotheticals ("if n1 is valid then...", "n1 would be valid under the old rule"); a verdict about a group as a whole ("group2 [9234] false" is about the group, not about n9234); copying the rule text.
4. If the text asserts a verdict on the same node more than once, record the LAST verdict it asserts as its own conclusion (models sometimes change their mind, or first work under one rule and then under another).
5. Include the queried result itself when the reasoning text states its verdict (e.g. "So n5184 false", "Thus n4091 ... => true").
6. If you genuinely cannot tell whether something is an asserted verdict, still give your best reading in `claims` and also list that node id in `uncertain`.

Do this by reading the texts yourself. Do NOT write a regex or any pattern-matching program to find the claims; that would defeat the purpose. You may use a small script only to load and print the texts and to save your JSON.

## Output

A UTF-8 JSON file with this shape:

```json
[{"index": 0, "claims": {"n7230": 0, "n6871": 1}, "uncertain": ["n640"], "note": "optional short note"}, ...]
```

One object per text, all 24, in order; `claims` may be empty. Check the file parses as JSON and has 24 entries before you finish. Do not modify any other file.

## Report back

In a few lines: how many claims you recorded in total, how many you marked uncertain, and the kinds of phrasing you found hardest to classify (with one short example each).
