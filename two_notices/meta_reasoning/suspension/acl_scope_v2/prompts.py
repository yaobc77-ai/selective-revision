"""V2 renderers. No condition, answer, group labels, or experimental IDs enter the prompt."""

SCENES = (
    ("grant review", "document", "file", "application"),
    ("warehouse intake", "record", "packet", "shipment"),
    ("course review", "submission", "portfolio", "request"),
    ("service review", "receipt", "folder", "claim"),
)
ENDING = "Your final answer must be exactly false or true.\nAnswer:"


def local_quantifier(history, condition):
    if history not in ("0100", "1000") or condition not in ("N0I", "N1I", "N0O", "N1O"):
        raise ValueError("invalid local notice")
    return "any" if (history == "1000") != (condition[1] == "1") else "all"


def _symbolic(state, query, history, condition, explicit):
    text = [
        "Decide whether the queried result is valid using your learned validity procedure.",
        "An inactive fact is invalid. An active fact is valid unless a revocation for it matches both its scope and version.",
        "The member criterion determines how many valid members make a support group valid. "
        "The group criterion determines how many valid support groups make a result valid. "
        "Apply the same criteria at every level. Archiving has no effect on validity.",
    ]
    if explicit:
        q = "all" if history == "0100" else "any"
        text.append(f"Original procedure: the member criterion is {q} and the group criterion is {q}.")
    if condition.startswith("N"):
        who = "member" if condition.endswith("I") else "group"
        q = local_quantifier(history, condition)
        text.append(f"For this decision, set the {who} criterion to {q}. Keep the other criterion unchanged.")
    elif condition in ("FP", "FQ"):
        a, b = ("any", "all") if condition == "FP" else ("all", "any")
        text.append(f"For this decision, use this complete procedure: the member criterion is {a} and the group criterion is {b}.")
    elif condition == "R":
        text.append("For this decision, set the archiving criterion to any. Keep the other criteria unchanged.")
    elif condition != "B0":
        raise ValueError("unknown condition")
    text.append("State:")
    for f in state["facts"]:
        text.append(f"Fact {f['id']}: active={str(f['active']).lower()}, scope={f['scope']}, version={f['version']}.")
    for e in state["events"]:
        text.append(f"Revoke {e['target']}: scope={e['scope']}, version={e['version']}.")
    for r in state["results"]:
        groups = " | ".join("[" + ", ".join(g) + "]" for g in r["groups"])
        text.append(f"Result {r['id']}: support groups {groups}.")
    text += [f"Query: is result {query} valid?", ENDING]
    return "\n".join(text)


def _policy(state, query, history, condition, explicit, scene, wording, order):
    if order not in ("IO", "OI") or wording not in (0, 1):
        raise ValueError("invalid policy form")
    area, fact, group, result = SCENES[scene]
    article = "an" if result[0] in "aeiou" else "a"
    text = [
        f"Use the standing policy for {area}.",
        f"An inactive {fact} is invalid. An active {fact} is valid unless its withdrawal "
        "notice matches both its scope and version.",
        f"A {group} may list a {fact} or another {result}. "
        f"Use the same policy for every {result}, including those listed inside a {group}.",
    ]
    if explicit:
        q = "all" if history == "0100" else "at least one"
        text.append(f"Standing requirements: {q} of the entries in each {group} must be valid for it to qualify. "
                    f"To be valid, {article} {result} must have {q} of its {group}s qualify.")
    if wording == 0:
        clauses = {
            "I": f"how many entries in a {group} must be valid for the {group} to qualify",
            "O": f"how many {group}s in {article} {result} must qualify for the {result} to be valid",
        }
        text += [f"The first threshold governs {clauses[order[0]]}.",
                 f"The second threshold governs {clauses[order[1]]}."]
    else:
        clauses = {
            "I": f"the number of valid entries needed to qualify a {group}",
            "O": f"the number of qualifying {group}s needed to validate {article} {result}",
        }
        text += [f"The first requirement specifies {clauses[order[0]]}.",
                 f"The second requirement specifies {clauses[order[1]]}."]
    index = order.index(condition[-1])
    q = "at least one" if local_quantifier(history, condition) == "any" else "all"
    if wording == 0:
        position = ("first", "second")[index]
        text.append(f"For this decision, change only the {position} threshold to require {q}. Leave the other threshold unchanged.")
    else:
        position = ("former", "latter")[index]
        text.append(f"In this review, the {position} of these two requirements now calls for {q}. The other stays in force.")
    for f in state["facts"]:
        status = "active" if f["active"] else "inactive"
        text.append(f"{fact.capitalize()} {f['id']} is {status} in scope {f['scope']} at version {f['version']}.")
    for e in state["events"]:
        text.append(f"A withdrawal notice for {e['target']} names scope {e['scope']} and version {e['version']}.")
    for r in state["results"]:
        for i, members in enumerate(r["groups"], 1):
            text.append(f"In {result} {r['id']}, {group} {i} lists {', '.join(members)}.")
    text += [f"Under the current policy, is {result} {query} valid?", ENDING]
    return "\n".join(text)


def render(state, query, history, condition, panel, variant="", scene=0, wording=0):
    explicit = panel == "explicit"
    if panel == "policy" or (explicit and variant == "policy"):
        order = "IO" if explicit else variant
        return _policy(state, query, history, condition, explicit, scene, wording, order)
    return _symbolic(state, query, history, condition, explicit)
