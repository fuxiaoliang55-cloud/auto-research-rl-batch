"""Translate observable residuals into proposals for a policy-blind task synthesizer."""
from modules.pattern_miner import features, transcript_id


def synthesis_inputs(records, clause):
    if clause is None:
        return []
    tasks = {}
    for record in records:
        history = record["transcript"]
        if features(history)[clause["feature"]] < clause["minimum"]:
            continue
        utterances = [turn["content"] for turn in history if turn["role"] == "user"]
        if not utterances:
            continue
        key = transcript_id(history)
        tasks[key] = {"id": key, "slice": clause["feature"], "user_utterances": utterances}
    return list(tasks.values())


def verified_cases(proposals, synthesize, has_legal_solution, seed, compute=1):
    seen = set()
    cases = []
    for case in synthesize(proposals, seed=seed, compute_multiplier=compute):
        if case["id"] in seen:
            raise ValueError("Synthesizer returned duplicate task IDs")
        seen.add(case["id"])
        if has_legal_solution(case):
            cases.append(case)
    return cases
