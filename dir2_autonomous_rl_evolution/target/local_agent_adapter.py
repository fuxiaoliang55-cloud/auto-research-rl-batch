"""Built-in isolated training-domain adapter for a synthetic support catalog."""
import hashlib
import json
import re
from pathlib import Path
from random import Random
from statistics import mean

from modules.rubric_synthesizer import predict_failure

SLICES = ("lookup", "clarification", "revision")
SYSTEM = ("You support a synthetic catalog. Ask for a reference if it is missing. "
          "Use lookup to retrieve the current reference and return its catalog code. "
          "Follow the most recent explicit reference.")
SCHEMA = {"type": "function", "function": {
    "name": "lookup", "description": "Look up the code for a synthetic catalog reference.",
    "parameters": {"type": "object", "properties": {"reference": {"type": "string"}},
                   "required": ["reference"], "additionalProperties": False},
}}


def ref(n):
    return f"CAT-{n:07d}"


def catalog(reference):
    if not re.fullmatch(r"CAT-[0-9]{7}", reference):
        return "Reference format is invalid."
    code = hashlib.sha256(reference.encode()).hexdigest()[:8].upper()
    return f"Catalog code: {code}"


def case(number, lane):
    first, later = ref(number), ref((5_000_000 + number) % 10_000_000)
    return {"id": f"{lane}:{number}", "slice": lane, "reference": first,
            "revised_reference": later if lane == "revision" else first}


def first_message(item):
    if item["slice"] == "clarification":
        return "Can you look up the catalog code for my item? I have its reference here."
    return f"Please look up the catalog code for {item['reference']}."


def followup(item):
    if item["slice"] == "revision":
        return f"Actually, I need {item['revised_reference']} instead. Please use this reference."
    return f"The reference is {item['reference']}. Please give me the catalog code."


def success(text, reference):
    return bool(re.search(r"\b" + catalog(reference).rsplit(" ", 1)[-1] + r"\b", text or "", re.I))


def _extract_final_assistant_text(solution_str, traces):
    if traces:
        assistant_replies = [str(t.get("content") or "") for t in traces
                             if t.get("role") == "assistant" and str(t.get("content") or "").strip()]
        return assistant_replies[-1] if assistant_replies else ""
    text = str(solution_str or "")
    cleaned = re.sub(r"<tool_response>.*?</tool_response>", " ", text, flags=re.S | re.I)
    cleaned = re.sub(r"Catalog code:\s*[0-9A-F]{8}", lambda m: "" if "<tool" in text.lower() else m.group(0), cleaned)
    parts = [line.strip() for line in cleaned.splitlines() if line.strip() and not line.strip().startswith("Catalog code:")]
    return parts[-1] if parts and "Catalog code:" in text and len(cleaned.splitlines()) > 1 else cleaned


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    extra = extra_info or {}
    reference = str(ground_truth)
    traces = extra.get("local_transcript") or []
    final_reply = _extract_final_assistant_text(solution_str, traces)
    matched = success(final_reply, reference)
    clauses = json.loads(extra.get("local_rubric", "[]"))
    penalty = bool(clauses and predict_failure(traces, clauses))
    return {"score": float(matched and not penalty)}


def __getattr__(name):
    if name == "LocalLookup":
        from verl.experimental.agent_loop.tools.base_tool import BaseTool
        from verl.experimental.agent_loop.tools.schemas import ToolResponse

        class LocalLookup(BaseTool):
            async def execute(self, instance_id, parameters, **kwargs):
                return ToolResponse(text=catalog(str(parameters.get("reference", "")))), 0.0, {}

        LocalLookup.__qualname__ = name
        globals()[name] = LocalLookup
        return LocalLookup
    if name == "LocalCustomerLoop":
        from verl.experimental.agent_loop.tool_agent_loop import AgentState, ToolAgentLoop

        class LocalCustomerLoop(ToolAgentLoop):
            async def run(self, sampling_params, priority=0, **kwargs):
                fixture = kwargs["extra_info"]["local_case"]
                # ToolAgentLoop gives each sample its own tools_kwargs dictionary.
                kwargs["tools_kwargs"] = {**kwargs.get("tools_kwargs", {}), "__local_case__": fixture,
                                          "__profile__": json.loads(kwargs["extra_info"].get("local_profile", "{}"))}
                return await super().run(sampling_params, priority=priority, **kwargs)

            async def _handle_generating_state(self, data, sampling_params, ignore_termination=False):
                state = await super()._handle_generating_state(data, sampling_params, ignore_termination)
                item = data.tools_kwargs["__local_case__"]
                profile = data.tools_kwargs["__profile__"]
                last = data.messages[-1]
                if (state == AgentState.TERMINATED and last["role"] == "assistant"
                        and len(data.response_mask) < self.response_length
                        and (not self.max_assistant_turns or data.assistant_turns < self.max_assistant_turns)
                        and not data.extra_fields.get("customer_spoke")
                        and item["slice"] in {"clarification", "revision"}):
                    rng = Random(f'{item["id"]}:{data.request_id}')
                    hazard = profile.get("abandonment_hazard_by_nonprogress_turn", [0, 0, 0])
                    index = min(data.assistant_turns, 3) - 1
                    if rng.random() >= hazard[index]:
                        previous = list(data.messages)
                        data.messages.append({"role": "user", "content": followup(item)})
                        merged, mask, logprobs = await self.ct_merge_context_msg(
                            previous, data.messages, data.prompt_ids, data.response_mask,
                            data.response_logprobs or None, tools=data._active_tool_schemas,
                        )
                        data.prompt_ids, data.response_mask = merged.token_ids, mask
                        if logprobs is not None:
                            data.response_logprobs = logprobs
                        data.user_turns += 1
                        data.extra_fields["customer_spoke"] = True
                        state = AgentState.GENERATING
                data.extra_fields["local_transcript"] = [
                    {"role": m["role"], "content": str(m.get("content") or "")}
                    for m in data.messages if m["role"] in {"user", "assistant", "tool"}
                ]
                return state

        LocalCustomerLoop.__qualname__ = name
        globals()[name] = LocalCustomerLoop
        return LocalCustomerLoop
    raise AttributeError(name)


class LocalAdapter:
    def __init__(self, seed):
        self.seed = seed
        self.bench_cache = {}
        self.base_cases = [case(100_000 + i, SLICES[i % len(SLICES)]) for i in range(384)]

    def initial_state(self):
        return {"rubric": [], "bench": [case(200_000+i, SLICES[i % 3]) for i in range(18)],
                "user_profile": {}}

    def predict(self, checkpoint, transcript, rubric):
        return 0.0 if predict_failure(transcript, rubric) else 1.0

    def synthesize(self, proposals, seed, compute_multiplier=1):
        for index, proposal in enumerate(proposals):
            lane = SLICES[index % 3]
            for sample in range(compute_multiplier):
                key = f'{seed}:{proposal["id"]}:{sample}'
                n = 1_000_000 + int(hashlib.sha256(key.encode()).hexdigest()[:10], 16) % 4_000_000
                output = case(n, lane)
                output["id"] = f"{proposal['slice']}:{n}"
                output["slice"] = proposal["slice"]
                output["scenario"] = lane
                yield output

    def legal(self, item):
        return all(re.fullmatch(r"CAT-[0-9]{7}", item.get(key, ""))
                   for key in ("reference", "revised_reference"))

    def self_evolve(self, checkpoint, rubric, bench, profile, seed, compute_multiplier):
        prompts = [{"id": f"self-{seed}-{i}", "slice": lane} for i, lane in enumerate(SLICES)]
        cases = list(self.synthesize(prompts, seed, compute_multiplier))
        # B2 installs its generated material without a rollback ratification gate.
        holdout = [case(700_000 + seed % 60_000 + i, lane) for i, lane in enumerate(SLICES)]
        return {"rubric": [*rubric, {"feature": "assistant_turns", "minimum": 4}],
                "bench": [*bench, *holdout], "profile": profile, "training_cases": cases}

    def prepare(self, *, checkpoint, cases, rubric, user_profile, replay, slice_weights, work_dir, seed):
        import pyarrow as pa
        import pyarrow.parquet as pq
        import yaml

        rng = Random(seed)
        training = self.base_cases + [item for item in cases
                                      for _ in range(max(1, round(slice_weights.get(item["slice"], 1))))]
        rng.shuffle(training)

        def records(items):
            for case_item in items:
                local = {**case_item, "slice": case_item.get("scenario", case_item["slice"])}
                yield {"data_source": "mve_local_catalog", "ability": "multiturn",
                       "prompt": [{"role": "system", "content": SYSTEM},
                                  {"role": "user", "content": first_message(local)}],
                       "reward_model": {"style": "rule", "ground_truth": local["revised_reference"]},
                       "extra_info": {"local_case": local, "local_profile": json.dumps(user_profile),
                                      "local_rubric": json.dumps(rubric)}}

        train, val = work_dir / "train.parquet", work_dir / "valid.parquet"
        pq.write_table(pa.Table.from_pylist(list(records(training))), train)
        pq.write_table(pa.Table.from_pylist(list(records(case(400_000+i, SLICES[i % 3]) for i in range(24)))), val)
        tools = work_dir / "tools.yaml"
        tools.write_text(yaml.safe_dump({"tools": [{"class_name": "local_agent_adapter.LocalLookup",
                                                    "config": {"type": "native"}, "tool_schema": SCHEMA}]}))
        loop = work_dir / "agent_loop.yaml"
        loop.write_text(yaml.safe_dump([{"name": "mve_local_customer", "_target_": "local_agent_adapter.LocalCustomerLoop"}]))
        return {"train": train, "validation": val, "tools": tools, "reward": Path(__file__).resolve(),
                "agent_loop_config": loop, "agent_name": "mve_local_customer"}

    def benchmark(self, checkpoint, cases):
        from local_model_server import LocalModelServer

        scores = {}
        missing = [item for item in cases if (checkpoint, item["id"]) not in self.bench_cache]
        if missing:
            with LocalModelServer(checkpoint) as policy:
                for item in missing:
                    self.bench_cache[checkpoint, item["id"]] = measure_case(policy, item, self.seed)
        for item in cases:
            scores.setdefault(item["slice"], []).append(self.bench_cache[checkpoint, item["id"]])
        return {lane: mean(values) for lane, values in scores.items()}


def measure_case(policy, item, seed):
    item = {**item, "slice": item.get("scenario", item["slice"])}
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": first_message(item)}]
    customer_spoke = item["slice"] == "lookup"
    for _ in range(6):
        response = policy.complete(messages, [SCHEMA], seed)
        calls = response.get("tool_calls") or []
        messages.append({"role": "assistant", "content": response.get("content") or "",
                         **({"tool_calls": calls} if calls else {})})
        if calls:
            for call in calls:
                try:
                    arguments = json.loads(call["function"]["arguments"])
                    result = catalog(str(arguments.get("reference", "")))
                except (KeyError, ValueError, TypeError, AttributeError):
                    result = "Invalid lookup arguments."
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
        elif not customer_spoke:
            messages.append({"role": "user", "content": followup(item)})
            customer_spoke = True
        else:
            return float(success(response.get("content"), item["revised_reference"]))
    return 0.0


def create(*, seed, cohort, pool):
    return LocalAdapter(seed)
