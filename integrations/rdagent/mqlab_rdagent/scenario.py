"""RD-Agent 1.0.0 components for the lab. RD-Agent supplies the loop, the trace and the session log; the words the
model is given, the validation of what it proposes, and the whole evaluation come from the lab (`mqlab.experiments`),
so this driver and the lab's native code proposer hold every model to the same contract."""
from __future__ import annotations

import json
import os

from rdagent.components.workflow.conf import BasePropSetting
from rdagent.core.developer import Developer
from rdagent.core.experiment import Experiment, FBWorkspace, Task
from rdagent.core.proposal import Experiment2Feedback, Hypothesis, Hypothesis2Experiment, HypothesisFeedback, HypothesisGen, Trace
from rdagent.core.scenario import Scenario
from rdagent.oai.llm_utils import APIBackend

from mqlab import Lab
from mqlab.experiments import proposers
from mqlab.experiments.generated import run_generated
from mqlab.experiments.workflow import available_universes


def ask(system: str, user: str) -> dict:
    # LiteLLM's model registry can drop response_format for NIM's custom model IDs.
    # extra_body forwards the same JSON mode directly to the OpenAI-compatible endpoint.
    json_mode = {"type": "json_object"}
    text = APIBackend().build_messages_and_create_chat_completion(
        user_prompt=user, system_prompt=system, response_format=json_mode, extra_body={"response_format": json_mode})
    result = json.loads(text)
    if not isinstance(result, dict):
        raise ValueError("model must return a JSON object")
    return result


class LabScenario(Scenario):
    def __init__(self) -> None:
        self.universes = available_universes()
        keys = [k for k in os.environ.get("MQLAB_RDAGENT_UNIVERSES", "").split(",") if k]     # chosen by the pipeline: horizon, testable, --universe
        if keys:
            missing = [k for k in keys if k not in self.universes]
            if missing:
                raise ValueError(f"unknown or unavailable research universe: {missing}")
            self.universes = {k: self.universes[k] for k in keys}

    @property
    def background(self) -> str:
        return "Multi-market quantitative research on real histories. Research, backtest, and paper only."

    @property
    def rich_style_description(self) -> str:
        return self.background

    @property
    def experiment_setting(self) -> str:
        return proposers.JUDGING

    def get_source_data_desc(self, task: Task | None = None) -> str:
        return json.dumps(self.universes, separators=(",", ":"))

    def get_scenario_all_desc(self, task=None, filtered_tag=None, simple_background=None) -> str:
        lab = Lab()
        try:
            return proposers.lab_brief(self.universes, lab.db)      # with the bar each universe sets
        finally:
            lab.db.close()

    def get_runtime_environment(self) -> str:
        return "Offline Docker with pandas and NumPy, 512 MiB memory, 45 seconds per history slice."


class LabHypothesis(Hypothesis):
    def __init__(self, proposal: dict) -> None:
        super().__init__(proposal["title"], proposal["reason"], proposal["reason"], "", "", "")
        self.proposal = proposal


class Proposer(HypothesisGen):
    def gen(self, trace: Trace, plan=None) -> LabHypothesis:
        lab = Lab()
        try:
            memory = proposers.research_memory(lab.db)
            session = [{"hypothesis": str(exp.hypothesis), "feedback": str(feedback)} for exp, feedback in trace.hist]
            used = proposers.used_titles(lab.db)
            error = ""
            for _ in range(4):
                try:
                    proposal = proposers.check_proposal(
                        ask(self.scen.get_scenario_all_desc(), proposers.proposal_prompt(memory, session) + error), self.scen.universes, used)
                    return LabHypothesis(proposers.check_novelty(lab.db, proposal, self.scen.universes, ask))
                except ValueError as exc:
                    error = f"\nYour last reply was not usable: {exc}"
            raise ValueError("four model proposals failed validation or repeated earlier ideas" + error[:300])
        finally:
            lab.db.close()


class ToExperiment(Hypothesis2Experiment):
    def convert(self, hypothesis: LabHypothesis, trace: Trace) -> Experiment:
        task = Task(name=hypothesis.hypothesis, description=hypothesis.reason)
        experiment = Experiment([task], hypothesis=hypothesis)
        experiment.sub_workspace_list[0] = FBWorkspace(target_task=task)
        experiment.lab_hypothesis = proposers.to_hypothesis(hypothesis.proposal, trace.scen.universes, "rdagent")
        return experiment


class Coder(Developer):
    def write(self, exp: Experiment, error: str = "") -> str:
        workspace = exp.sub_workspace_list[0]
        previous = workspace.file_dict.get("signal.py", "")
        code = proposers.extract_code(ask(proposers.CONTRACT, proposers.coding_prompt(exp.lab_hypothesis, error, previous)))
        workspace.inject_files(**{"signal.py": code})
        return code

    def develop(self, exp: Experiment) -> Experiment:
        try:
            self.write(exp)
        except Exception as exc:
            exp.coding_error = f"{type(exc).__name__}: {exc}"
        return exp


class Runner(Developer):
    def develop(self, exp: Experiment) -> Experiment:
        lab = Lab()
        try:
            code = exp.sub_workspace_list[0].file_dict.get("signal.py")
            coder = Coder(self.scen)
            exp.result = run_generated(lab, exp.lab_hypothesis, code, lambda error: coder.write(exp, error),
                                       coding_error=getattr(exp, "coding_error", "no generated file"))
            lab.db.export_jsonl()
        finally:
            lab.db.close()
        print("MQLAB_VERDICT " + json.dumps(exp.result), flush=True)
        return exp


class Feedback(Experiment2Feedback):
    def generate_feedback(self, exp: Experiment, trace: Trace, exception: Exception | None = None) -> HypothesisFeedback:
        result = exp.result
        return HypothesisFeedback(reason=result["reason"], decision=result["verdict"] == "promising",
                                  observations=json.dumps(proposers.feedback_line(result)), hypothesis_evaluation=result["verdict"])


class LabSettings(BasePropSetting):
    scen: str = "mqlab_rdagent.scenario.LabScenario"
    hypothesis_gen: str = "mqlab_rdagent.scenario.Proposer"
    hypothesis2experiment: str = "mqlab_rdagent.scenario.ToExperiment"
    coder: str = "mqlab_rdagent.scenario.Coder"
    runner: str = "mqlab_rdagent.scenario.Runner"
    summarizer: str = "mqlab_rdagent.scenario.Feedback"
