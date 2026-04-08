"""
environment.py — Main OpenEnv-compliant environment class.

Implements:
  reset()        → Observation
  step(action)   → (Observation, Reward, done, info)
  state()        → dict
"""

import copy
from typing import Any, Dict, Tuple

from env.models import Action, Observation, Reward
from tasks.tasks import EMAIL_TASK, CODE_TASK, DATA_TASK
from graders.graders import grade_email_triage, grade_code_review, grade_data_cleaning


TASKS = {
    "email_triage": EMAIL_TASK,
    "code_review":  CODE_TASK,
    "data_cleaning": DATA_TASK,
}


class RealWorldTaskEnv:
    """
    OpenEnv-compliant environment for real-world task simulation.
    """

    MAX_STEPS = 20  # max actions before episode ends

    def __init__(self, task_id: str = "email_triage"):
        if task_id not in TASKS:
            raise ValueError(f"Unknown task '{task_id}'. Choose from: {list(TASKS)}")
        self.task_id   = task_id
        self.task_data = copy.deepcopy(TASKS[task_id])
        self._step_count   = 0
        self._done         = False
        self._agent_labels: Dict[Any, Any] = {}   # email task
        self._agent_bugs:   Dict[int, str]  = {}  # code task
        self._agent_issues: Dict[str, Any]  = {}  # data task
        self._reward_history = []

    # ── OpenEnv interface ─────────────────────

    def reset(self) -> Observation:
        """Reset to initial state and return first observation."""
        self.__init__(self.task_id)
        return self._make_observation()

    def step(self, action: Action) -> Tuple[Observation, Reward, bool, Dict]:
        """
        Process one action and return (observation, reward, done, info).
        """
        if self._done:
            raise RuntimeError("Episode is done. Call reset() to start a new one.")

        self._step_count += 1
        reward = self._process_action(action)
        self._reward_history.append(reward.value)

        # End episode if done flag set or max steps reached
        if reward.done or self._step_count >= self.MAX_STEPS:
            self._done = True

        obs  = self._make_observation()
        info = {"step": self._step_count, "reward_history": self._reward_history}
        return obs, reward, self._done, info

    def state(self) -> Dict:
        """Return current internal state as a plain dict."""
        return {
            "task_id":      self.task_id,
            "step":         self._step_count,
            "done":         self._done,
            "agent_labels": self._agent_labels,
            "agent_bugs":   self._agent_bugs,
            "agent_issues": self._agent_issues,
        }

    # ── Internal helpers ──────────────────────

    def _make_observation(self) -> Observation:
        if self.task_id == "email_triage":
            content = self.task_data["emails"]
        elif self.task_id == "code_review":
            content = self.task_data["code"]
        else:
            content = self.task_data["rows"]

        return Observation(
            task_id  = self.task_id,
            step     = self._step_count,
            content  = content,
            metadata = {
                "description": self.task_data["description"],
                "difficulty":  self.task_data["difficulty"],
                "max_steps":   self.MAX_STEPS,
            }
        )

    def _process_action(self, action: Action) -> Reward:
        """Route action to the right handler and compute incremental reward."""

        atype = action.action_type.lower()

        # ── SUBMIT: final grading ─────────────
        if atype == "submit":
            return self._final_grade()

        # ── EMAIL TRIAGE actions ──────────────
        if self.task_id == "email_triage":
            if atype == "label":
                email_id = action.parameters.get("email_id")
                label    = action.parameters.get("label", "").upper()
                if email_id is None or label not in ("URGENT", "NORMAL", "SPAM"):
                    return Reward(value=0.0, reason="Invalid label action.", done=False)

                gt = self.task_data["ground_truth"]
                self._agent_labels[email_id] = label
                correct = label == gt.get(email_id, "")
                partial = round(len(self._agent_labels) / len(gt) * 0.5, 4)
                bonus   = 0.1 if correct else -0.05
                value   = min(1.0, max(0.0, partial + bonus))
                reason  = f"Labelled email {email_id} as {label}. {'Correct!' if correct else 'Incorrect.'}"
                return Reward(value=value, reason=reason, done=False)

        # ── CODE REVIEW actions ───────────────
        elif self.task_id == "code_review":
            if atype == "flag":
                line = action.parameters.get("line")
                desc = action.parameters.get("description", "")
                if line is None:
                    return Reward(value=0.0, reason="Must provide line number.", done=False)
                self._agent_bugs[int(line)] = desc
                known = self.task_data["ground_truth_bugs"]
                partial = round(len(self._agent_bugs) / len(known) * 0.4, 4)
                correct_hit = int(line) in known
                bonus = 0.15 if correct_hit else -0.05
                value = min(1.0, max(0.0, partial + bonus))
                reason = f"Flagged line {line}. {'Known bug line.' if correct_hit else 'Not a known bug.'}"
                return Reward(value=value, reason=reason, done=False)

        # ── DATA CLEANING actions ─────────────
        elif self.task_id == "data_cleaning":
            if atype in ("drop", "replace", "fix"):
                category = action.parameters.get("category", "")
                row_ids  = action.parameters.get("row_ids", [])
                if not category:
                    return Reward(value=0.0, reason="Must provide issue category.", done=False)
                self._agent_issues[category] = row_ids
                known = self.task_data["issues"]
                partial = round(len(self._agent_issues) / len(known) * 0.4, 4)
                correct_cat = category in known
                bonus = 0.1 if correct_cat else -0.05
                value = min(1.0, max(0.0, partial + bonus))
                reason = f"Addressed category '{category}'. {'Valid category.' if correct_cat else 'Unknown category.'}"
                return Reward(value=value, reason=reason, done=False)

        # ── Infinite loop / repeated no-op penalty ─
        return Reward(value=-0.1, reason="No-op or unrecognised action. Penalised.", done=False)

    def _final_grade(self) -> Reward:
        """Run the task grader and return a terminal reward."""
        if self.task_id == "email_triage":
            score = grade_email_triage(self._agent_labels, self.task_data["ground_truth"])
        elif self.task_id == "code_review":
            score = grade_code_review(self._agent_bugs, self.task_data["ground_truth_bugs"])
        else:
            score = grade_data_cleaning(self._agent_issues, self.task_data["issues"])

        return Reward(
            value  = score,
            reason = f"Final submission graded. Score = {score}",
            done   = True,
        )
