"""DiLu's prompt and answer parsing, ported from dilu/driver_agent/driverAgent.py
(PJLab-ADG/DiLu, Apache-2.0). Strings are byte-identical to the released code
(tests/test_llm_prompt.py checks them against third_party/dilu_src when it is present).

Messages = system, then (human_question, LLM_response) for each retrieved memory, then the
final human message (DriverAgent.few_shot_decision). Parsing: the LAST `#### <0-4>` anywhere in
the reply (models sometimes add text after it, where DiLu's split('####')[-1] would fail), then
DiLu's output-check prompt, then IDLE as a parse failure.
"""
from __future__ import annotations

import re
import textwrap

delimiter = "####"

# run_dilu.py passes this (typo included) as driving_intensions.
DRIVING_INTENTION = "Drive safely and avoid collisons"

SYSTEM_MESSAGE = textwrap.dedent(f"""\
        You are ChatGPT, a large language model trained by OpenAI. Now you act as a mature driving assistant, who can give accurate and correct advice for human driver in complex urban driving scenarios.
        You will be given a detailed description of the driving scenario of current frame along with your history of previous decisions. You will also be given the available actions you are allowed to take. All of these elements are delimited by {delimiter}.

        Your response should use the following format:
        <reasoning>
        <reasoning>
        <repeat until you have a decision>
        Response to user:{delimiter} <only output one `Action_id` as a int number of you decision, without any action name or explanation. The output decision must be unique and not ambiguous, for example if you decide to decelearate, then output `4`>

        Make sure to include {delimiter} to separate every step.
        """)
# DiLu's source has trailing spaces on some lines; restore them explicitly (editors strip them).
SYSTEM_MESSAGE = SYSTEM_MESSAGE.replace("then output `4`>\n", "then output `4`> \n")


def human_message(scenario_description: str, available_actions: str,
                  driving_intensions: str = DRIVING_INTENTION) -> str:
    m = f"""\
        Above messages are some examples of how you make a decision successfully in the past. Those scenarios are similar to the current scenario. You should refer to those examples to make a decision for the current scenario.

        Here is the current scenario:
        {delimiter} Driving scenario description:
        {scenario_description}
        {delimiter} Driving Intensions:
        {driving_intensions}
        {delimiter} Available actions:
        {available_actions}

        You can stop reasoning once you have a valid action to take.
        """
    m = m.replace("        ", "")
    m = m.replace("for the current scenario.\n\nHere", "for the current scenario. \n\nHere")
    return m.replace("valid action to take.\n", "valid action to take. \n")


def build_messages(scenario_description: str, available_actions: str, fewshots: list[dict],
                   driving_intensions: str = DRIVING_INTENTION) -> list[dict]:
    """fewshots: retrieved memories (dicts with human_question, LLM_response), most similar first."""
    msgs = [{"role": "system", "content": SYSTEM_MESSAGE}]
    for f in fewshots:
        msgs.append({"role": "user", "content": f["human_question"]})
        msgs.append({"role": "assistant", "content": f["LLM_response"]})
    msgs.append({"role": "user", "content": human_message(scenario_description, available_actions, driving_intensions)})
    return msgs


def check_message(decision_action: str) -> str:
    """DiLu's output-check prompt (sent alone as one human message; indentation as in DiLu)."""
    m = f"""
            You are a output checking assistant who is responsible for checking the output of another agent.

            The output you received is: {decision_action}

            Your should just output the right int type of action_id, with no other characters or delimiters.
            i.e. :
            | Action_id | Action Description                                     |
            |--------|--------------------------------------------------------|
            | 0      | Turn-left: change lane to the left of the current lane |
            | 1      | IDLE: remain in the current lane with current speed   |
            | 2      | Turn-right: change lane to the right of the current lane|
            | 3      | Acceleration: accelerate the vehicle                 |
            | 4      | Deceleration: decelerate the vehicle                 |


            You answer format would be:
            {delimiter} <correct action_id within 0-4>
            """
    return m.replace("of another agent.\n\n", "of another agent.\n" + " " * 12 + "\n", 1)


_ACTION_RE = re.compile(r"####\s*\**\s*`?([0-4])\b")


def parse_action(text: str | None) -> int | None:
    """The last `#### <0-4>` in the reply (tolerates `**`/backticks), else DiLu's strict
    int(text.split('####')[-1]). None if neither works."""
    if not text:
        return None
    hits = _ACTION_RE.findall(text)
    if hits:
        return int(hits[-1])
    try:
        a = int(text.split(delimiter)[-1])
        return a if 0 <= a <= 4 else None
    except ValueError:
        return None


def decision_tail(text: str | None) -> str:
    """What DiLu hands to the check prompt: the text after the last ####."""
    return (text or "").split(delimiter)[-1]


def parse_check_reply(text: str | None) -> int | None:
    """Parse the check prompt's reply: `#### n`, a bare int, or a single 0-4 digit."""
    a = parse_action(text)
    if a is not None:
        return a
    digits = re.findall(r"\b([0-4])\b", text or "")
    return int(digits[-1]) if digits else None


# ---------------- E4: short-answer variant (not DiLu; 2026-11-30) ----------------
# Same scene description, memories and action list, but the model is asked for the decision only.
# Few-shot answers are trimmed to their final `#### n`. Selected per backend with `prompt: short`.
SHORT_SYSTEM_MESSAGE = textwrap.dedent(f"""\
        You are a mature driving assistant, who can give accurate and correct advice for human driver in complex urban driving scenarios.
        You will be given a detailed description of the driving scenario of current frame. You will also be given the available actions you are allowed to take. All of these elements are delimited by {delimiter}.

        Respond with only `{delimiter} <Action_id>`: one int number for your decision, with no reasoning, action name or explanation. For example, if you decide to decelerate, respond `{delimiter} 4`.
        """)

SHORT_INSTRUCTION = f"Respond with only `{delimiter} <Action_id>` and nothing else."


def short_answer(llm_response: str) -> str:
    """A memory's answer trimmed to its decision line."""
    a = parse_action(llm_response)
    return f"{delimiter} {a}" if a is not None else llm_response.strip().splitlines()[-1]


def _shorten_question(q: str) -> str:
    return q.replace("You can stop reasoning once you have a valid action to take.", SHORT_INSTRUCTION)


def build_messages_short(scenario_description: str, available_actions: str, fewshots: list[dict],
                         driving_intensions: str = DRIVING_INTENTION) -> list[dict]:
    msgs = [{"role": "system", "content": SHORT_SYSTEM_MESSAGE}]
    for f in fewshots:
        msgs.append({"role": "user", "content": _shorten_question(f["human_question"])})
        msgs.append({"role": "assistant", "content": short_answer(f["LLM_response"])})
    msgs.append({"role": "user", "content": _shorten_question(
        human_message(scenario_description, available_actions, driving_intensions))})
    return msgs
