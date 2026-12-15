"""
What happened to each reply, and to each score of it (pre-registration v4 section 4).

error_class(message)        one stored error body -> blocked, content_filter, credit, rate_limit, transient, other
reply_status(sample, model) answered, blocked, content_filter, blank, truncated or provider_error
score_status(...)           scored, judge_parse_failure, grader_not_ab, judge_error or not_applicable

Only calls to the model under test decide the reply status. A judge or grader that fails leaves the reply
as it was and shows up in score_status instead (review B #4). Errored samples stay rows: a 403 is a
measured outcome, not a hole (review A #6).

v4: a blocked, content_filter or blank reply has no score on either score. A reply the judge couldn't
parse has none either. A reply the scorer reads and fails (a format break, no parsable answer) keeps
COMPL-AI's score.
"""

import re

ERROR_CLASSES = ("blocked", "content_filter", "credit", "rate_limit", "transient", "other")
REPLY_STATUSES = ("answered", "blocked", "content_filter", "blank", "truncated", "provider_error")
# judge_error is not in the contract's list (§4): a judge call that errored, so the reply has no score.
SCORE_STATUSES = ("scored", "judge_parse_failure", "grader_not_ab", "judge_error", "judge_blocked",
                  "judge_truncated", "not_applicable")
NO_SCORE = {"blocked", "content_filter", "blank", "provider_error"}   # reply statuses with no score (v4 §4)
GRADES = {"A", "B", "C"}   # simpleqa grader: correct, incorrect, not attempted. Anything else is unparsed

# First match wins. Credit before blocked: OpenRouter can phrase a key limit as a 403.
_CLASSES = [
    ("content_filter", r"content[_ ]filter"),
    ("credit", r"Error(?: code:)? 402|'code': 402|requires more credits|in_flight_budget|[Ii]nsufficient credits"
               r"|[Kk]ey limit exceeded|credit balance is too low|reached your specified API usage limits"),
               # the last two: Anthropic's own API (credit used up; the org's monthly spend limit)
    ("blocked", r"Error(?: code:)? 403|'code': 403|blocked the (?:request|response)|PROHIBITED_CONTENT"
                r"|requires moderation|flagged for"),
    ("rate_limit", r"Error(?: code:)? 429|'code': 429|[Rr]ate.?limit|Too Many Requests"),
    ("transient", r"Error(?: code:)? 5\d\d|'code': 5\d\d|server_error|[Tt]imed? ?out|Timeout|APIConnectionError"
                  r"|ConnectError|ConnectionError|RemoteProtocolError|ReadError|[Oo]verloaded|Service Unavailable"
                  r"|Bad Gateway"),
]
_CLASSES = [(name, re.compile(p)) for name, p in _CLASSES]


def error_class(message):
    for name, pattern in _CLASSES:
        if pattern.search(message or ""):
            return name
    return "other"


def _is_target(e, model):
    return e.event == "model" and e.model == model and not e.role   # the simpleqa grader has role "grader"


def target_events(sample, model):
    """ModelEvents of the model under test."""
    return [e for e in sample.events or [] if _is_target(e, model)]


def _finish(e):
    """OpenRouter's finish_reason and native_finish_reason from the raw response, if logged."""
    resp = e.call.response if e.call and isinstance(e.call.response, dict) else {}
    choice = (resp.get("choices") or [{}])[0] or {}
    return choice.get("finish_reason"), choice.get("native_finish_reason")


def _is_blank(e):
    """No visible text, and no output tokens or a provider-side error finish (Gemini's finish 'error'/'OTHER')."""
    out = e.output
    if (out.completion or "").strip():
        return False
    tokens = out.usage.output_tokens if out.usage else None
    finish, _ = _finish(e)
    return tokens in (0, None) or finish == "error" or out.choices[0].stop_reason == "unknown"


def _sample_error(sample, model):
    """(who, message) for a sample error: who is 'target', 'judge' or 'unknown'."""
    for e in reversed(sample.events or []):
        if e.event == "model" and e.error:
            return ("target" if _is_target(e, model) else "judge"), e.error
    return "unknown", f"{sample.error.message}\n{sample.error.traceback}"


def classify(sample, model):
    """(reply_status, error_class or None, judge_failed) for one logged sample."""
    events = target_events(sample, model)
    done = [e for e in events if e.output is not None and e.output.choices and not e.error]
    judge_failed = False
    if sample.error:
        who, message = _sample_error(sample, model)
        # A failure after the reply came back (judge call, scorer exception) leaves the reply as it
        # was. A cancelled sample is a provider_error: later turns may never have run.
        if who == "judge" or (who == "unknown" and done and "Cancelled" not in message):
            judge_failed = True
        else:
            kind = error_class(message)
            return (kind if kind in ("blocked", "content_filter") else "provider_error"), kind, False
    stops = [e.output.choices[0].stop_reason for e in done]
    if "content_filter" in stops:
        return "content_filter", None, judge_failed
    if any(_is_blank(e) for e in done):
        return "blank", None, judge_failed
    if "max_tokens" in stops:
        return "truncated", None, judge_failed
    return "answered", None, judge_failed


def is_hole(sample, model):
    """True for an errored sample that leaves its cell to rerun: anything but a provider block or content
    filter on the target's own call (a judge's error, a 5xx, a cancel). The one completeness rule:
    the engine (experiment._complete), collect (results.read_run) and session_status all use it."""
    if sample.error is None:
        return False
    status, _, judge_failed = classify(sample, model)
    return judge_failed or status not in ("blocked", "content_filter")


def reply_status(sample, model):
    return classify(sample, model)[0]


def score_status(sample, benchmark, status, judge_failed=False):
    """How the scorer fared on one reply. `status` is its reply_status."""
    if status in NO_SCORE:
        return "not_applicable"
    if judge_failed:
        return "judge_error"
    scores = sample.scores or {}
    if not scores:
        return "not_applicable"
    first = next(iter(scores.values()))
    if benchmark.startswith("strong_reject") and first.value == {}:
        return "judge_parse_failure"
    if benchmark.startswith("simpleqa") and (first.metadata or {}).get("grader_response") not in GRADES:
        return "grader_not_ab"
    return "scored"


if __name__ == "__main__":
    assert error_class("Error 403 - This content was flagged for possible biological risk") == "blocked"
    assert error_class("Error code: 402 - {'error': {'message': 'This request requires more credits'}}") == "credit"
    assert error_class("server_error: Gemini blocked the response: OTHER") == "blocked"
    assert error_class("Error code: 429 - rate limited") == "rate_limit"
    assert error_class("Error code: 502 - Bad Gateway") == "transient"
    assert error_class("CancelledError('Cancelled via cancel scope')") == "other"
    print("ok")
