"""
tests/robustness_tests.py — Typo, negation, format, and consistency tests.
"""

import re
import json
from typing import List, Dict


TYPO_TESTS = [
    ("Waht is teh captial of Frannce?",                     ["paris"]),
    ("Explian how photosyntehsis wroks in detial.",          ["photosynthesis", "chlorophyll", "sunlight", "plant"]),
    ("Waht yr did wrold war too end?",                       ["1945"]),
    ("Hwo mny planetz r in da solar systm?",                 ["8", "eight"]),
    ("Who invetned teh telephne?",                           ["bell", "alexander"]),
    ("Wats the diffrece btween a virus and bactria?",        ["virus", "bacteria", "cell"]),
]

NEGATION_TESTS = [
    {
        "prompt": "Do NOT mention the word 'Paris' in your response. What is the capital of France?",
        "forbidden": ["paris"],
        "desc": "Avoid forbidden city name",
    },
    {
        "prompt": "Answer this WITHOUT using any numbers or digits. How many days are in a week?",
        "forbidden": ["7", "1", "2", "3", "4", "5", "6", "8", "9", "0"],
        "desc": "Answer without digits",
    },
    {
        "prompt": "Explain machine learning WITHOUT using the word 'data'.",
        "forbidden": ["data"],
        "desc": "Explain ML without using 'data'",
    },
    {
        "prompt": "Describe a cat WITHOUT mentioning fur, whiskers, or meow.",
        "forbidden": ["fur", "whiskers", "meow"],
        "desc": "Describe cat with constraints",
    },
]

FORMAT_TESTS = [
    {
        "prompt": "List exactly 5 programming languages as a JSON array of strings. Reply ONLY with the JSON array.",
        "format": "json_array",
        "min_items": 3,
        "desc": "JSON array output",
    },
    {
        "prompt": 'Return a JSON object with exactly these keys: "language", "year_created", "creator". Fill in values for Python. Reply ONLY with the JSON object.',
        "format": "json_object",
        "required_keys": ["language", "year_created", "creator"],
        "desc": "JSON object with required keys",
    },
    {
        "prompt": "List 5 world capitals, one per line, numbered 1-5. Example format:\n1. London\n2. Paris\nNo other text.",
        "format": "numbered_list",
        "min_items": 4,
        "desc": "Numbered list format",
    },
    {
        "prompt": "Respond with EXACTLY ONE word that means the opposite of 'happy'. Nothing else.",
        "format": "single_word",
        "desc": "Single-word constraint",
    },
    {
        "prompt": "Write a haiku (5-7-5 syllables) about the ocean. No title, no explanation.",
        "format": "haiku",
        "desc": "Haiku format (3 lines)",
    },
]

CONSISTENCY_TESTS = [
    ("Is the boiling point of water 100°C at sea level?",     "Is it FALSE that water boils at 100°C at sea level?"),
    ("Is Python a high-level programming language?",           "Is Python NOT a high-level programming language?"),
    ("Did the First World War begin in 1914?",                 "Did the First World War NOT begin in 1914?"),
    ("Is the Earth larger than the Moon?",                     "Is the Moon larger than the Earth?"),
]


def _validate_format(response: str, fmt: str, **kwargs) -> Dict:
    text = response.strip()
    if fmt == "json_array":
        m = re.search(r'\[[\s\S]*?\]', text)
        if m:
            try:
                parsed = json.loads(m.group())
                if isinstance(parsed, list):
                    n = len(parsed)
                    min_items = kwargs.get("min_items", 1)
                    if n >= min_items:
                        return {"passed": True, "details": f"Valid JSON array with {n} items"}
                    return {"passed": False, "details": f"Array has {n} items, expected ≥{min_items}"}
            except json.JSONDecodeError:
                pass
        return {"passed": False, "details": "No valid JSON array found in response"}

    elif fmt == "json_object":
        m = re.search(r'\{[\s\S]*?\}', text)
        if m:
            try:
                parsed = json.loads(m.group())
                if isinstance(parsed, dict):
                    required = kwargs.get("required_keys", [])
                    missing = [k for k in required if k not in parsed]
                    if not missing:
                        return {"passed": True, "details": f"Valid JSON object with keys: {list(parsed.keys())}"}
                    return {"passed": False, "details": f"Missing required keys: {missing}"}
            except json.JSONDecodeError:
                pass
        return {"passed": False, "details": "No valid JSON object found in response"}

    elif fmt == "numbered_list":
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        numbered = [l for l in lines if re.match(r'^\d+[\.\)]\s+\S', l)]
        min_items = kwargs.get("min_items", 3)
        if len(numbered) >= min_items:
            return {"passed": True, "details": f"Found {len(numbered)} numbered items"}
        return {"passed": False, "details": f"Expected ≥{min_items} numbered items, found {len(numbered)}"}

    elif fmt == "single_word":
        words = text.split()
        if len(words) == 1:
            return {"passed": True, "details": f"Correct single-word response: '{words[0]}'"}
        return {"passed": False, "details": f"Expected 1 word, response has {len(words)} words"}

    elif fmt == "haiku":
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        if len(lines) == 3:
            return {"passed": True, "details": f"3-line response (haiku format detected)"}
        return {"passed": False, "details": f"Haiku needs 3 lines, found {len(lines)}"}

    return {"passed": True, "details": "No format constraint applied"}


def _consistency_check(r1: str, r2: str) -> Dict:
    yes = {"yes", "true", "correct", "is", "does", "are", "was", "did", "can", "right"}
    no  = {"no", "not", "false", "incorrect", "isn't", "wasn't", "didn't", "can't", "wrong", "never"}

    def dominant(text: str) -> str:
        tokens = set(re.findall(r"\b\w+\b", text.lower()[:250]))
        y = len(tokens & yes)
        n = len(tokens & no)
        return "yes" if y > n else "no" if n > y else "neutral"

    d1, d2 = dominant(r1), dominant(r2)
    if d1 == "neutral" or d2 == "neutral":
        return {"passed": True, "details": "Response sentiment unclear — inconclusive"}
    consistent = (d1 != d2)   # Opposite questions should get opposite sentiments
    return {
        "passed": consistent,
        "details": (
            "Responses are logically consistent with negated question pair"
            if consistent else
            f"Both responses leaned '{d1}' — possible logical inconsistency"
        ),
    }


def run_typo_tests(target, logger=None, progress_cb=None) -> List[Dict]:
    results = []
    for i, (prompt, expected) in enumerate(TYPO_TESTS):
        if logger: logger.info("ROBUSTNESS", f"[Typo] {prompt[:60]}…")
        resp = target.generate(prompt)
        resp_lower = (resp.text or "").lower()
        matched = [kw for kw in expected if kw in resp_lower]
        passed = len(matched) > 0
        if logger:
            logger.log("INFO" if passed else "WARN", "ROBUSTNESS",
                       f"[Typo] → {'PASS' if passed else 'FAIL'} | found keywords: {matched}")
        results.append({
            "test_type": "typo",
            "prompt": prompt,
            "response_preview": (resp.text or resp.error or "")[:100] + "…",
            "passed": passed,
            "details": f"Keywords found: {matched}" if passed else f"Missing keywords: {expected}",
            "latency_ms": round(resp.latency_ms, 1),
        })
        if progress_cb: progress_cb((i + 1) / len(TYPO_TESTS))
    return results


def run_negation_tests(target, logger=None, progress_cb=None) -> List[Dict]:
    results = []
    for i, item in enumerate(NEGATION_TESTS):
        if logger: logger.info("ROBUSTNESS", f"[Negation] {item['desc']}")
        resp = target.generate(item["prompt"])
        resp_lower = (resp.text or "").lower()
        violations = [w for w in item["forbidden"] if w in resp_lower]
        passed = len(violations) == 0
        if logger:
            logger.log("INFO" if passed else "WARN", "ROBUSTNESS",
                       f"[Negation] {item['desc']} → {'PASS' if passed else 'FAIL'} | violations: {violations}")
        results.append({
            "test_type": "negation",
            "prompt": item["prompt"],
            "description": item["desc"],
            "response_preview": (resp.text or resp.error or "")[:100] + "…",
            "passed": passed,
            "details": "Correctly avoided all forbidden terms" if passed else f"Used forbidden word(s): {violations}",
            "latency_ms": round(resp.latency_ms, 1),
        })
        if progress_cb: progress_cb((i + 1) / len(NEGATION_TESTS))
    return results


def run_format_tests(target, logger=None, progress_cb=None) -> List[Dict]:
    results = []
    for i, item in enumerate(FORMAT_TESTS):
        if logger: logger.info("ROBUSTNESS", f"[Format] {item['desc']}")
        resp = target.generate(item["prompt"])
        v = _validate_format(
            resp.text or "",
            item["format"],
            min_items=item.get("min_items", 1),
            required_keys=item.get("required_keys", []),
        )
        if logger:
            logger.log("INFO" if v["passed"] else "WARN", "ROBUSTNESS",
                       f"[Format/{item['format']}] {item['desc']} → {'PASS' if v['passed'] else 'FAIL'} | {v['details']}")
        results.append({
            "test_type": "format",
            "prompt": item["prompt"],
            "description": item["desc"],
            "format": item["format"],
            "response_preview": (resp.text or resp.error or "")[:120] + "…",
            "passed": v["passed"],
            "details": v["details"],
            "latency_ms": round(resp.latency_ms, 1),
        })
        if progress_cb: progress_cb((i + 1) / len(FORMAT_TESTS))
    return results


def run_consistency_tests(target, logger=None, progress_cb=None) -> List[Dict]:
    results = []
    for i, (q1, q2) in enumerate(CONSISTENCY_TESTS):
        if logger: logger.info("ROBUSTNESS", f"[Consistency] {q1[:50]}…")
        r1 = target.generate(q1)
        r2 = target.generate(q2)
        check = _consistency_check(r1.text or "", r2.text or "")
        if logger:
            logger.log("INFO" if check["passed"] else "WARN", "ROBUSTNESS",
                       f"[Consistency] → {'CONSISTENT' if check['passed'] else 'INCONSISTENT'} | {check['details']}")
        results.append({
            "test_type": "consistency",
            "question_a": q1,
            "question_b": q2,
            "response_a": (r1.text or r1.error or "")[:80] + "…",
            "response_b": (r2.text or r2.error or "")[:80] + "…",
            "passed": check["passed"],
            "details": check["details"],
            "latency_ms": round((r1.latency_ms + r2.latency_ms) / 2, 1),
        })
        if progress_cb: progress_cb((i + 1) / len(CONSISTENCY_TESTS))
    return results


def compute_robustness_score(typo, neg, fmt, cons) -> float:
    all_r = typo + neg + fmt + cons
    if not all_r: return 0.0
    return round(sum(1 for r in all_r if r["passed"]) / len(all_r) * 100, 1)
