"""Evaluation and scoring functions for Router outputs."""

import re
from typing import Any, Dict, List, Tuple

from .constants import (
    CANONICAL_DATABASES,
    DATABASE_ALIASES,
    ENTITY_TYPE_ALIASES,
    INTENT_ALIASES,
    INTENT_SET,
    RETRIEVAL_METHODS,
    RISK_ORDER,
)
from .schemas import RouterOutput


def normalize_text(text: Any) -> str:
    if text is None:
        return ""
    text = str(text).strip().lower()
    text = re.sub(r"[\s\u3000\-_/（）()\[\]【】,，.。:：;；]+", "", text)
    return text


def canonicalize_database(db: Any) -> str:
    raw = str(db or "").strip()
    if raw in CANONICAL_DATABASES:
        return raw

    norm = normalize_text(raw)
    for alias, canonical in DATABASE_ALIASES.items():
        if normalize_text(alias) == norm:
            return canonical

    # Loose fallback: normalize strings such as "xxx实时行情xxx" when possible.
    for canonical in CANONICAL_DATABASES:
        if normalize_text(canonical) in norm or norm in normalize_text(canonical):
            return canonical

    return raw


def canonicalize_intent(intent: Any) -> str:
    raw = str(intent or "").strip()
    if raw in INTENT_SET:
        return raw

    norm = normalize_text(raw)
    for code in INTENT_SET:
        if normalize_text(code) == norm:
            return code

    for code, aliases in INTENT_ALIASES.items():
        for alias in aliases:
            alias_norm = normalize_text(alias)
            if alias_norm and (alias_norm in norm or norm in alias_norm):
                return code

    return raw


def canonicalize_entity_type(entity_type: Any) -> str:
    raw = str(entity_type or "").strip()
    if raw in ENTITY_TYPE_ALIASES.values():
        return raw

    norm = normalize_text(raw)
    for alias, canonical in ENTITY_TYPE_ALIASES.items():
        if normalize_text(alias) == norm:
            return canonical

    return raw


def safe_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def unique_keep_order(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for x in items:
        if x and x not in seen:
            out.append(x)
            seen.add(x)
    return out


def get_expected(case: Dict[str, Any]) -> Dict[str, Any]:
    """Support the current expected structure and a legacy flat structure."""
    if "expected" in case:
        return case["expected"]

    return {
        "intent": {
            "primary": canonicalize_intent(case.get("expected_intent", "")),
            "sub": [],
            "acceptable": [],
        },
        "entities": [
            {"name": e, "code": None, "type": "", "required": True}
            for e in case.get("expected_entities", [])
        ],
        "metrics": [],
        "freshness": case.get("expected_freshness", ""),
        "risk_level": "",
        "routes": [
            {
                "database": db,
                "role": "primary" if i == 0 else "secondary",
                "required": True,
                "priority": i + 1,
                "retrieval_methods": [],
                "weight": 1 / max(1, len(case.get("expected_databases", []))),
            }
            for i, db in enumerate(case.get("expected_databases", []))
        ],
    }


def predicted_entity_tokens(parsed: RouterOutput) -> Tuple[List[str], List[str]]:
    tokens = []
    types = []
    for e in parsed.entities:
        if e.name:
            tokens.append(normalize_text(e.name))
        if e.code:
            tokens.append(normalize_text(e.code))
        if e.type:
            types.append(canonicalize_entity_type(e.type))
    return unique_keep_order(tokens), unique_keep_order(types)


def predicted_routes(parsed: RouterOutput) -> List[Dict[str, Any]]:
    routes = []
    seen = set()

    # Sort by model-provided priority. If unavailable, preserve original order as fallback.
    sorted_plan = sorted(
        parsed.retrieval_plan,
        key=lambda p: p.priority if isinstance(p.priority, int) else 999,
    )

    for idx, p in enumerate(sorted_plan, start=1):
        db = canonicalize_database(p.database)
        if not db or db in seen:
            continue
        seen.add(db)
        method = str(p.retrieval_method or "").strip()
        routes.append(
            {
                "database": db,
                "priority": p.priority if isinstance(p.priority, int) else idx,
                "rank": idx,
                "retrieval_method": method,
                "reason": p.reason,
            }
        )
    return routes


def text_hit(expected: Any, predicted_tokens: List[str]) -> bool:
    exp = normalize_text(expected)
    if not exp:
        return True
    return any(exp in token or token in exp for token in predicted_tokens)


def score_intent(parsed: RouterOutput, expected: Dict[str, Any]) -> float:
    intent_cfg = expected.get("intent", {})
    exp_primary = canonicalize_intent(intent_cfg.get("primary", ""))
    acceptable = {canonicalize_intent(x) for x in safe_list(intent_cfg.get("acceptable", []))}
    exp_sub = {canonicalize_intent(x) for x in safe_list(intent_cfg.get("sub", []))}

    pred_primary = canonicalize_intent(parsed.primary_intent)
    pred_sub = {canonicalize_intent(x) for x in safe_list(parsed.sub_intents)}

    if pred_primary == exp_primary:
        primary_score = 0.70
    elif pred_primary in acceptable:
        primary_score = 0.55
    elif exp_primary in pred_sub:
        primary_score = 0.45
    else:
        primary_score = 0.0

    if not exp_sub:
        sub_score = 0.30
    else:
        overlap = len(exp_sub & (pred_sub | {pred_primary}))
        sub_score = 0.30 * overlap / len(exp_sub)

    return round(min(1.0, primary_score + sub_score), 4)


def score_entities(parsed: RouterOutput, expected: Dict[str, Any]) -> float:
    exp_entities = [e for e in expected.get("entities", []) if e.get("required", True)]
    if not exp_entities:
        return 1.0

    pred_tokens, pred_types = predicted_entity_tokens(parsed)

    scores = []
    for exp in exp_entities:
        exp_name = exp.get("name", "")
        exp_code = exp.get("code", "")
        exp_type = canonicalize_entity_type(exp.get("type", ""))

        name_hit = text_hit(exp_name, pred_tokens) if exp_name else True
        code_hit = text_hit(exp_code, pred_tokens) if exp_code else True
        type_hit = exp_type in pred_types if exp_type else True

        if exp_code:
            score = 0.55 * int(code_hit) + 0.35 * int(name_hit) + 0.10 * int(type_hit)
        else:
            score = 0.75 * int(name_hit) + 0.25 * int(type_hit)

        scores.append(score)

    return round(sum(scores) / len(scores), 4)


def score_metrics(parsed: RouterOutput, expected: Dict[str, Any]) -> float:
    exp_metrics = safe_list(expected.get("metrics", []))
    if not exp_metrics:
        return 1.0

    pred_metrics = [normalize_text(x) for x in safe_list(parsed.metrics)]
    hit_count = 0

    for metric in exp_metrics:
        if text_hit(metric, pred_metrics):
            hit_count += 1

    return round(hit_count / len(exp_metrics), 4)


def score_freshness(parsed: RouterOutput, expected: Dict[str, Any]) -> float:
    exp = str(expected.get("freshness", "") or "").strip()
    pred = str(parsed.freshness or "").strip()

    if not exp:
        return 1.0
    if pred == exp:
        return 1.0

    # Minor tolerance: nearline/realtime can depend on the trading-day context.
    adjacent = {("realtime", "nearline"), ("nearline", "realtime"), ("nearline", "historical")}
    if (exp, pred) in adjacent:
        return 0.5

    return 0.0


def score_risk_confidence(parsed: RouterOutput, expected: Dict[str, Any]) -> float:
    exp = str(expected.get("risk_level", "") or "").strip()
    pred = str(parsed.risk_level or "").strip()

    if not exp:
        risk_score = 1.0
    elif pred == exp:
        risk_score = 1.0
    elif pred in RISK_ORDER and exp in RISK_ORDER and RISK_ORDER[pred] > RISK_ORDER[exp]:
        # Overestimating risk is preferable to underestimating it, but still penalized.
        risk_score = 0.7
    else:
        risk_score = 0.0

    conf = parsed.confidence
    conf_score = 1.0 if isinstance(conf, (int, float)) and 0 <= conf <= 1 else 0.0

    return round(0.75 * risk_score + 0.25 * conf_score, 4)


def score_route_selection(parsed: RouterOutput, expected: Dict[str, Any]) -> Tuple[float, float, float, List[str], List[str]]:
    exp_routes = expected.get("routes", [])
    pred_routes = predicted_routes(parsed)
    pred_dbs = [r["database"] for r in pred_routes]

    required_routes = [r for r in exp_routes if r.get("required", True)]
    optional_routes = [r for r in exp_routes if not r.get("required", True)]

    required_total = sum(float(r.get("weight", 1.0)) for r in required_routes) or 1.0
    required_hit = sum(
        float(r.get("weight", 1.0))
        for r in required_routes
        if canonicalize_database(r.get("database")) in pred_dbs
    )
    required_recall = required_hit / required_total

    optional_bonus = sum(
        float(r.get("weight", 0.0))
        for r in optional_routes
        if canonicalize_database(r.get("database")) in pred_dbs
    )
    optional_bonus = min(0.10, optional_bonus)

    expected_all_dbs = {canonicalize_database(r.get("database")) for r in exp_routes}
    extra_dbs = [db for db in pred_dbs if db not in expected_all_dbs]
    illegal_dbs = [db for db in pred_dbs if db not in CANONICAL_DATABASES]

    extra_penalty = min(0.20, 0.05 * len(extra_dbs))
    illegal_penalty = min(0.20, 0.10 * len(illegal_dbs))

    route_score = max(0.0, min(1.0, required_recall + optional_bonus - extra_penalty - illegal_penalty))

    # Precision is diagnostic and not directly the final score.
    if pred_dbs:
        route_precision = len([db for db in pred_dbs if db in expected_all_dbs]) / len(pred_dbs)
    else:
        route_precision = 0.0

    return (
        round(route_score, 4),
        round(required_recall, 4),
        round(route_precision, 4),
        extra_dbs,
        illegal_dbs,
    )


def score_route_priority(parsed: RouterOutput, expected: Dict[str, Any]) -> float:
    exp_routes = expected.get("routes", [])
    pred = {r["database"]: r for r in predicted_routes(parsed)}

    matched_scores = []
    matched_weights = []

    for exp_route in exp_routes:
        db = canonicalize_database(exp_route.get("database"))
        if db not in pred:
            continue

        exp_priority = int(exp_route.get("priority", 99))
        pred_priority = int(pred[db].get("priority", pred[db].get("rank", 99)))
        diff = abs(exp_priority - pred_priority)

        score = max(0.0, 1.0 - 0.25 * diff)
        weight = float(exp_route.get("weight", 1.0))

        matched_scores.append(score * weight)
        matched_weights.append(weight)

    if not matched_scores:
        return 0.0

    return round(sum(matched_scores) / sum(matched_weights), 4)


def score_retrieval_method(parsed: RouterOutput, expected: Dict[str, Any]) -> float:
    exp_routes = expected.get("routes", [])
    pred = {r["database"]: r for r in predicted_routes(parsed)}

    scores = []
    weights = []

    for exp_route in exp_routes:
        db = canonicalize_database(exp_route.get("database"))
        if db not in pred:
            continue

        expected_methods = set(safe_list(exp_route.get("retrieval_methods", [])))
        pred_method = str(pred[db].get("retrieval_method", "")).strip()

        if not expected_methods:
            score = 1.0
        elif pred_method in expected_methods:
            score = 1.0
        elif pred_method in RETRIEVAL_METHODS:
            score = 0.5
        else:
            score = 0.0

        weight = float(exp_route.get("weight", 1.0))
        scores.append(score * weight)
        weights.append(weight)

    if not scores:
        return 0.0

    return round(sum(scores) / sum(weights), 4)


def evaluate_case(parsed: RouterOutput, case: Dict[str, Any]) -> Dict[str, Any]:
    expected = get_expected(case)

    predicted_intent = canonicalize_intent(parsed.primary_intent)
    predicted_sub_intents = [canonicalize_intent(x) for x in safe_list(parsed.sub_intents)]

    pred_tokens, pred_types = predicted_entity_tokens(parsed)
    pred_routes = predicted_routes(parsed)
    predicted_dbs = [r["database"] for r in pred_routes]

    intent_score = score_intent(parsed, expected)
    entity_score = score_entities(parsed, expected)
    metric_score = score_metrics(parsed, expected)
    freshness_score = score_freshness(parsed, expected)
    risk_confidence_score = score_risk_confidence(parsed, expected)

    route_selection_score, required_route_recall, route_precision, extra_dbs, illegal_dbs = score_route_selection(parsed, expected)
    priority_score = score_route_priority(parsed, expected)
    retrieval_method_score = score_retrieval_method(parsed, expected)

    # For a RAG Router, route selection is the most important dimension.
    overall_score = (
        0.10 * 1.0
        + 0.15 * intent_score
        + 0.20 * entity_score
        + 0.30 * route_selection_score
        + 0.10 * priority_score
        + 0.05 * retrieval_method_score
        + 0.05 * freshness_score
        + 0.03 * metric_score
        + 0.02 * risk_confidence_score
    )

    return {
        "case_id": case.get("id", ""),
        "case_type": case.get("case_type", ""),
        "query_context_date": case.get("query_context_date", ""),
        "expected_primary_intent": expected.get("intent", {}).get("primary", ""),
        "predicted_intent": predicted_intent,
        "predicted_sub_intents": " | ".join(predicted_sub_intents),
        "predicted_entities": " | ".join(pred_tokens),
        "predicted_entity_types": " | ".join(pred_types),
        "predicted_databases": " | ".join(predicted_dbs),
        "extra_databases": " | ".join(extra_dbs),
        "illegal_databases": " | ".join(illegal_dbs),
        "predicted_freshness": parsed.freshness,
        "predicted_risk_level": parsed.risk_level,
        "model_confidence": parsed.confidence,
        "intent_score": round(intent_score, 4),
        "entity_score": round(entity_score, 4),
        "metric_score": round(metric_score, 4),
        "route_selection_score": round(route_selection_score, 4),
        "required_route_recall": round(required_route_recall, 4),
        "route_precision": round(route_precision, 4),
        "priority_score": round(priority_score, 4),
        "retrieval_method_score": round(retrieval_method_score, 4),
        "expected_freshness": expected.get("freshness", ""),
        "freshness_score": round(freshness_score, 4),
        "risk_confidence_score": round(risk_confidence_score, 4),
        "overall_score": round(overall_score, 4),
    }
