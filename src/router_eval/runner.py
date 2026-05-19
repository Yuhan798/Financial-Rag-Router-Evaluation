"""Main evaluation runner."""

import argparse
from pathlib import Path
from typing import Optional, Union

import pandas as pd

from .config_loader import load_model_configs, load_test_cases, resolve_path
from .constants import DEFAULT_RESULT_DIR
from .llm_client import call_llm
from .parser import validate_output
from .scoring import evaluate_case

PathLike = Union[str, Path]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate LLM Router outputs for financial RAG routing.")
    parser.add_argument("--config", default="model_config.yaml", help="Path to model_config.yaml")
    parser.add_argument("--test", default="test_cases.json", help="Path to test_cases.json")
    parser.add_argument("--output", default=None, help="Directory for output CSV files")
    return parser.parse_args()


def resolve_output_dir(output_dir: Optional[PathLike]) -> Path:
    if output_dir is None:
        return DEFAULT_RESULT_DIR
    return resolve_path(output_dir)


def run_eval(
    config_path: PathLike = "model_config.yaml",
    test_path: PathLike = "test_cases.json",
    output_dir: Optional[PathLike] = None,
) -> None:
    model_configs = load_model_configs(config_path)
    test_cases = load_test_cases(test_path)
    result_dir = resolve_output_dir(output_dir)

    detail_results = []

    for model_config in model_configs:
        model_name = model_config["name"]
        print("\n==============================")
        print(f"开始评测模型: {model_name}")
        print("==============================")

        skip_current_model = False

        for case in test_cases:
            if skip_current_model:
                break

            query = case["query"]
            print(f"\nQuery: {query}")
            query_context_date = case.get("query_context_date", "")

            try:
                llm_result = call_llm(query, model_config, query_context_date)
                raw_text = llm_result["raw_text"]
                latency = llm_result["latency"]

                parsed, error = validate_output(raw_text)

                if error:
                    detail_results.append(
                        {
                            "model": model_name,
                            "case_id": case.get("id", ""),
                            "case_type": case.get("case_type", ""),
                            "query": query,
                            "json_ok": False,
                            "schema_ok": False,
                            "latency": round(latency, 3),
                            "error": error,
                            "raw_text": raw_text,
                            "overall_score": 0.0,
                        }
                    )
                    print(error)
                    continue

                eval_result = evaluate_case(parsed, case)

                detail_results.append(
                    {
                        "model": model_name,
                        "query": query,
                        "json_ok": True,
                        "schema_ok": True,
                        "latency": round(latency, 3),
                        "error": "",
                        "raw_text": raw_text,
                        **eval_result,
                    }
                )

                print(
                    f"Score: {eval_result['overall_score']} | "
                    f"Route: {eval_result['route_selection_score']} | "
                    f"Entity: {eval_result['entity_score']} | "
                    f"Latency: {latency:.2f}s"
                )

            except Exception as e:
                error_msg = str(e)
                detail_results.append(
                    {
                        "model": model_name,
                        "case_id": case.get("id", ""),
                        "case_type": case.get("case_type", ""),
                        "query": query,
                        "json_ok": False,
                        "schema_ok": False,
                        "latency": None,
                        "error": error_msg,
                        "raw_text": "",
                        "overall_score": 0.0,
                    }
                )
                print(f"调用失败: {error_msg}")

                if "Insufficient Balance" in error_msg or "402" in error_msg:
                    print(f"模型 {model_name} 余额不足，跳过该模型后续测试。")
                    skip_current_model = True

    df_detail = pd.DataFrame(detail_results)

    result_dir.mkdir(exist_ok=True, parents=True)

    detail_path = result_dir / "detail_results.csv"
    summary_path = result_dir / "summary_results.csv"

    df_detail.to_csv(detail_path, index=False, encoding="utf-8-sig")

    if df_detail.empty:
        df_summary = pd.DataFrame()
    else:
        # Add columns only when they exist, avoiding KeyError if every model call fails.
        agg_spec = {
            "total_cases": ("query", "count"),
            "json_parse_rate": ("json_ok", "mean"),
            "schema_pass_rate": ("schema_ok", "mean"),
            "avg_score": ("overall_score", "mean"),
            "avg_latency": ("latency", "mean"),
        }

        for col in [
            "intent_score",
            "entity_score",
            "route_selection_score",
            "required_route_recall",
            "route_precision",
            "priority_score",
            "retrieval_method_score",
            "freshness_score",
            "metric_score",
            "risk_confidence_score",
        ]:
            if col in df_detail.columns:
                agg_spec[f"avg_{col}"] = (col, "mean")

        df_summary = df_detail.groupby("model").agg(**agg_spec).reset_index()

    df_summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print("\n===== 模型汇总结果 =====")
    print(df_summary)

    print(f"\n详细结果已保存: {detail_path}")
    print(f"汇总结果已保存: {summary_path}")
