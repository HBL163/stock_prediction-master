# -*- coding: utf-8 -*-
"""大模型催化分析单元测试：解析、降级、特征填充（mock LLM，不发真实请求）。"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "limitup"))
from llm_catalyst import (  # noqa: E402
    NEUTRAL, analyze_stocks, llm_config, normalize_item, parse_llm_json, to_features,
)

ENV = {"LLM_API_KEY": "k", "LLM_API_BASE": "https://example.com/v1", "LLM_MODEL": "qwen-plus"}
STOCKS = [{"code": "003029", "name": "吉大正元", "boards": 1, "reasons": ["后量子密码"]},
          {"code": "002197", "name": "证通电子", "boards": 1, "reasons": ["后量子密码"]}]


def test_config_missing_degrades():
    assert llm_config({}) is None
    assert llm_config({"LLM_API_KEY": "k"}) is None  # 缺 base/model 不写死厂商
    assert llm_config(ENV)["model"] == "qwen-plus"


def test_parse_json_with_markdown_fence():
    text = '```json\n[{"code":"003029","catalyst_type":"题材"}]\n```'
    assert parse_llm_json(text)[0]["code"] == "003029"


def test_normalize_clamps_and_rumor_discount():
    item = normalize_item({"catalyst_type": "瞎编", "evidence_level": 9,
                           "business_relevance": 2, "is_rumor": True,
                           "expectation_gap": -5, "persistence_score": 0.5, "reason": "x"})
    assert item["catalyst_type"] == "题材"
    assert item["evidence_level"] == 3 and item["business_relevance"] == 1
    assert item["expectation_gap"] == -1
    assert item["authenticity_score"] < 0.5  # 传闻打折


def test_neutral_fill_when_no_llm():
    feats = to_features(None)
    assert feats == NEUTRAL and feats["llm_available"] == 0.0


def test_analyze_mock_batch():
    def caller(config, prompt, timeout):
        return json.dumps([
            {"code": "003029", "catalyst_type": "题材", "evidence_level": 1,
             "business_relevance": 0.6, "is_rumor": False, "expectation_gap": 0.1,
             "persistence_score": 0.5, "reason": "PKI业务相关但PQC无收入"},
            {"code": "002197", "catalyst_type": "题材", "evidence_level": 0,
             "business_relevance": 0.1, "is_rumor": True, "expectation_gap": -0.3,
             "persistence_score": 0.2, "reason": "加密键盘占比极低,蹭热点"},
        ], ensure_ascii=False)

    out = analyze_stocks(STOCKS, "2026-12-29", env=ENV, news=[], caller=caller)
    assert set(out) == {"003029", "002197"}
    assert out["003029"]["authenticity_score"] > out["002197"]["authenticity_score"]
    assert to_features(out["003029"])["llm_available"] == 1.0


def test_analyze_failure_degrades_not_raises():
    def bad_caller(config, prompt, timeout):
        raise RuntimeError("boom")

    assert analyze_stocks(STOCKS, "2026-12-29", env=ENV, news=[], caller=bad_caller) == {}
    assert analyze_stocks(STOCKS, "2026-12-29", env={}, news=[]) == {}
