"""新闻硬过滤与信息提取层测试（不依赖外网）。"""
from __future__ import annotations
import importlib.util, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "limitup"))
spec = importlib.util.spec_from_file_location("gn_extract", ROOT / "scripts" / "limitup" / "global_news.py")
gn = importlib.util.module_from_spec(spec); spec.loader.exec_module(gn)

def _i(title, source="新华社"):
    return {"title": title, "summary": "", "source": source, "time": "2026-12-29 10:00", "url": ""}

def test_party_and_retrospective_junk_dropped():
    assert not gn.is_major_news(_i("财政部党组书记署名文章：大力加强财政科学管理", "财政部官网"))
    assert not gn.is_major_news(_i("财政部福建监管局：四个坚持推动政策落地见效", "财政部官网"))
    assert not gn.is_major_news(_i("A look back on 2026: milestones that defined China's chip sector", "SCMP"))
    assert not gn.is_major_news(_i("Trump calls Cuba direct threat after ordering strikes", "Reuters"))

def test_real_policy_kept_with_extraction():
    it = _i("美国宣布对中国芯片加征关税，扩大出口管制清单", "Reuters")
    ex = gn.extract_news_info(it)
    assert gn.is_major_news(it, ex)
    assert ex["action_type"] == "关税制裁" and "半导体" in ex["sectors"] and ex["strength"] >= 2
    it2 = _i("央行宣布降准0.5个百分点释放长期资金")
    assert gn.is_major_news(it2)
    assert gn.extract_news_info(it2)["direction"] == "利好"

def test_digest_and_filter_counts():
    items = [_i("央行宣布降准0.5个百分点"), _i("某地召开党建工作座谈会"), _i("工信部发布汽车行业十五五技术标准体系建设方案")]
    kept, dropped = gn.apply_extraction_filter(items)
    assert dropped == 1 and len(kept) == 2
    digest = gn.build_sector_digest(kept)
    assert digest["银行/保险"]["bullish"] == 1 and digest["银行/保险"]["top"]

def test_miit_source_is_server_rendered_list():
    miit = [s for s in gn.GOV_DEPT_SOURCES if "工信部" in s["name"]][0]
    assert miit["url"].endswith("/xwfb/index.html")
