# -*- coding: utf-8 -*-
"""检索策略对比评测脚本（无需大模型 API Key）。

对比三种检索策略在人工标注评测集上的表现：
  1. vector : 纯向量相似度召回（仅同 URL 去重）
  2. rerank : 向量分 + 意图同义词/事实加权重排
  3. mmr    : 在 rerank 基础上增加标题多样性去重（MMR-lite，含明确年份查询不去重）

指标：Hit@1、Hit@3、MRR（Top-4 内首个正确 URL 倒数排名均值）。
运行：先执行 step3_build_index.py 建好本地向量库，再运行 python eval_retrieval.py。
"""
import json
import os

import step4_ask as rag

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "eval_dataset.json")
REPORT_PATH = os.path.join(BASE_DIR, "eval_report.json")


def main():
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    model, col = rag.load_resources()
    modes = ["vector", "rerank", "mmr"]
    summary = {}
    first_hit_ranks = {m: [] for m in modes}
    showcase_ids = {1, 11, 15}
    case_details = {str(i): {} for i in showcase_ids}

    for mode in modes:
        h1 = h3 = 0
        rr_sum = 0.0
        for item in dataset:
            picked = rag.retrieve(model, col, item["question"], top_k=4, mode=mode)
            golds = {rag.norm_url(u) for u in item["gold_urls"]}
            urls = [rag.norm_url(h["url"]) for h in picked]
            rank = next((i + 1 for i, u in enumerate(urls) if u in golds), None)
            first_hit_ranks[mode].append(rank)
            if rank == 1:
                h1 += 1
            if rank is not None and rank <= 3:
                h3 += 1
            if rank is not None:
                rr_sum += 1.0 / rank
            if item["id"] in showcase_ids:
                case_details[str(item["id"])][mode] = {
                    "first_hit_rank": rank,
                    "returned_urls": [h["url"] for h in picked],
                }

        n = len(dataset)
        summary[mode] = {
            "hit_at_1": round(h1 / n, 4),
            "hit_at_1_count": f"{h1}/{n}",
            "hit_at_3": round(h3 / n, 4),
            "hit_at_3_count": f"{h3}/{n}",
            "mrr_at_4": round(rr_sum / n, 4),
        }

    report = {
        "num_queries": len(dataset),
        "note": "first_hit_ranks 按 eval_dataset.json 题目顺序(id 1-20)记录首个正确 URL 的排名，未命中为 null；case_details 收录代表性题目的完整 Top-4 返回链接。",
        "summary": summary,
        "first_hit_ranks": first_hit_ranks,
        "case_details": case_details,
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"评测问题数：{len(dataset)}")
    for m, s in summary.items():
        print(
            f"{m:7s} | Hit@1 {s['hit_at_1_count']} ({s['hit_at_1']:.1%}) "
            f"| Hit@3 {s['hit_at_3_count']} ({s['hit_at_3']:.1%}) "
            f"| MRR@4 {s['mrr_at_4']:.3f}"
        )


if __name__ == "__main__":
    main()
