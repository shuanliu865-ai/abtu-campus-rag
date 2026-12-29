# -*- coding: utf-8 -*-
"""检索自检脚本：无需配置大模型 API Key，直接查看本地向量库召回与重排结果。"""
import step4_ask as rag

QUESTIONS = [
    "专升本毕业需要修多少学分",
    "毕业需要满足哪些条件",
    "学士学位申请要符合什么要求",
    "学籍管理规定有哪些内容",
]


def main():
    model, col = rag.load_resources()
    for q in QUESTIONS:
        print("=" * 60)
        print("问题：", q)
        for i, h in enumerate(rag.retrieve(model, col, q), 1):
            print(f"  [{i}] 综合分 {h['score']:.3f}（向量相似度 {h['vec_score']:.3f}） {h['title']}")
            print(f"      {h['url']}")


if __name__ == "__main__":
    main()
