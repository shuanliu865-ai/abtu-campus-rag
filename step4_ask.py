# -*- coding: utf-8 -*-
r"""
第四步：检索 + 问答（完整 RAG 链路）

流程：问题 -> 向量化 -> 从向量库召回最相关的几段 -> 拼进提示词 -> 大模型基于原文回答

运行：
    python step4_ask.py

生成模式：
    1) 只检索：不配 API Key 也能用，看召回准不准
    2) 生成回答：设置环境变量 DEEPSEEK_API_KEY 后，大模型基于召回原文作答并附出处

检索策略通过 retrieve(..., mode=...) 切换：'vector' 纯向量 / 'rerank' 意图加权重排 / 'mmr' 意图加权+标题多样性去重（默认）
"""

import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import chromadb
import requests
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-zh-v1.5"
# 用脚本所在目录的绝对路径，不管从哪运行都能找到库
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_DIR = os.path.join(BASE_DIR, "chroma_db")
COLLECTION = "abtu_official"
TOP_K = 4
CANDIDATE = 50      # 先多召回，重排后再取 TOP_K

# 学校文件里的“同义说法”：用户说“毕业条件/学分要求”，原文写“毕业资格审核/最低修读”。
# 纯向量检索时“专升本”这个高频词会把一堆报名通知顶上来，这里用词面证据纠偏：
# 标题命中权重最高，因为通知标题最能说明这一页在讲什么。
INTENT_GROUPS = {
    "毕业": ["毕业", "毕业资格", "毕业条件", "毕业要求", "准予毕业", "结业",
             "毕业审核", "学士学位"],
    "学分": ["学分", "最低修读", "修满", "总学分", "公选", "公共选修",
             "限选", "必修"],
    "专升本": ["专升本", "专科起点", "升入本科"],
}
TITLE_BONUS = 0.10       # 标题命中一个意图词
BODY_BONUS = 0.04        # 正文命中一个意图词（每组最多计 2 个）
BONUS_CAP = 0.60

# 真正“给出学分数字/毕业总学分口径”的句子长这样，命中它加一笔，
# 用来把「通知里顺口提一句学分」的页面（报名通知、招生简章）和「确实在讲毕业学分要求」的页面分开
import re
CREDIT_FACT = re.compile(r"最低修读\s*\d+\s*学分|毕业总学分|总学分最低|最低毕业学分|最低为\s*\d+\s*学分|修满.{0,6}学分")
GRAD_REVIEW_TITLE = re.compile(r"毕业资格审核|毕业审核|毕业预审|毕业与学位|毕业条件")
FACT_BONUS = 0.12        # 正文给出学分口径
REVIEW_TITLE_BONUS = 0.08  # 标题就是“毕业资格审核/预审”类通知
# 一句话直接点名“专升本 + 数字 + 学分”的，最贴合「专升本毕业要修多少学分」这类问法
ZSB_CREDIT = re.compile(r"专升本[^。；\n]{0,12}?\d+\s*学分|专升本最低修读")
ZSB_BONUS = 0.08

# ============ 大模型配置（可选）============
# 去 platform.deepseek.com 获取 Key，通过环境变量 DEEPSEEK_API_KEY 配置（不要写进代码）
# 不填也能跑，只是只做检索、不生成回答
LLM_API_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()
LLM_BASE_URL = "https://api.deepseek.com/v1/chat/completions"
LLM_MODEL = "deepseek-chat"

# bge 中文模型做检索时，query 前面要加这条指令，效果更好
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："

PROMPT_TEMPLATE = """你是阿坝师范学院官网问答助手，请严格依据下面的参考材料回答问题。

规则：
1. 只使用参考材料里的信息，不要凭自己的知识补充或编造。
2. 如果材料里找不到答案，直接回答“官网公开内容中未找到相关信息”，不要猜。
3. 回答要简洁、准确，分点说明。
4. 末尾列出用到的来源链接。

【参考材料】
{context}

【用户问题】
{question}
"""


def load_resources():
    model = SentenceTransformer(MODEL_NAME)
    client = chromadb.PersistentClient(path=DB_DIR)
    try:
        collection = client.get_collection(COLLECTION)
    except Exception:
        print("⚠ 向量库不存在或已损坏（chroma_db 里找不到 abtu_official）。")
        print("  请先运行 step1_crawl.py、step2_clean_chunk.py、step3_build_index.py 重建向量库。")
        raise SystemExit(1)
    return model, collection


def intent_bonus(question, title, text):
    """按同义说法给块加权，修正“专升本”一词压过“毕业/学分”的检索偏差"""
    bonus = 0.0
    for group_terms in INTENT_GROUPS.values():
        # 这组词只有在问题里被问到时才算数
        if not any(t in question for t in group_terms):
            continue
        if any(t in title for t in group_terms):
            bonus += TITLE_BONUS
        body_hit = sum(1 for t in group_terms if t in text)
        bonus += BODY_BONUS * min(body_hit, 2)
    if any(k in question for k in ("学分", "毕业")):
        if CREDIT_FACT.search(text):
            bonus += FACT_BONUS
        if "毕业" in question and GRAD_REVIEW_TITLE.search(title):
            bonus += REVIEW_TITLE_BONUS
        if "专升本" in question and ZSB_CREDIT.search(text):
            bonus += ZSB_BONUS
    return min(bonus, BONUS_CAP)


def norm_url(url: str) -> str:
    """统一 http/https，避免同一官网页面的两种协议地址被当成两条结果"""
    return url.replace("https://", "http://").strip()


def norm_title(title: str) -> str:
    """去掉站名后缀/前缀、年份和序号，提取通知核心主题，识别跨年份同题通知"""
    t = re.sub(r"[-—_]\s*阿坝师范学院.*$", "", title)
    t = re.sub(r"^阿坝师范学院(?:教务处)?(?:关于)?", "", t)
    t = re.sub(r"20\d{2}\s*[年届]?", "", t)
    t = re.sub(r"[\d\s\u3000，。、；：（）《》〈〉“”\-—_（）()]+", "", t)
    return t


def _bigrams(s: str) -> set:
    return {s[i:i + 2] for i in range(len(s) - 1)} if len(s) >= 2 else ({s} if s else set())


def title_similarity(t1: str, t2: str) -> float:
    """标题二元字符集合的 Jaccard 相似度"""
    b1, b2 = _bigrams(t1), _bigrams(t2)
    if not b1 or not b2:
        return 0.0
    return len(b1 & b2) / len(b1 | b2)


def _pick_diverse(ranked, question, top_k, use_diversity, alpha=0.7):
    """按相关分 + 标题多样性贪心选取 Top-K；问题含明确年份时不做跨年份去重"""
    has_year = bool(re.search(r"20\d{2}\s*[年届]?", question))
    picked, seen_urls = [], set()
    pool = list(ranked[:CANDIDATE])
    scores = [h["score"] for h in pool]
    s_min, s_max = (min(scores), max(scores)) if scores else (0.0, 1.0)
    span = max(s_max - s_min, 1e-6)

    remaining = pool[:]
    while remaining and len(picked) < top_k:
        best_item, best_adj = None, -1e9
        for item in remaining:
            u = norm_url(item["url"])
            if u in seen_urls:
                continue
            rel_norm = (item["score"] - s_min) / span
            adj = rel_norm
            if use_diversity and not has_year and picked:
                nt = norm_title(item["title"])
                max_sim = max(title_similarity(nt, norm_title(p["title"])) for p in picked)
                adj = alpha * rel_norm - (1 - alpha) * max_sim
            if adj > best_adj:
                best_adj, best_item = adj, item

        if best_item is None:
            break
        seen_urls.add(norm_url(best_item["url"]))
        picked.append(best_item)
        remaining = [x for x in remaining if norm_url(x["url"]) not in seen_urls]

    return picked


def retrieve(model, collection, question, top_k=TOP_K, mode="mmr"):
    """检索入口：
    mode='vector' : 纯向量相似度 Top-50 -> 同URL去重取 Top-K（基线）
    mode='rerank' : 向量分 + 意图词面加权重排 -> 同URL去重取 Top-K
    mode='mmr'    : 在 rerank 基础上加入标题多样性去重（MMR-lite），减少跨年份同题通知刷屏
    """
    q_vec = model.encode([QUERY_INSTRUCTION + question],
                         normalize_embeddings=True)[0].tolist()
    res = collection.query(
        query_embeddings=[q_vec],
        n_results=CANDIDATE,
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        title = meta.get("title", "")
        cos = 1 - dist
        score = cos if mode == "vector" else cos + intent_bonus(question, title, doc)
        hits.append({
            "text": doc,
            "title": title,
            "url": meta.get("url", ""),
            "score": round(score, 6),
            "vec_score": cos,
        })

    hits.sort(key=lambda h: -h["score"])
    return _pick_diverse(
        hits, question, top_k,
        use_diversity=(mode == "mmr"),
    )


def build_context(hits):
    parts = []
    for i, h in enumerate(hits, 1):
        parts.append(
            f"[材料{i}] 标题：{h['title']}\n链接：{h['url']}\n内容：{h['text']}"
        )
    return "\n\n".join(parts)


def ask_llm(question, context):
    if not LLM_API_KEY:
        return None
    payload = {
        "model": LLM_MODEL,
        "messages": [{
            "role": "user",
            "content": PROMPT_TEMPLATE.format(context=context, question=question),
        }],
        "temperature": 0.2,
        "stream": False,
    }
    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "Content-Type": "application/json",
    }
    try:
        r = requests.post(LLM_BASE_URL, json=payload, headers=headers, timeout=90)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    except Exception as e:
        return f"[调用大模型失败] {e}"


def main():
    model, collection = load_resources()
    print("知识库已就绪，输入问题开始提问（输入 q 退出）\n")

    while True:
        question = input("你的问题：").strip()
        if question.lower() in ("q", "quit", "exit", ""):
            break

        hits = retrieve(model, collection, question)
        if not hits:
            print("没有召回任何内容，检查一下知识库是否建好了\n")
            continue

        print("\n--- 召回的原文片段 ---")
        for i, h in enumerate(hits, 1):
            print(f"[{i}] 相似度 {h['score']:.3f} | {h['title']}")
            print(f"    {h['url']}")
            print(f"    {h['text'][:150].replace(chr(10), ' ')} ...")

        answer = ask_llm(question, build_context(hits))
        print("\n--- 回答 ---")
        if answer:
            print(answer)
        else:
            print("（未配置大模型 Key，仅展示检索结果。"
                  "配上 DEEPSEEK_API_KEY 环境变量即可生成带出处的回答）")

        print("\n" + "=" * 60 + "\n")


if __name__ == "__main__":
    main()
