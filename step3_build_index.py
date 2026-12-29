# -*- coding: utf-8 -*-
r"""
第三步：向量化 + 建库

读取 chunks.json -> 用中文向量模型 bge-small-zh-v1.5 编码 -> 存进本地 Chroma 库

运行：
    python step3_build_index.py

输出：
    .\chroma_db\ 目录（本地向量库，下次直接查，不用重建）

注意：
    第一次运行会从 HuggingFace 下载模型（约 100MB），已设置国内镜像 hf-mirror.com。
"""

import json
import os
import shutil

# 国内网络加速：下载模型走镜像站（必须在 import sentence_transformers 之前设置）
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import chromadb
from sentence_transformers import SentenceTransformer

# 用脚本所在目录的绝对路径，双击 bat / 在别的目录运行都不会找不到库
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHUNKS_PATH = os.path.join(BASE_DIR, "chunks.json")
DB_DIR = os.path.join(BASE_DIR, "chroma_db")

MODEL_NAME = "BAAI/bge-small-zh-v1.5"
COLLECTION = "abtu_official"
BATCH = 64


def main():
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    if not chunks:
        print("chunks.json 是空的，请先跑 step1 和 step2")
        return

    print(f"共 {len(chunks)} 个文本块，开始加载向量模型 {MODEL_NAME} ...")
    model = SentenceTransformer(MODEL_NAME)
    print("模型加载完成，开始编码 ...")

    # 每次重建先把旧库整个删掉再新建：
    # 以前是 delete_collection + create_collection，反复重建会留下
    # 一堆孤儿向量目录，偶尔还会出现 sqlite 里记的 collection ID
    # 和实际数据对不上（报 Collection ... does not exist），整目录删最干净。
    if os.path.exists(DB_DIR):
        shutil.rmtree(DB_DIR)
    client = chromadb.PersistentClient(path=DB_DIR)

    collection = client.create_collection(
        name=COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )

    total = 0
    for i in range(0, len(chunks), BATCH):
        batch = chunks[i:i + BATCH]
        texts = [c["text"] for c in batch]
        # 编码时把页面标题拼进正文：标题里的“毕业资格审核”“专升本”等信息量很大，
        # 只编码正文会让语义偏弱的小段落召不回来；入库文本仍用原文，避免污染回答
        texts_for_embed = [c.get("title", "") + "\n" + c["text"] for c in batch]

        # 文本入库不需要加 query 指令，直接编码
        vectors = model.encode(texts_for_embed, normalize_embeddings=True,
                               show_progress_bar=False)

        collection.add(
            ids=[c["id"] for c in batch],
            documents=texts,
            embeddings=[v.tolist() for v in vectors],
            metadatas=[{
                "title": c.get("title", ""),
                "url": c.get("url", ""),
                "part": c.get("part", 0),
            } for c in batch],
        )
        total += len(batch)
        print(f"  已写入 {total}/{len(chunks)}")

    print(f"\n建库完成：{total} 条向量已存入 {DB_DIR}")
    print("下一步运行：python step4_ask.py")


if __name__ == "__main__":
    main()
