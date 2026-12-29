# -*- coding: utf-8 -*-
r"""
第二步：清洗 + 分块（带跨页面去噪）

读取 pages.json
  -> 单页清洗（去空行、去固定页脚）
  -> 跨页面去噪（在很多页面都出现的短行 = 导航栏，直接丢弃）
  -> 切成 300 字左右的小块（带重叠）
  -> 写出 chunks.json

运行：
    python step2_clean_chunk.py
"""

import json
import re
from collections import Counter

CHUNK_SIZE = 300     # 每块目标字数
OVERLAP = 60         # 块之间重叠的字数，避免语义被切断
MIN_CHUNK = 60       # 太短的块直接丢弃

# 出现在超过这个比例页面里的短行，判定为导航/页脚，全库删掉
BOILERPLATE_RATIO = 0.3
BOILERPLATE_MAX_LEN = 200

# 短行判定规则：长度不超过 N 且出现在至少 M 个页面里，就当导航
SHORT_LINE_MAX_LEN = 12
SHORT_LINE_MIN_PAGES = 4

# 已知的全站导航标签（手动兜底，最稳）
NAV_BLOCKLIST = {
    "VPN", "图书馆", "统一门户", "书记信箱", "校长信箱", "信息公开",
    "学校首页", "首页", "学校概况", "学校简介", "历史沿革", "现任领导",
    "历任领导", "阿师标识", "映象阿师", "宣传片", "学校地图", "领导关怀",
    "招生信息", "招生就业", "人才培养", "科学研究", "校园文化", "党建思政",
    "|", ">", ">>",
}

# 单页清洗时要剔除的行
DROP_LINE_KEYWORDS = (
    "版权所有", "技术支持", "蜀ICP备", "川公网安备", "网站地图",
    "联系我们", "返回顶部", "上一篇", "下一篇", "打印本页",
    "关闭窗口", "分享到", "扫码关注", "点击量", "设为首页", "加入收藏",
)


# 纯数字行（学校网页常把一个数字单独排成一行，如“6”“2026”“50”）
NUMERIC_LINE = re.compile(r"[\d\.\-—/％%]{1,8}")

# 规章制度条款与章节小标题属于正文结构，不能当导航噪音删掉
STRUCTURE_LINE = re.compile(r"^第[0-9一二三四五六七八九十百]+[条章节]|.{2,10}(?:条件|要求|标准|办法)$")
# 导航短行里一般没有这些中文标点，带标点的是正文句子，不能当导航删
SENTENCE_PUNCT = re.compile(r"[，。、；：（）《》]")


def merge_numeric_lines(text: str) -> str:
    """把被网页排版拆开的数字接回句子，避免“应最低修读 / 6 / 学分”这种碎片"""
    lines = [ln for ln in text.split("\n") if ln.strip()]
    out = []
    for line in lines:
        if NUMERIC_LINE.fullmatch(line) and out:
            out[-1] = out[-1] + line          # 数字单独成行 -> 接回上一行
        else:
            out.append(line)

    merged = []
    for line in out:
        if merged and re.search(r"\d$", merged[-1]) and not re.match(r"^[，。、；：）)]", line):
            merged[-1] = merged[-1] + line    # 上一行以数字收尾 -> 与下一行接起来
        else:
            merged.append(line)
    return "\n".join(merged)


def clean_page(text: str) -> str:
    """单页清洗"""
    lines = []
    for raw in text.split("\n"):
        line = raw.strip()
        if not line:
            continue
        if any(k in line for k in DROP_LINE_KEYWORDS):
            continue
        if re.fullmatch(r"[\W_]+", line):      # 纯符号
            continue
        line = re.sub(r"[ \t\u3000]+", " ", line)
        lines.append(line)
    text = "\n".join(lines)
    text = re.sub(r"\n{2,}", "\n", text)
    text = merge_numeric_lines(text)
    return text.strip()


def find_boilerplate(bodies):
    """统计跨页面高频行，返回噪音行集合

    三条规则叠加：
      1. 命中全站导航词表 -> 删
      2. 短行（<=12 字）且出现在 4 个以上页面 -> 导航
      3. 长行（<=200 字）且出现在 30% 以上页面 -> 模板文字
    """
    counter = Counter()
    for body in bodies:
        for line in set(body.split("\n")):     # 同页只算一次
            counter[line] += 1

    page_count = max(1, len(bodies))
    long_threshold = max(3, int(page_count * BOILERPLATE_RATIO))

    noise = set()
    for line, c in counter.items():
        if line in NAV_BLOCKLIST:
            noise.add(line)
        # 保护“第一条/第五章/申请条件”等正文结构标题，避免跨页复现时误删
        elif STRUCTURE_LINE.search(line):
            continue
        # 含数字的行很可能是正文数据（如“6”“4”“2026”“第3条”），
        # 学校网页常把一个数字单独成行，一旦按“高频短行=导航”删掉，
        # 学分、分数线这类关键数字就全没了，所以这里一律保留。
        elif re.search(r"\d", line):
            continue
        elif len(line) <= SHORT_LINE_MAX_LEN and c >= SHORT_LINE_MIN_PAGES \
                and not SENTENCE_PUNCT.search(line):
            noise.add(line)
        elif len(line) <= BOILERPLATE_MAX_LEN and c >= long_threshold:
            noise.add(line)
    return noise


def remove_boilerplate(body: str, noise: set) -> str:
    kept = [ln for ln in body.split("\n") if ln.strip() and ln.strip() not in noise]
    return "\n".join(kept).strip()


HEADING_PREFIX = re.compile(
    r"^(第[0-9一二三四五六七八九十百]+[条章节]|[一二三四五六七八九十]+、|\（[一二三四五六七八九十]+\）|\([一二三四五六七八九十]+\)|\d{1,2}[、.])"
)


def merge_paragraph_lines(text: str) -> str:
    """把网页 <br> 排版造成的句中断行接回完整句子，保留条款与标题换行"""
    out, buf = [], ""
    for raw in text.split("\n"):
        s = raw.strip()
        if not s:
            continue
        is_short_heading = bool(HEADING_PREFIX.match(s)) and len(s) <= 28
        if is_short_heading:
            if buf:
                out.append(buf)
                buf = ""
            out.append(s)
            continue
        starts_new = bool(HEADING_PREFIX.match(s)) or bool(buf and buf[-1] in "。！？；：:?!;")
        if starts_new and buf:
            out.append(buf)
            buf = s
        else:
            buf = (buf + s) if buf else s
    if buf:
        out.append(buf)
    return "\n".join(out)


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = OVERLAP):
    """按长度切块，带重叠"""
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        piece = text[start:end].strip()
        if len(piece) >= MIN_CHUNK:
            chunks.append(piece)
        if end >= n:
            break
        start = end - overlap
    return chunks


def main():
    with open("pages.json", "r", encoding="utf-8") as f:
        pages = json.load(f)

    # 1) 单页清洗
    cleaned = []
    for p in pages:
        body = clean_page(p.get("text", ""))
        if len(body) >= MIN_CHUNK:
            cleaned.append({"title": p.get("title", ""),
                            "url": p.get("url", ""),
                            "text": body})

    # 1.5) 同一页面被 http / https 各爬一份，按“标题+正文开头”去重
    seen = set()
    deduped = []
    for c in cleaned:
        key = (re.sub(r"[-—\s]*阿坝师范学院教务处\s*$", "", c["title"]).strip(),
               c["text"][:200])
        if key in seen:
            continue
        seen.add(key)
        deduped.append(c)
    print(f"去重：{len(cleaned)} -> {len(deduped)} 个页面（剔除 http/https 重复页）")
    cleaned = deduped

    # 2) 跨页面去噪
    noise = find_boilerplate([c["text"] for c in cleaned])
    print(f"识别出 {len(noise)} 条全站通用噪音行（导航/页脚），已剔除")
    if noise:
        print("  例如:", "、".join(list(noise)[:8]))

    # 3) 分块
    all_chunks = []
    idx = 0
    for page in cleaned:
        body = merge_paragraph_lines(remove_boilerplate(page["text"], noise))
        if len(body) < MIN_CHUNK:
            continue
        pieces = split_text(body) or [body]
        for k, piece in enumerate(pieces):
            all_chunks.append({
                "id": f"c{idx:05d}",
                "text": piece,
                "title": page["title"],
                "url": page["url"],
                "part": k + 1,
            })
            idx += 1

    with open("chunks.json", "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    print(f"\n清洗分块完成：{len(cleaned)} 个页面 -> {len(all_chunks)} 个文本块")
    if all_chunks:
        print("\n--- 抽样看第 1 块 ---")
        print("标题:", all_chunks[0]["title"])
        print("链接:", all_chunks[0]["url"])
        print("内容:", all_chunks[0]["text"][:200], "...")


if __name__ == "__main__":
    main()
