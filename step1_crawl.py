# -*- coding: utf-8 -*-
r"""
第一步：爬取阿坝师范学院官网的【公开】页面

只抓官网对外公开的内容：学校概况、院系介绍、招生就业信息、通知公告等。
不要用于教务系统、内网、学生信息等非公开地址。

运行：
    python step1_crawl.py

输出：
    pages.json    每条记录 = {"title": 标题, "url": 原链接, "text": 正文}
"""

import json
import re
import time
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

# ============================ 可调参数 ============================
SEED_URLS = [
    # 学校主页
    "https://www.abtu.edu.cn/",
    # 教务处：学籍管理里的毕业与学位审核、专升本，以及教学建设栏目
    "http://jw.abtu.edu.cn/xjgl/byyxwsh.htm",
    "http://jw.abtu.edu.cn/xjgl/zsb.htm",
    "http://jw.abtu.edu.cn/glwj/jxzzygl.htm",
    "http://jw.abtu.edu.cn/jxyjyfz/zyjs.htm",
    # 计算机科学与技术学院：专业介绍、教学管理制度、资源下载
    "http://ctsc.abtu.edu.cn/xygk/zyjs.htm",
    "http://ctsc.abtu.edu.cn/jyjx/jxglzd.htm",
    "http://ctsc.abtu.edu.cn/zyxz/jxzyxz.htm",
]

MAX_PAGES = 150       # 本次最多爬多少页
DELAY = 1.5           # 每页间隔 1.5 秒，别给学校网站太大压力
TIMEOUT = 15

ALLOWED_HOSTS = (
    "abtu.edu.cn", "www.abtu.edu.cn",
    "jw.abtu.edu.cn", "ctsc.abtu.edu.cn", "zs.abtu.edu.cn",
)

# 链接文字占正文的比例超过这个值，判定为列表页：只顺着往下爬，不收录内容
LIST_PAGE_LINK_RATIO = 0.55


SKIP_EXT = (
    ".jpg", ".jpeg", ".png", ".gif", ".bmp", ".svg", ".ico",
    ".css", ".js", ".zip", ".rar", ".7z", ".mp4", ".mp3", ".avi",
    ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".pdf",
)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}

# 正文容器候选 CSS 选择器（按优先级依次尝试）
CONTENT_SELECTORS = [
    "div.v_news_content",
    "div#vsb_content",
    "div.article-content",
    "div.content",
    "div.news_content",
    "div.article",
    "div.con",
    "div.text",
    "article",
    "div.main-content",
]

# 明显是导航/页脚的固定文案，清洗时丢弃
BOILERPLATE = (
    "版权所有", "技术支持", "网站地图", "联系我们", "蜀ICP备",
    "川公网安备", "上一篇", "下一篇", "返回顶部", "首页",
)
# =================================================================


def is_allowed(url: str) -> bool:
    p = urlparse(url)
    if p.scheme not in ("http", "https"):
        return False
    if p.netloc.lower() not in [h.lower() for h in ALLOWED_HOSTS]:
        return False
    if p.path.lower().endswith(SKIP_EXT):
        return False
    return True


def fetch(url: str):
    """抓一页，返回 (title, text) 或 None"""
    try:
        time.sleep(DELAY)
        resp = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
        if resp.status_code != 200:
            return None
        html = decode_html(resp)
    except Exception as e:
        print(f"  [跳过] {url} -> {e}")
        return None

    soup = BeautifulSoup(html, "html.parser")

    # 干掉明显无用的标签
    for tag in soup(["script", "style", "noscript", "nav", "header",
                     "footer", "aside", "iframe"]):
        tag.decompose()

    # 标题
    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()
    if not title:
        h1 = soup.find("h1")
        title = h1.get_text(strip=True) if h1 else url

    # 正文：优先用容器选择器，取文字最多的那个
    best_text = ""
    for sel in CONTENT_SELECTORS:
        for node in soup.select(sel):
            t = node.get_text("\n", strip=True)
            if len(t) > len(best_text):
                best_text = t
        if len(best_text) > 200:
            break

    # 兜底：整页文字
    if len(best_text) < 200 and soup.body:
        best_text = soup.body.get_text("\n", strip=True)

    return title, best_text


def collect_links(soup_html, base_url):
    """从页面里提取同一站点的链接"""
    soup = BeautifulSoup(soup_html, "html.parser")
    links = set()
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if not href or href.startswith(("javascript:", "mailto:", "tel:", "#")):
            continue
        full = urljoin(base_url, href)
        full = full.split("#")[0]          # 去掉锚点
        if is_allowed(full):
            links.add(full)
    return links


def extract_main_text(soup) -> str:
    """从页面里抠出正文

    1. 先按常见正文容器选择器匹配（快、准）
    2. 匹配不上就通用兜底：遍历所有 div/td/section/article，
       用「文字量 × (1 - 链接文字占比)」打分，取分最高的块
       —— 这个打分能自动排除导航栏和栏目列表
    """
    for sel in CONTENT_SELECTORS:
        for node in soup.select(sel):
            t = node.get_text("\n", strip=True)
            if len(t) >= 200:
                return t

    best_text, best_score = "", 0.0
    for node in soup.find_all(["div", "td", "section", "article"]):
        t = node.get_text("\n", strip=True)
        if len(t) < 200:
            continue
        link_len = sum(len(a.get_text(strip=True)) for a in node.find_all("a"))
        ratio = link_len / len(t)
        score = len(t) * (1 - ratio)
        if score > best_score:
            best_score, best_text = score, t
    return best_text


def decode_html(resp) -> str:
    """确保拿到正确的中文文本

    教务处等子站返回的是带 BOM 的 UTF-8，用 apparent_encoding 判断会解成乱码，
    所以直接按字节依次尝试：utf-8-sig -> utf-8 -> gb18030。
    """
    raw = resp.content
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def main():
    from collections import deque

    # 优先队列：教务处、计算机学院的页面先抓（毕业条件、培养方案都在这里）
    priority_hosts = ("jw.abtu.edu.cn", "ctsc.abtu.edu.cn")
    high = deque(SEED_URLS)
    low = deque()
    seen = set()
    pages = []

    while (high or low) and len(pages) < MAX_PAGES:
        url = high.popleft() if high else low.popleft()
        if url in seen:
            continue
        seen.add(url)

        print(f"[{len(pages) + 1}/{MAX_PAGES}] 抓取 {url}")
        try:
            time.sleep(DELAY)
            resp = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
            if resp.status_code != 200:
                print(f"  [跳过] 状态码 {resp.status_code}")
                continue
            html = decode_html(resp)
        except Exception as e:
            print(f"  [跳过] {e}")
            continue

        # 抽正文
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "noscript", "nav", "header",
                         "footer", "aside", "iframe"]):
            tag.decompose()

        title = soup.title.string.strip() if (soup.title and soup.title.string) else url

        best = extract_main_text(soup)

        # 收集本页链接
        links = collect_links(html, url)

        # 列表页判定：链接文字占正文比例很高 -> 只是栏目索引，不收录内容
        link_text_len = sum(len(a.get_text(strip=True)) for a in soup.find_all("a"))
        ratio = link_text_len / max(1, len(best))
        is_list_page = ratio > LIST_PAGE_LINK_RATIO

        if len(best) >= 200 and not is_list_page:
            pages.append({"title": title, "url": url, "text": best})
            print(f"  ✓ 收录，正文 {len(best)} 字（链接占比 {ratio:.0%}）")
        elif is_list_page:
            print(f"  列表页（链接占比 {ratio:.0%}），只往下爬")
        else:
            print("  正文太短，只当作跳板页")

        # 分优先级入队：教务处/学院优先，其他站点其次；文章页排在同级前面
        for link in links:
            if link in seen:
                continue
            is_key_host = any(h in link for h in priority_hosts)
            if is_key_host:
                if "/info/" in link:
                    high.appendleft(link)
                else:
                    high.append(link)
            else:
                if "/info/" in link:
                    low.appendleft(link)
                else:
                    low.append(link)

    with open("pages.json", "w", encoding="utf-8") as f:
        json.dump(pages, f, ensure_ascii=False, indent=2)

    print(f"\n完成：共收录 {len(pages)} 个页面，已写入 pages.json")


if __name__ == "__main__":
    main()
