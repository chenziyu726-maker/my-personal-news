import os
import re
import json
import time
from datetime import datetime, timezone, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
import feedparser
import requests
import trafilatura
from openai import OpenAI

# 1. 自动读取在 GitHub Secrets 中配置的密钥
FEISHU_WEBHOOK = os.getenv("FEISHU_WEBHOOK")
LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

# 目标精选并抓取正文的英文原文篇数
TARGET_ARTICLE_COUNT = 25

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

# 2. 优化扩容版全球新闻 RSS 源
RSS_FEEDS = {
    # 宏观与财经
    "Reuters Markets": "https://news.google.com/rss/search?q=when:24h+allinurl:reuters.com/markets&ceid=US:en&hl=en-US&gl=US",
    "Bloomberg": "https://news.google.com/rss/search?q=when:24h+allinurl:bloomberg.com&ceid=US:en&hl=en-US&gl=US",
    "WSJ Markets": "https://feeds.a.dj.com/rss/RSSMarketsMain.xml",
    "CNBC Top News": "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100003114",
    "CNBC Finance": "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=10000664",
    "Yahoo Finance": "https://finance.yahoo.com/news/rssindex",
    # 国际政经
    "BBC World": "https://feeds.bbci.co.uk/news/world/rss.xml",
    "BBC Business": "https://feeds.bbci.co.uk/news/business/rss.xml",
    # 科技与 AI
    "TechCrunch": "https://techcrunch.com/feed/",
    "The Verge": "https://www.theverge.com/rss/index.xml",
    "Ars Technica": "https://feeds.arstechnica.com/arstechnica/index",
    "MIT Tech Review": "https://www.technologyreview.com/feed/",
    "Hacker News": "https://hnrss.org/frontpage"
}


def extract_full_text(url: str, fallback_summary: str) -> str:
    """严格控制超时的正文提取：优先直连+trafilatura，失败时用 Jina 兜底"""
    content = ""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=6)
        if resp.status_code == 200 and resp.text:
            content = trafilatura.extract(resp.text) or ""
    except Exception:
        pass

    if len(content) < 200 and "news.google.com" not in url:
        try:
            jina_resp = requests.get(f"https://r.jina.ai/{url}", headers=HEADERS, timeout=8)
            if jina_resp.status_code == 200 and len(jina_resp.text) > 200:
                content = jina_resp.text
        except Exception:
            pass

    final_text = content if len(content) >= 100 else fallback_summary
    return final_text[:1800]


def fetch_single_article(task):
    source, title, link, summary = task
    content = extract_full_text(link, summary)
    return f"【来源】{source}\n【标题】{title}\n【链接】{link}\n【正文内容】{content}\n"


def fetch_rss_candidates(source_url):
    """每个源先抓取最新 8 条标题作为候选池，扩大选材视野"""
    source, url = source_url
    tasks = []
    try:
        resp = requests.get(url, headers=HEADERS, timeout=8)
        feed = feedparser.parse(resp.content)
        for entry in feed.entries[:8]:
            tasks.append((source, entry.title, entry.link, entry.get("summary", "")))
    except Exception as e:
        print(f"抓取 RSS {source} 失败: {e}", flush=True)
    return tasks


def select_representative_articles(client: OpenAI, candidates: list, target_count: int = 25) -> list:
    """第一阶段 AI 精选：从候选标题池中挑选最具代表性、最高价值且去重后的 25 篇"""
    if len(candidates) <= target_count:
        return candidates

    # 构造精简的编号标题列表供大模型快速筛选
    catalog_lines = [
        f"{idx}. [{item[0]}] {item[1]}"
        for idx, item in enumerate(candidates)
    ]
    catalog_text = "\n".join(catalog_lines)

    filter_prompt = (
        f"你是全球财经与科技新闻主编。请从以下 {len(candidates)} 条候选新闻标题中，"
        f"精选出最具代表性、最具全球影响力的 {target_count} 条新闻。\n\n"
        "【筛选标准】：\n"
        "1. 高价值优先：优先选择央行政策、宏观经济数据、重磅财报、头部科技/AI突破、重大并购、监管转向、地缘政经大事。\n"
        "2. 坚决剔除：产品开箱评测、消费折扣导购、明星八卦、地方琐事、纯观点水文。\n"
        "3. 严格去重：同一事件如果多家媒体重复报道，只保留最权威的一篇。\n"
        "4. 板块均衡：尽量覆盖宏观金融、硬核科技与AI、商业巨头、国际政经四大领域，避免集中在单一媒体。\n\n"
        f"请只返回一个包含 {target_count} 个整数编号的 JSON 数组（例如：[0, 3, 7, ...]），不要输出任何其他解释文字。\n\n"
        f"候选列表：\n{catalog_text}"
    )

    try:
        resp = client.chat.completions.create(
            model="qwen-plus",
            messages=[{"role": "user", "content": filter_prompt}],
            temperature=0.1,
            max_tokens=500
        )
        raw_reply = resp.choices[0].message.content.strip()
        match = re.search(r"\[.*?\]", raw_reply, re.S)
        if match:
            indices = json.loads(match.group(0))
            valid_indices = []
            seen = set()
            for i in indices:
                if isinstance(i, int) and 0 <= i < len(candidates) and i not in seen:
                    valid_indices.append(i)
                    seen.add(i)
            # 若不足 25 篇则按顺序补齐
            if len(valid_indices) < target_count:
                for i in range(len(candidates)):
                    if i not in seen:
                        valid_indices.append(i)
                        seen.add(i)
                    if len(valid_indices) >= target_count:
                        break
            return [candidates[i] for i in valid_indices[:target_count]]
    except Exception as e:
        print(f"AI 精选阶段异常，回退默认前 {target_count} 篇: {e}", flush=True)

    return candidates[:target_count]


def fetch_and_summarize() -> str:
    t0 = time.time()
    client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)

    print("1/4 开始并发抓取 RSS 候选池...", flush=True)
    all_candidates = []
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = [executor.submit(fetch_rss_candidates, item) for item in RSS_FEEDS.items()]
        for future in as_completed(futures):
            all_candidates.extend(future.result())

    print(f"2/4 共获取 {len(all_candidates)} 条候选标题，正在由 AI 精选最具代表性的 {TARGET_ARTICLE_COUNT} 篇...", flush=True)
    selected_tasks = select_representative_articles(client, all_candidates, TARGET_ARTICLE_COUNT)

    print(f"3/4 已锁定 {len(selected_tasks)} 篇高代表性新闻（累计耗时 {time.time() - t0:.1f}s），开始并发提取正文...", flush=True)
    raw_news_list = []
    with ThreadPoolExecutor(max_workers=12) as executor:
        futures = [executor.submit(fetch_single_article, task) for task in selected_tasks]
        for future in as_completed(futures):
            try:
                raw_news_list.append(future.result())
            except Exception:
                pass

    print(f"正文提取完成（累计耗时 {time.time() - t0:.1f}s），正在生成全中文深度内参...", flush=True)
    combined_text = "\n---\n".join(raw_news_list)

    system_prompt = (
        "你是一位资深的中文财经与科技新闻主编。你的唯一任务是将英文新闻素材翻译、提炼并撰写为【全简体中文】的深度情报内参。"
        "无论输入素材是什么语言，你的所有输出（包括标题、正文、分析）都必须 100% 使用简体中文，严禁输出英文段落（仅允许保留专有名词、公司名、股票代码或原文链接）。"
    )

    user_prompt = (
        f"以下是今日精选并抓取的 {len(raw_news_list)} 篇高代表性英文新闻素材：\n\n{combined_text}\n\n"
        "========================================\n"
        "请根据上述英文素材，严格按照以下要求输出【全简体中文】深度情报内参：\n\n"
        "【核心内容要求】：\n"
        "1. 语言铁律：必须 100% 使用简体中文撰写！严禁直接输出英文摘要！\n"
        "2. 完整覆盖：这批素材已经过初筛，请完整呈现 20 到 25 条高价值新闻。\n"
        "3. 内容深度：每条新闻字数控制在 160-220 个汉字，必须包含以下三个层次：\n"
        "   - 核心事实与数据：明确时间、主体、关键财务/市场数据、涨跌幅或具体政策条款。\n"
        "   - 背景与深层逻辑：交代事件起因、背后涉及的机构博弈或行业大趋势。\n"
        "   - 潜在影响：分析对金融市场、相关产业链或竞争格局的后续影响。\n\n"
        "【飞书卡片严格排版规范】：\n"
        "1. 严禁使用 #、##、### 等 Markdown 标题符号！板块标题直接使用加粗格式。\n"
        "2. 严禁在原文链接外加反引号！每条新闻末尾严格使用：[原文链接](实际URL)（来源媒体名称）\n"
        "3. 按以下四个板块分类，仅在四个大板块之间独占一行输出 `---SPLIT---`：\n"
        "   **📈 【全球宏观与金融市场】**\n"
        "   **🤖 【硬核科技与AI前沿】**\n"
        "   **🏢 【商业巨头与产业动态】**\n"
        "   **🌍 【国际政经要闻】**\n\n"
        "再次强调：请立即开始用【简体中文】输出完整内参，不要使用英文！"
    )

    response = client.chat.completions.create(
        model="qwen-plus",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.3,
        max_tokens=8000
    )
    print(f"4/4 大模型生成完成（总耗时 {time.time() - t0:.1f}s），准备推送飞书...", flush=True)
    return response.choices[0].message.content


def send_to_feishu(summary_markdown: str):
    """智能合并与限长切分（控制在 3~5 条卡片），并保留原飞书标题关键词"""
    bj_time = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d")

    raw_sections = [s.strip() for s in summary_markdown.split("---SPLIT---") if s.strip()]
    max_len = 2600
    chunks = []
    current_chunk = ""

    for sec in raw_sections:
        if len(sec) > max_len:
            if current_chunk:
                chunks.append(current_chunk.strip())
                current_chunk = ""
            lines = sec.split("\n")
            temp = ""
            for line in lines:
                if len(temp) + len(line) + 1 > max_len:
                    chunks.append(temp.strip())
                    temp = line + "\n"
                else:
                    temp += line + "\n"
            if temp.strip():
                chunks.append(temp.strip())
        else:
            if current_chunk and len(current_chunk) + len(sec) + 2 <= max_len:
                current_chunk += "\n\n" + sec
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sec

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    total = len(chunks)
    for idx, chunk in enumerate(chunks, start=1):
        payload = {
            "msg_type": "interactive",
            "card": {
                "header": {
                    "title": {
                        "tag": "plain_text",
                        "content": f"🌍 全球实时财经与科技深度新闻内参 ({bj_time}) [{idx}/{total}]"
                    },
                    "template": "blue"
                },
                "elements": [
                    {"tag": "markdown", "content": chunk}
                ]
            }
        }
        resp = requests.post(FEISHU_WEBHOOK, json=payload, timeout=15)
        print(f"发送第 {idx}/{total} 条结果: {resp.status_code} - {resp.text}", flush=True)
        if idx < total:
            time.sleep(1.5)


if __name__ == "__main__":
    summary = fetch_and_summarize()
    send_to_feishu(summary)
