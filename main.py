import os
import time
from datetime import datetime, timezone, timedelta
import feedparser
import requests
import trafilatura
from openai import OpenAI

# 1. 自动读取在 GitHub Secrets 中配置的密钥（保持你原有的配置不变）
FEISHU_WEBHOOK = os.getenv("FEISHU_WEBHOOK")
LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

# 2. 优化扩容版全球新闻 RSS 源（平衡各媒体权重，补充路透、彭博、WSJ、HN 等核心源）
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
    """双保险提取正文：优先 trafilatura，失败或过短时用 Jina Reader 兜底"""
    content = ""
    try:
        downloaded = trafilatura.fetch_url(url)
        if downloaded:
            content = trafilatura.extract(downloaded) or ""
    except Exception:
        pass

    # 如果 trafilatura 没抓到足够的正文，使用 Jina Reader 兜底
    if len(content) < 200:
        try:
            jina_resp = requests.get(
                f"https://r.jina.ai/{url}",
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=12
            )
            if jina_resp.status_code == 200 and len(jina_resp.text) > 200:
                content = jina_resp.text
        except Exception:
            pass

    final_text = content if len(content) >= 100 else fallback_summary
    # 提升单篇正文上限至 2500 字符，为大模型提供更充分的数据与背景
    return final_text[:2500]


def fetch_and_summarize() -> str:
    client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
    raw_news_list = []

    for source, url in RSS_FEEDS.items():
        try:
            resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
            feed = feedparser.parse(resp.content)
            # 每个源抓取最新 4 条（13 个源约 52 条，覆盖面更均衡）
            for entry in feed.entries[:4]:
                content = extract_full_text(entry.link, entry.get("summary", ""))
                raw_news_list.append(
                    f"【来源】{source}\n【标题】{entry.title}\n【链接】{entry.link}\n【正文内容】{content}\n"
                )
        except Exception as e:
            print(f"抓取 {source} 失败: {e}")

    combined_text = "\n---\n".join(raw_news_list)

    prompt = (
        "你是一位资深的全球宏观财经、科技与国际新闻主编。请将以下抓取到的英文实时新闻整理成一份高信息密度的深度中文情报内参。\n\n"
        "【核心内容要求】：\n"
        "1. 数量与均衡：精选 20 到 24 条高价值新闻，注意兼顾不同媒体来源，避免全部集中在单一媒体。\n"
        "2. 内容深度（重点）：每条新闻字数控制在 180-250 字，必须包含以下三个层次：\n"
        "   - 核心事实与数据：明确时间、主体、关键财务/市场数据、涨跌幅或具体政策条款。\n"
        "   - 背景与深层逻辑：交代事件起因、背后涉及的机构博弈或行业大趋势。\n"
        "   - 潜在影响：分析对金融市场、相关产业链或竞争格局的后续影响。\n\n"
        "【飞书卡片严格排版规范（必须遵守）】：\n"
        "1. 严禁使用 #、##、### 等 Markdown 标题符号！板块标题请直接使用加粗格式。\n"
        "2. 严禁在原文链接外加反引号！每条新闻末尾必须严格使用标准超链接格式：[原文链接](实际URL)（来源媒体名称）\n"
        "3. 请按以下四个板块分类，每个板块 5-6 条新闻；**每个板块之间必须独占一行输出分隔符 `---SPLIT---`**（用于程序自动分条推送）：\n"
        "   **📈 【全球宏观与金融市场】**\n"
        "   **🤖 【硬核科技与AI前沿】**\n"
        "   **🏢 【商业巨头与产业动态】**\n"
        "   **🌍 【国际政经要闻】**\n\n"
        f"待处理的新闻素材如下：\n{combined_text}"
    )

    response = client.chat.completions.create(
        model="qwen-plus",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=8000  # 放开至 8000，确保 20+ 条深度长文不被大模型自身截断
    )
    return response.choices[0].message.content


def send_to_feishu(summary_markdown: str):
    """按板块拆分并二次限长切分，彻底解决飞书字符超限截断问题"""
    # 获取北京时间日期
    bj_time = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d")

    # 1. 按分隔符拆分为多个板块
    sections = [s.strip() for s in summary_markdown.split("---SPLIT---") if s.strip()]

    # 2. 二次安全校验：单张卡片控制在 2800 字符以内
    chunks = []
    for sec in sections:
        if len(sec) <= 2800:
            chunks.append(sec)
        else:
            lines = sec.split("\n")
            temp = ""
            for line in lines:
                if len(temp) + len(line) > 2800:
                    chunks.append(temp.strip())
                    temp = line + "\n"
                else:
                    temp += line + "\n"
            if temp.strip():
                chunks.append(temp.strip())

    # 3. 依次推送至飞书
    total = len(chunks)
    for idx, chunk in enumerate(chunks, start=1):
        payload = {
            "msg_type": "interactive",
            "card": {
                "header": {
                    "title": {
                        "tag": "plain_text",
                        "content": f"🌍 全球财经与科技深度内参 ({bj_time}) [{idx}/{total}]"
                    },
                    "template": "blue"
                },
                "elements": [
                    {"tag": "markdown", "content": chunk}
                ]
            }
        }
        resp = requests.post(FEISHU_WEBHOOK, json=payload, timeout=15)
        print(f"发送第 {idx}/{total} 条结果: {resp.status_code} - {resp.text}")
        if idx < total:
            time.sleep(1.5)  # 防止触发飞书机器人发送频率限制


if __name__ == "__main__":
    summary = fetch_and_summarize()
    send_to_feishu(summary)
