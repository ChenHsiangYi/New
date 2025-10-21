"""
信用卡回饋推薦引擎 - LLM 增強版

主要特色：
1. 使用 Gemini API 智能解析卡片回饋規則
2. LLM 語意匹配商家與通路
3. 智能提取基本回饋率（不再硬編碼）
4. 綜合 AI 評分與規則引擎的雙重推薦
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    print("⚠️  未安裝 google-generativeai，將使用基礎規則引擎")
    print("   安裝方式: pip install google-generativeai")

# ==================== Gemini 設定 ====================

GEMINI_API_KEY = "AIzaSyBccLH3EdwEc-gEYNf_C1YGhl8apPTe25A"

if GEMINI_AVAILABLE:
    genai.configure(api_key=GEMINI_API_KEY)
    gemini_model = genai.GenerativeModel("gemini-2.0-flash-exp")

# ==================== 資料模型 ====================

@dataclass(frozen=True)
class Period:
    """活動期間"""
    start: Optional[dt.date] = None
    end: Optional[dt.date] = None

    def contains(self, target_date: dt.date) -> bool:
        if self.start and target_date < self.start:
            return False
        if self.end and target_date > self.end:
            return False
        return True

@dataclass(frozen=True)
class RewardRule:
    """回饋規則"""
    name: str
    rate_percent: float
    merchants: List[str]
    conditions: List[str]
    period: Period
    priority: int = 0

@dataclass(frozen=True)
class Card:
    """信用卡"""
    bank: str
    product: str
    card_id: str
    card_name: str
    raw_content: str
    rules: Tuple[RewardRule, ...]
    base_rate: float  # 基本回饋率

    @property
    def display_name(self) -> str:
        return self.card_name

@dataclass
class RewardOutcome:
    """回饋結果"""
    card_id: str
    card_name: str
    rule_name: str
    rate_percent: float
    match_score: float
    ai_reasoning: str = ""
    notes: List[str] = field(default_factory=list)

# ==================== Gemini AI 輔助函數 ====================

def gemini_extract_base_rate(card_data: Dict) -> float:
    """使用 Gemini 提取卡片的基本回饋率"""
    if not GEMINI_AVAILABLE:
        return 0.5  # 預設值
    
    card_name = card_data.get('cardName', '')
    raw_content = card_data.get('rawContent', '')
    parsed_content = card_data.get('parsedData', {})
    
    # 組合卡片資訊
    card_info = f"""
卡片名稱：{card_name}
發卡銀行：{card_data.get('issuer', '')}

原始內容摘要：
{raw_content[:1500]}

已解析資料：
{json.dumps(parsed_content, ensure_ascii=False)[:800]}
"""
    
    prompt = f"""
請分析這張信用卡的「一般消費基本回饋率」（不含任何特殊通路或活動加碼）。

{card_info}

請只回傳一個數字（百分比），例如：
- 如果一般消費是 0.3%，回傳：0.3
- 如果一般消費是 1%，回傳：1.0
- 如果找不到明確資訊，根據卡片類型合理推測（例如數位帳戶卡通常 1%，一般卡 0.5%）

只要回傳數字，不要其他說明：
"""
    
    try:
        response = gemini_model.generate_content(prompt)
        result = response.text.strip()
        
        # 提取數字
        match = re.search(r'(\d+\.?\d*)', result)
        if match:
            rate = float(match.group(1))
            if 0 <= rate <= 10:  # 合理範圍檢查
                return rate
    except Exception as e:
        print(f"⚠️  Gemini 提取基本回饋率失敗: {e}")
    
    return 0.5  # 預設值

def gemini_extract_rules(card_data: Dict) -> List[RewardRule]:
    """使用 Gemini 智能提取卡片回饋規則"""
    if not GEMINI_AVAILABLE:
        return []
    
    card_name = card_data.get('cardName', '')
    raw_content = card_data.get('rawContent', '')
    
    prompt = f"""
請分析這張信用卡的回饋規則，並以 JSON 格式回傳。

卡片名稱：{card_name}

卡片資訊：
{raw_content[:2000]}

請提取所有特殊回饋規則（不含一般消費），格式如下：
[
  {{
    "name": "規則名稱",
    "rate": 3.0,
    "merchants": ["蝦皮", "momo"],
    "conditions": ["需登錄", "每月上限500元"],
    "period_start": "2024/01/01",
    "period_end": "2024/12/31"
  }}
]

注意：
1. rate 必須是數字（百分比）
2. merchants 是適用的商家/通路列表
3. 如果沒有期間限制，period_start 和 period_end 可以是 null
4. 只提取有明確回饋率的規則

直接回傳 JSON 陣列，不要其他說明：
"""
    
    try:
        response = gemini_model.generate_content(prompt)
        result = response.text.strip()
        
        # 清理 Markdown 程式碼區塊
        if result.startswith('```'):
            result = re.sub(r'^```json?\s*\n?', '', result)
            result = re.sub(r'\n?```\s*$', '', result)
        
        rules_data = json.loads(result)
        
        rules = []
        for rule_data in rules_data:
            # 解析期間
            period = Period()
            if rule_data.get('period_start') and rule_data.get('period_end'):
                try:
                    start = dt.datetime.strptime(rule_data['period_start'], '%Y/%m/%d').date()
                    end = dt.datetime.strptime(rule_data['period_end'], '%Y/%m/%d').date()
                    period = Period(start=start, end=end)
                except:
                    pass
            
            rule = RewardRule(
                name=rule_data.get('name', '未命名規則'),
                rate_percent=float(rule_data.get('rate', 0)),
                merchants=rule_data.get('merchants', []),
                conditions=rule_data.get('conditions', []),
                period=period,
                priority=5 if rule_data.get('merchants') else 1,
            )
            
            if rule.rate_percent > 0:
                rules.append(rule)
        
        return rules
        
    except Exception as e:
        print(f"⚠️  Gemini 提取規則失敗 ({card_name}): {e}")
        return []

def gemini_match_and_rank(query: str, cards_with_rules: List[Tuple[Card, List[RewardRule]]]) -> List[Dict]:
    """使用 Gemini 智能匹配並排序卡片"""
    if not GEMINI_AVAILABLE or not cards_with_rules:
        return []
    
    # 準備卡片資訊
    cards_info = []
    for idx, (card, rules) in enumerate(cards_with_rules):
        rules_text = "\n".join([
            f"  - {r.name}: {r.rate_percent}% {'(' + ', '.join(r.merchants[:3]) + ')' if r.merchants else '(一般消費)'}"
            for r in rules[:5]  # 只列前5個規則
        ])
        
        cards_info.append(f"""
{idx+1}. {card.card_name} (基本回饋 {card.base_rate}%)
{rules_text}
""")
    
    prompt = f"""
使用者想在「{query}」消費，請推薦最適合的信用卡。

可選卡片：
{"".join(cards_info)}

請評估每張卡片的適合度，並以 JSON 格式回傳排序結果：
[
  {{
    "card_index": 0,
    "recommended_rule": "規則名稱",
    "rate": 3.0,
    "match_score": 95,
    "reasoning": "推薦理由"
  }}
]

評分標準：
- match_score: 0-100 分，表示與消費場景的匹配度
- 考慮因素：回饋率、通路匹配、條件限制等
- 請按 rate × match_score 的綜合分數排序

只回傳 JSON，不要其他說明：
"""
    
    try:
        response = gemini_model.generate_content(prompt)
        result = response.text.strip()
        
        # 清理 Markdown
        if result.startswith('```'):
            result = re.sub(r'^```json?\s*\n?', '', result)
            result = re.sub(r'\n?```\s*$', '', result)
        
        rankings = json.loads(result)
        return rankings
        
    except Exception as e:
        print(f"⚠️  Gemini 排序失敗: {e}")
        return []

# ==================== 基礎規則引擎（備用） ====================

def extract_percentages(text: str) -> List[float]:
    """從文字提取百分比"""
    if not isinstance(text, str):
        return []
    
    percentages = []
    pattern = r'(\d+(?:\.\d+)?)\s*[%％]'
    for match in re.finditer(pattern, text):
        percentages.append(float(match.group(1)))
    
    return percentages

def extract_basic_rules(doc: Dict) -> Tuple[float, List[RewardRule]]:
    """基礎規則提取（不使用 LLM）"""
    rules = []
    base_rate = 0.5
    
    # 從 benefits 提取
    benefits = doc.get('benefits', [])
    if isinstance(benefits, list):
        for benefit in benefits:
            if not isinstance(benefit, dict):
                continue
            
            rate_text = benefit.get('rewardRate', '')
            rates = extract_percentages(str(rate_text))
            
            if not rates:
                for field in ['category', 'cap']:
                    rates = extract_percentages(str(benefit.get(field, '')))
                    if rates:
                        break
            
            if rates:
                rate = max(rates)
                merchants = benefit.get('merchants', [])
                
                # 判斷是否為基本回饋
                category = str(benefit.get('category', '')).lower()
                if '一般' in category or '基本' in category or not merchants:
                    base_rate = max(base_rate, rate)
                else:
                    rule = RewardRule(
                        name=benefit.get('category', '特殊回饋'),
                        rate_percent=rate,
                        merchants=merchants if isinstance(merchants, list) else [],
                        conditions=benefit.get('conditions', []),
                        period=Period(),
                        priority=3,
                    )
                    rules.append(rule)
    
    return base_rate, rules

# ==================== 推薦引擎 ====================

class RewardEngine:
    """回饋推薦引擎"""
    
    def __init__(self, cards: List[Card], use_ai: bool = True):
        self.cards = cards
        self.use_ai = use_ai and GEMINI_AVAILABLE
    
    def recommend(
        self,
        query: str,
        txn_date: dt.date,
        limit_top_k: int = 3,
    ) -> List[RewardOutcome]:
        """推薦最佳回饋卡片"""
        
        if self.use_ai:
            return self._recommend_with_ai(query, txn_date, limit_top_k)
        else:
            return self._recommend_basic(query, txn_date, limit_top_k)
    
    def _recommend_with_ai(self, query: str, txn_date: dt.date, limit_top_k: int) -> List[RewardOutcome]:
        """使用 AI 推薦"""
        print("🤖 使用 Gemini AI 進行智能推薦...\n")
        
        # 準備資料
        cards_with_rules = []
        for card in self.cards:
            valid_rules = [r for r in card.rules if r.period.contains(txn_date)]
            cards_with_rules.append((card, valid_rules))
        
        # AI 排序
        rankings = gemini_match_and_rank(query, cards_with_rules)
        
        if not rankings:
            print("⚠️  AI 排序失敗，使用基礎引擎\n")
            return self._recommend_basic(query, txn_date, limit_top_k)
        
        # 轉換為輸出格式
        outcomes = []
        for rank in rankings[:limit_top_k]:
            try:
                card_idx = rank['card_index']
                card, rules = cards_with_rules[card_idx]
                
                outcome = RewardOutcome(
                    card_id=card.card_id,
                    card_name=card.card_name,
                    rule_name=rank.get('recommended_rule', '一般消費'),
                    rate_percent=rank.get('rate', card.base_rate),
                    match_score=rank.get('match_score', 50),
                    ai_reasoning=rank.get('reasoning', ''),
                )
                outcomes.append(outcome)
            except:
                continue
        
        return outcomes
    
    def _recommend_basic(self, query: str, txn_date: dt.date, limit_top_k: int) -> List[RewardOutcome]:
        """基礎規則引擎推薦"""
        query_lower = query.lower()
        outcomes = []
        
        for card in self.cards:
            best_rate = card.base_rate
            best_rule = f"一般消費 {card.base_rate}%"
            match_score = 1.0
            
            for rule in card.rules:
                if not rule.period.contains(txn_date):
                    continue
                
                # 簡單關鍵字匹配
                rule_match = any(
                    m.lower() in query_lower or query_lower in m.lower()
                    for m in rule.merchants
                )
                
                if rule_match and rule.rate_percent > best_rate:
                    best_rate = rule.rate_percent
                    best_rule = rule.name
                    match_score = 5.0
            
            outcome = RewardOutcome(
                card_id=card.card_id,
                card_name=card.card_name,
                rule_name=best_rule,
                rate_percent=best_rate,
                match_score=match_score,
            )
            outcomes.append(outcome)
        
        # 排序
        outcomes.sort(key=lambda x: (x.rate_percent, x.match_score), reverse=True)
        return outcomes[:limit_top_k]

# ==================== 資料載入 ====================

def load_cards_from_db(uri: str, use_ai: bool = True) -> List[Card]:
    """從 MongoDB 載入卡片"""
    try:
        import pymongo
    except ImportError:
        print("❌ 請安裝 pymongo: pip install pymongo")
        return []
    
    client = pymongo.MongoClient(uri)
    db_name = uri.rsplit('/', 1)[-1] if '/' in uri else 'creditCardDB'
    db = client.get_database(db_name)
    
    # 找 collection
    coll = None
    for name in ['creditCards', 'cards']:
        if name in db.list_collection_names():
            coll = db.get_collection(name)
            break
    if coll is None:
        coll = db.get_collection('creditCards')
    
    cards = []
    total = coll.count_documents({})
    
    print(f"📚 正在載入 {total} 張信用卡...")
    
    for idx, doc in enumerate(coll.find({}), 1):
        card_name = doc.get('cardName', 'Unknown')
        print(f"  [{idx}/{total}] {card_name}", end='')
        
        if use_ai and GEMINI_AVAILABLE:
            # 使用 AI 提取
            base_rate = gemini_extract_base_rate(doc)
            rules = gemini_extract_rules(doc)
            print(f" ✓ (AI: 基本 {base_rate}%, {len(rules)} 條規則)")
        else:
            # 基礎提取
            base_rate, rules = extract_basic_rules(doc)
            print(f" ✓ (基本 {base_rate}%, {len(rules)} 條規則)")
        
        card = Card(
            bank=doc.get('issuer', 'Unknown'),
            product=card_name,
            card_id=str(doc.get('_id')),
            card_name=card_name,
            raw_content=doc.get('rawContent', ''),
            rules=tuple(rules),
            base_rate=base_rate,
        )
        cards.append(card)
    
    client.close()
    print(f"\n✅ 載入完成！\n")
    return cards

# ==================== CLI 介面 ====================

def run_cli():
    parser = argparse.ArgumentParser(description="信用卡回饋推薦引擎 (AI 增強版)")
    parser.add_argument("merchant", type=str, help="商家/類別關鍵字")
    parser.add_argument("--date", type=str, default=None, help="交易日期 YYYY-MM-DD")
    parser.add_argument("--top", type=int, default=3, help="顯示前幾名")
    parser.add_argument("--db-uri", type=str, default="mongodb://localhost:27017/creditCardDB", help="MongoDB URI")
    parser.add_argument("--no-ai", action="store_true", help="不使用 AI（使用基礎規則引擎）")
    
    args = parser.parse_args()
    
    txn_date = dt.date.today() if not args.date else dt.date.fromisoformat(args.date)
    use_ai = not args.no_ai
    
    print("=" * 70)
    print("💳 信用卡回饋推薦引擎 (AI 增強版)")
    print("=" * 70)
    print(f"🔍 查詢：{args.merchant}")
    print(f"📅 日期：{txn_date}")
    print(f"🤖 AI 模式：{'開啟 (Gemini)' if use_ai and GEMINI_AVAILABLE else '關閉 (基礎引擎)'}")
    print("=" * 70)
    print()
    
    # 載入卡片
    cards = load_cards_from_db(args.db_uri, use_ai=use_ai)
    
    if not cards:
        print("❌ 未載入任何卡片")
        return
    
    # 推薦
    engine = RewardEngine(cards, use_ai=use_ai)
    outcomes = engine.recommend(
        query=args.merchant,
        txn_date=txn_date,
        limit_top_k=args.top,
    )
    
    if not outcomes:
        print("❌ 未找到適合的回饋卡片\n")
        return
    
    # 顯示結果
    print("🏆 推薦結果：")
    print("=" * 70)
    
    for idx, outcome in enumerate(outcomes, 1):
        print(f"\n{idx}. {outcome.card_name}")
        print(f"   📌 規則：{outcome.rule_name}")
        print(f"   💰 回饋率：{outcome.rate_percent:.2f}%")
        print(f"   📊 匹配度：{outcome.match_score:.0f}/100")
        
        if outcome.ai_reasoning:
            print(f"   💡 推薦理由：{outcome.ai_reasoning}")
        
        if outcome.notes:
            print(f"   ℹ️  備註：{'; '.join(outcome.notes)}")
    
    print("\n" + "=" * 70)

if __name__ == "__main__":
    run_cli()