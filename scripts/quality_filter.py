"""Qwen4 生成回答と Gemma 4 校正回答の自動品質検査・学習データ生成ツール。

Colab の CPU ランタイムおよびローカル環境の両方から実行できる。
外部ライブラリに依存せず、Python 標準ライブラリのみで動作する。
"""

from __future__ import annotations

import argparse
import difflib
import json
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# 日本語の JIS 基本水準 (cp932) に含まれない代表的な中国語簡体字
_RAW_SIMPLIFIED_CANDIDATES = (
    "们这为个说对时过还没进给现应经问题发展统软码逻辑语处结构"
    "让从会来里么样着点开关动电车书长门间问东马鸟鱼风飞气无"
    "业产义乐习乡买乱争亲亿仅仆仑仓仪价众优伙伞伟传伤伦伪"
    "体余佣佩佳侦侧侨俩俭债倾假偿储儿兑党兰兴养兽内冈册写"
    "军农冲决况冷净凄准凉减凑凛几凤凭凯击凿划刘则刚创删别"
    "剂剑剧劝办务励劲劳势勋匀区医华协单卖卫印却厂厅历压厌"
    "厕厘厚原厢厦厨去县参双发变叙叠只叫台叶号叹叽吓吗吧听"
    "启吴呐员呛呜咏咙咸响哑哔唤喷喻尝嘛嘱器园困围固国图圆"
    "圣场坏块坚坛坝坞坟坠垄垒垦垫垮埂埃埋城域培基堂堆堕堡"
    "堪报塑塔涂塞填尘境墙增墨壁压壮声壳处备复够头夸夹夺奋"
    "奖奥妆妇妈妥妨姐姑委姜姨娱娶婆婚婶媒嫩子孙学宁宝实审"
    "宪宫宽宾宿密察对导寿将尔尘尝尧尴就层居屈屉届屋屏展属"
    "岁岗岛岩岭岳岸峡峰崇川州巡帅师帐带帧帮常幅幕币干广庄"
    "庆床序库应底店庙府庞废度座庭康庸廉廊延建开异弃张弥弦"
    "弯弱弹强归当录彦彩彻征径待很律徐徒得徘御循微德忆忧快"
    "怀态怂怄怅怜思怠急总恋恳恶恼悄悦悬悯惊惧惨惩惫惭惯愤"
    "愿懒戏成战户房所扁扇手才扑扒打扔托扛扣执扩扫扬扭扮扯"
    "扰扳扶批找承技抄把抑抓投抗折抚抛抢护报披抬抱抵抹押抽"
    "拂担拆拉拌拍拐拒拓拔拖拘拙招拜拟拥拦拧拨择括拭拯拱拳"
    "拷拼拾拿持挂指按挑挖挚挤挥挪振挺挽捂捅捆捉捍捎捏捐捕"
    "损捡换捣捧据捶捷捻掀掂授掉掌排掖掘掠探接控推掩措掷掸"
    "掺揉描提插揖扬换握揣援搁搅搏搜搞搬搭摄摆摇摊摔摘摧摩"
    "摸撑撒撕撞撤撩撬播撮撰撵撼擂操擎擦攀支收改攻放政故效"
    "敌敏救教敛敞敢散敬数敲整敷文斋斑斗料斜斤斥断斯新方施"
    "旁旅旋族旗无既日旦旧旨早旬旱时旺昂昆昌明昏易昔星映春"
    "昨昭是昼显晃晋晒晓晚晨普景晴晶智暂暑暖暗暮暴旷曲更书"
    "曹曼曾替最月有朋服朗望朝期木未末本术朱朴机朽杀杂权杆"
    "李材村杖杜束杠条来杨杯杰松板极构析枕林果枝枢枪枫枯架"
    "柏某染柔柜柠查柬柱柳柴标栈栋栏树栖样根格栽桃框案桌桐"
    "桑桔档桥桦桩桶梁梅梦梯械梳检棉棋棍棒棕棚森棱棵棵椅植"
    "椎椒椰椭楼概榜榨荣榴榻稿樊槽模横樱橡橱欢欣欧欲欺款歇"
    "歌止正此步武歧歪岁历归死歼残段杀毁母每毒比毕毛毫氏民"
    "气氢氧氮氯水永汁求汇汉汗汝江池污汤汪汰汲汹汽汾沁沈沉"
    "沐沙沟没沫沮河沸油治沼沾沿泄泉泊法泛泡波泣泥注泪泰泳"
    "泵泻泼泽洁洋洗洛洞津洪洲活洼洽派流浅浆浇浊测济浑浓浙"
    "浦浩浪浮浴海浸涂消涉涌涕涛涝涤润涧涨涩涵淋淑淘淡淤净"
    "凌沦淬淮深混淹添清渊渍渐渔渗渠渡渣温港渴游渺湖湘湛湾"
    "湿溃溅溉源溜溢溪溯溶溺满滤滥滨滩滴滚漂漆漏演漠漫漱涨"
    "渐潜潮澎澡泽澳激濒灌火灭灯灰灵灶灸灼灾灿炉炊炎炒炕炫"
    "炭炮炸点炼烂烈烘烤烦烧烫热烹烽焊焕焖焙焚焦焰然煌煎煞"
    "煤照煮熄熊熏熔熟燃爆爪爬爱爵父爷爽片版牌牙牛牡牢牧物"
    "牲牵特牺犀犬犯状犹狂狐狗狠狡独狭狮狱狼猎猛猜猪猫献猴"
    "玄率玉王玛玩玫环现玲玻珊珍珠班球理琉琐琢琳琴琼瑞瑟瑰"
    "瑶璃瓜瓦瓶瓷甘甚甜生用田由甲申电男甸画畅界畏留畜略番"
    "畴畸疆疏疑疗疙疚疟疫疮疯疲疼疾病症痕痛痢痪痰痴痹瘟瘦"
    "瘩瘪瘫瘾癌登白百皂的皆皇皮皱盈益盏盐监盒盔盖盗盘盛盟"
    "目盲直相盼盾省眉看真眠眨眩眶眼着睁睡督睦瞎瞒瞧瞪瞬瞳"
    "瞻矛矢知矩矫短矮石矿码砂砌砍研砖砚破砸硅硝硫硬确硼碑"
    "碎碗碟碧碰碳磁磨磷示礼社祖祝神祥票祭禁祸福禅禾秀私秋"
    "种科秒秘租秤秦秩积称移稀程稍税稚稠稳稿稼稽稻稿穆穴究"
    "穷空穿突窃窄窍窑窗窝窟窥立竖站竞章童竭端竹竿笑笔笛符"
    "笨第笼等筋筐筑筒答策筛筝筷筹签简算管箭箱篇篮篱籍米类"
    "粉粒粗粘粮粹精糊糕糖糟糠系素索紧紫累絮繁纠红纤约级纪"
    "纬纯纱纲纳纵纷纸纹纺纽线练组绅细织终绊绍绎经绑绒结绕"
    "绘给绚络绝绞统绢绣继绩绪续绰绳维绵绷综绿缀缅缆缓缔缕"
    "编缘缚缝缠缩缴缺罐网罗罚罢罩罪置署羊美羞群羹羽翁翅翔"
    "翘翻翼耀老考者而耐耕耗耳耶耻聊聋职联聘聚聪肉肌肋肖肚"
    "肝肠股肢肤肥肩肯育肺肾肿胀胁胃胆背胎胖脉脊脏脑脓脚脱"
    "脸脾腊腐腔腕腥腮腰腹腾腿膏臂臣自臭至致舌舍舒舞舟航舰"
    "舱良色艳艺节芒芝芦芬芭花芳芹芽苇苍苏苑苔苗苛若苦英茂"
    "范茄茅茎茶草荒荣药荷莉莎莫莱莲获莹莽菇菊菌菜菠菩菱菲"
    "萌萎萝萤营萧萨落著葛葡董葬葱葵蒂蒙蒜蒸蓄蓉蓝蓬蔑蔓蔗"
    "蔚蔬蔽蕉蕊蕴蕾薄薪薯藏藤藻蘑虎虑虚虫虹蚊蚕蛇蛋蛙蛮蜂"
    "蜜蜡蝇蝉蝶融螺蟹蠢血行街衡衣补表袋袍袖被袭裁裂装裕裙"
    "裤西要覆见观规视览觉角解言誉警计订认讨让训议讯记讲讳"
    "讶许讹论讼讽设访诀证评诅识诈诉诊词译试诗诚话诞询该详"
    "语误说请诸诺读诽课谁调谅谈谊谋谍谎谐谓谚谜谢谣谦谨谬"
    "谭谱谷豆象豪貌贝贞负贡财责贤败账货质贩贪贫贬购贮贯贱"
    "贴贵贷贸费贺贼贾贿赂赃资赋赌赏赐赔赖赚赛赞赠赢赤赫走"
    "赴赶起趁超趋趟趣足趴距跟跨跪路跳踏踩踢蹲躁身躯躲躺车"
    "轧轨轩转轮软轰轻载轿较辅辆辈辉辑输辖辛辞辩辣辨辫农迅"
    "过迈迎运近返还这进远违连迟追退送逃逆选逊透逐递途通逛"
    "逝速造逢连逮逸逻逼遇遍道遗遭遮避邀迈邓邦邪那邮邻郎郑"
    "部郭都鄙酋配酒酔酱酸酿醉醒采释里重野量金鉴针钉钙钝钞"
    "钟钠钢钥钦钧钩钮钱钳钻铁铃铅铆铜铝铡铣铭铬铲银铸铺链"
    "销锁锅锋错锡锦键锯锰锤锭锦镇镜镐镰长门闪闭问闯闰闲间"
    "闷闸闹闻阀阁阅阉阎阐阔队防阳阴阵阶阻阿附际陆陈降限院"
    "除险陪陵陶陷隅隆随隐隔障难雀雄雅集雇雌雕雨雪雷零雾需"
    "震霍霜霞露霸青静非靠面革鞋鞠音韵页顶项顺须顽顾顿颁颂"
    "预领颇颈颊频颗题颜额颠风飘飞食饥饭饮饰饱饲饵饶饺饼饿"
    "馆首香马驱驳驴驶驻驼驾骂骄骆骇验骑骗骚骤骨高鬼魂魄魅"
    "魔鱼鲁鲜鲤鲸鸟鸡鸣鸭鹅鹤鹰鹿麦麻黄黎黑默鼓鼠鼻齐齿龄"
    "龙龟"
)


def _is_cp932_char(ch: str) -> bool:
    try:
        ch.encode("cp932")
        return True
    except UnicodeEncodeError:
        return False


# cp932 (Shift_JIS) に存在しない純粋な簡体字のみを抽出
SIMPLIFIED_CN_CHARS: frozenset[str] = frozenset(
    ch for ch in _RAW_SIMPLIFIED_CANDIDATES if not _is_cp932_char(ch)
)

# 英語の思考漏れ・独り言パターン（行頭や文章先頭に現れやすいもの）
ENGLISH_LEAK_PATTERNS = [
    re.compile(r"(?i)^\s*(?:the user is asking|the user wants|let me think|okay,\s*let's|first,\s*i need to|wait,\s*i should|thinking process:)"),
    re.compile(r"(?i)</?think>"),
    re.compile(r"(?i)\b(?:the user is asking me to|let's break this down step by step)\b"),
]

# 校閲者モデルが出力してしまいがちなメタ前置き
META_PREFIX_PATTERNS = [
    re.compile(r"^\s*(?:修正後(?:の文章|の回答)?|校正後(?:の文章|の回答)?|以下(?:が|は)(?:修正|校正)後)[：:はを\s]"),
    re.compile(r"^\s*(?:はい、)?(?:承知(?:いた)?しました|了解しました|修正しました|校正しました)[。！!：:\s]"),
    re.compile(r"^\s*【(?:修正後|校正後)】"),
]

# 過剰な迎合・定型持ち上げフレーズ（評価集計用）
SYCOPHANCY_PATTERNS = [
    re.compile(r"素晴らしい(?:質問|視点|アイデア|ご指摘|考え)"),
    re.compile(r"(?:とても|非常に)(?:良い|鋭い|興味深い)(?:質問|視点|ご指摘)"),
    re.compile(r"おっしゃる通り(?:です|で)"),
    re.compile(r"完全に同意(?:します|いたします)"),
]

CODE_BLOCK_RE = re.compile(r"```(?:[^\n]*)\n(.*?)```", re.DOTALL)
MATH_BLOCK_RE = re.compile(r"\$\$.*?\$\$|\$[^$\n]+\$|\\\(.*?\\\)|\\\[.*?\\\]", re.DOTALL)
# 箇条書き番号を除いた、2桁以上の数値・小数・パーセント等の主要数値
SIGNIFICANT_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])(?:\d+\.\d+|\d{2,}(?:,\d{3})*|\d+%)(?![A-Za-z0-9_])")


@dataclass
class FilterThresholds:
    min_chars: int = 20
    min_length_ratio: float = 0.45
    max_length_ratio: float = 1.60
    unchanged_change_ratio: float = 0.015
    max_change_ratio: float = 0.65
    max_unchanged_sft_ratio: float = 0.15


@dataclass
class PairEvaluation:
    item_id: str
    category: str
    status: str  # "accepted", "unchanged", "rejected"
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


def strip_code_blocks(text: str) -> str:
    return CODE_BLOCK_RE.sub("", text)


def extract_code_blocks(text: str) -> list[str]:
    return [m.group(1).strip() for m in CODE_BLOCK_RE.finditer(text)]


def count_simplified_cn(text: str) -> tuple[int, list[str]]:
    prose = strip_code_blocks(text)
    found = [ch for ch in prose if ch in SIMPLIFIED_CN_CHARS]
    return len(found), sorted(set(found))


def has_english_leak(text: str) -> bool:
    return any(p.search(text) for p in ENGLISH_LEAK_PATTERNS)


def has_meta_prefix(text: str) -> bool:
    return any(p.search(text) for p in META_PREFIX_PATTERNS)


def count_sycophancy(text: str) -> int:
    return sum(len(p.findall(text)) for p in SYCOPHANCY_PATTERNS)


def extract_significant_numbers(text: str) -> set[str]:
    prose = strip_code_blocks(text)
    return {m.group(0).replace(",", "") for m in SIGNIFICANT_NUM_RE.finditer(prose)}


def _normalize_code_for_compare(code: str) -> str:
    lines = []
    for line in code.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("//"):
            continue
        lines.append(stripped)
    return "\n".join(lines)


def check_code_preservation(original: str, revised: str) -> tuple[bool, str | None]:
    orig_blocks = extract_code_blocks(original)
    rev_blocks = extract_code_blocks(revised)
    if len(orig_blocks) != len(rev_blocks):
        return False, f"code_block_count_mismatch({len(orig_blocks)}->{len(rev_blocks)})"
    for idx, (ob, rb) in enumerate(zip(orig_blocks, rev_blocks)):
        on = _normalize_code_for_compare(ob)
        rn = _normalize_code_for_compare(rb)
        if not on:
            continue
        ratio = difflib.SequenceMatcher(None, on, rn).ratio()
        if ratio < 0.85:
            return False, f"code_block_{idx}_altered(sim={ratio:.2f})"
    return True, None


def check_math_preservation(original: str, revised: str) -> tuple[bool, str | None]:
    orig_math = [m.group(0) for m in MATH_BLOCK_RE.finditer(strip_code_blocks(original))]
    if not orig_math:
        return True, None
    rev_math = [m.group(0) for m in MATH_BLOCK_RE.finditer(strip_code_blocks(revised))]
    if len(rev_math) < len(orig_math):
        return False, f"math_expression_dropped({len(orig_math)}->{len(rev_math)})"
    return True, None


def evaluate_pair(
    record: dict[str, Any],
    thresholds: FilterThresholds | None = None,
) -> PairEvaluation:
    cfg = thresholds or FilterThresholds()
    item_id = str(record.get("id", "unknown"))
    category = str(record.get("category", "uncategorized"))
    original = str(record.get("original_response", "")).strip()
    revised = str(record.get("revised_response", "")).strip()

    reasons: list[str] = []

    if len(original) < cfg.min_chars:
        reasons.append("original_too_short")
    if len(revised) < cfg.min_chars:
        reasons.append("revised_too_short")

    length_ratio = len(revised) / max(len(original), 1)
    orig_cn_count, orig_cn_chars = count_simplified_cn(original)
    rev_cn_count, rev_cn_chars = count_simplified_cn(revised)
    orig_leak = has_english_leak(original)
    rev_leak = has_english_leak(revised)
    meta_prefix = has_meta_prefix(revised)

    if meta_prefix:
        reasons.append("meta_prefix_in_revised")
    if rev_leak:
        reasons.append("english_leak_remaining")
    if rev_cn_count > 0 and rev_cn_count >= orig_cn_count and category != "langmix_stress":
        reasons.append(f"simplified_cn_remaining({''.join(rev_cn_chars[:5])})")
    elif rev_cn_count > orig_cn_count:
        reasons.append(f"simplified_cn_increased({orig_cn_count}->{rev_cn_count})")

    # 元の回答に思考漏れがあった場合は短縮を許容する
    effective_min_ratio = 0.25 if orig_leak else cfg.min_length_ratio
    if original and revised:
        if length_ratio < effective_min_ratio:
            reasons.append(f"too_short_after_edit(ratio={length_ratio:.2f})")
        elif length_ratio > cfg.max_length_ratio:
            reasons.append(f"too_long_after_edit(ratio={length_ratio:.2f})")

    code_ok, code_reason = check_code_preservation(original, revised)
    if not code_ok and code_reason:
        reasons.append(code_reason)

    math_ok, math_reason = check_math_preservation(original, revised)
    if not math_ok and math_reason:
        reasons.append(math_reason)

    orig_nums = extract_significant_numbers(original)
    rev_nums = extract_significant_numbers(revised)
    missing_nums = sorted(orig_nums - rev_nums)
    if orig_nums and len(missing_nums) / len(orig_nums) > 0.35 and not orig_leak:
        reasons.append(f"numbers_dropped({','.join(missing_nums[:5])})")

    similarity = difflib.SequenceMatcher(None, original, revised).ratio() if (original and revised) else 0.0
    change_ratio = 1.0 - similarity

    # 言語混ざりや思考漏れがあった場合は大幅な書き直しを許容する
    if change_ratio > cfg.max_change_ratio and orig_cn_count == 0 and not orig_leak:
        reasons.append(f"over_edited(change_ratio={change_ratio:.2f})")

    metrics = {
        "orig_chars": len(original),
        "rev_chars": len(revised),
        "length_ratio": round(length_ratio, 3),
        "change_ratio": round(change_ratio, 3),
        "orig_cn_count": orig_cn_count,
        "rev_cn_count": rev_cn_count,
        "orig_english_leak": orig_leak,
        "rev_english_leak": rev_leak,
        "orig_sycophancy": count_sycophancy(original),
        "rev_sycophancy": count_sycophancy(revised),
        "missing_numbers": missing_nums[:10],
    }

    if reasons:
        status = "rejected"
    elif change_ratio < cfg.unchanged_change_ratio:
        status = "unchanged"
    else:
        status = "accepted"

    return PairEvaluation(
        item_id=item_id,
        category=category,
        status=status,
        reasons=reasons,
        metrics=metrics,
    )


def summarize_single_responses(records: list[dict[str, Any]], response_key: str) -> dict[str, Any]:
    """モデル単体の回答群に対する簡易メトリクスを集計する（前後比較評価用）。"""
    total = len(records)
    if total == 0:
        return {
            "count": 0,
            "avg_chars": 0.0,
            "cn_mixed_items": 0,
            "total_cn_chars": 0,
            "english_leak_items": 0,
            "sycophancy_hits": 0,
        }

    total_chars = 0
    cn_mixed_items = 0
    total_cn_chars = 0
    english_leak_items = 0
    sycophancy_hits = 0

    for rec in records:
        text = str(rec.get(response_key, "")).strip()
        total_chars += len(text)
        cn_count, _ = count_simplified_cn(text)
        if cn_count > 0:
            cn_mixed_items += 1
            total_cn_chars += cn_count
        if has_english_leak(text):
            english_leak_items += 1
        sycophancy_hits += count_sycophancy(text)

    return {
        "count": total,
        "avg_chars": round(total_chars / total, 1),
        "cn_mixed_items": cn_mixed_items,
        "total_cn_chars": total_cn_chars,
        "english_leak_items": english_leak_items,
        "sycophancy_hits": sycophancy_hits,
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def save_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def build_datasets(
    pairs_path: Path,
    out_dir: Path,
    thresholds: FilterThresholds | None = None,
    review_sample_size: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    cfg = thresholds or FilterThresholds()
    records = load_jsonl(pairs_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    annotated: list[dict[str, Any]] = []
    accepted: list[dict[str, Any]] = []
    unchanged: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    reason_counter: Counter[str] = Counter()
    category_stats: dict[str, Counter[str]] = {}

    for rec in records:
        ev = evaluate_pair(rec, cfg)
        enriched = dict(rec)
        enriched["filter_status"] = ev.status
        enriched["filter_reasons"] = ev.reasons
        enriched["filter_metrics"] = ev.metrics
        annotated.append(enriched)

        cat_counter = category_stats.setdefault(ev.category, Counter())
        cat_counter[ev.status] += 1

        if ev.status == "accepted":
            accepted.append(enriched)
        elif ev.status == "unchanged":
            unchanged.append(enriched)
        else:
            rejected.append(enriched)
            for reason in ev.reasons:
                reason_counter[reason.split("(")[0]] += 1

    # DPO データは明確な改善差分がある accepted ペアのみを使用
    dpo_records = [
        {
            "id": rec["id"],
            "category": rec.get("category", "uncategorized"),
            "prompt": rec["prompt"],
            "chosen": rec["revised_response"],
            "rejected": rec["original_response"],
        }
        for rec in accepted
    ]

    # SFT データは accepted + 正則化用に一定割合までの unchanged を含める
    rng = random.Random(seed)
    max_unchanged = int(len(accepted) * cfg.max_unchanged_sft_ratio) if accepted else len(unchanged)
    kept_unchanged = rng.sample(unchanged, min(len(unchanged), max_unchanged)) if unchanged else []
    sft_source = accepted + kept_unchanged
    rng.shuffle(sft_source)

    sft_records = [
        {
            "id": rec["id"],
            "category": rec.get("category", "uncategorized"),
            "messages": [
                {"role": "user", "content": rec["prompt"]},
                {"role": "assistant", "content": rec["revised_response"]},
            ],
        }
        for rec in sft_source
    ]

    save_jsonl(out_dir / "filtered_pairs.jsonl", annotated)
    save_jsonl(out_dir / "dpo_train.jsonl", dpo_records)
    save_jsonl(out_dir / "sft_train.jsonl", sft_records)

    orig_summary = summarize_single_responses(records, "original_response")
    rev_summary = summarize_single_responses(records, "revised_response")

    # レポート生成
    report_lines = [
        "# 自動品質検査レポート",
        "",
        "## 全体サマリー",
        "",
        f"- 入力ペア総数: {len(records)}",
        f"- 採用 (accepted / 改善差分あり): {len(accepted)}",
        f"- 無変更 (unchanged / 既に自然): {len(unchanged)} (うち SFT 正則化用に {len(kept_unchanged)} 件採用)",
        f"- 除外 (rejected): {len(rejected)}",
        f"- DPO 学習データ件数: {len(dpo_records)}",
        f"- SFT 学習データ件数: {len(sft_records)}",
        "",
        "## 校正前後の自動指標比較（全件）",
        "",
        "| 指標 | Qwen4 元の回答 | Gemma 4 校正後 |",
        "| --- | ---: | ---: |",
        f"| 平均文字数 | {orig_summary['avg_chars']} | {rev_summary['avg_chars']} |",
        f"| 簡体字混入件数 | {orig_summary['cn_mixed_items']} | {rev_summary['cn_mixed_items']} |",
        f"| 簡体字総文字数 | {orig_summary['total_cn_chars']} | {rev_summary['total_cn_chars']} |",
        f"| 英語思考漏れ件数 | {orig_summary['english_leak_items']} | {rev_summary['english_leak_items']} |",
        f"| 過剰迎合フレーズ検出数 | {orig_summary['sycophancy_hits']} | {rev_summary['sycophancy_hits']} |",
        "",
        "## カテゴリ別内訳",
        "",
        "| カテゴリ | accepted | unchanged | rejected |",
        "| --- | ---: | ---: | ---: |",
    ]
    for cat in sorted(category_stats):
        c = category_stats[cat]
        report_lines.append(f"| {cat} | {c['accepted']} | {c['unchanged']} | {c['rejected']} |")

    if reason_counter:
        report_lines.extend(["", "## 除外理由の内訳", ""])
        for reason, count in reason_counter.most_common():
            report_lines.append(f"- `{reason}`: {count} 件")

    (out_dir / "quality_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    # 人間レビュー用シート生成（accepted からランダム抽出 + rejected から最大 5 件）
    review_accepted = rng.sample(accepted, min(len(accepted), review_sample_size)) if accepted else []
    review_rejected = rejected[:5]
    review_lines = [
        "# 人間レビュー用サンプル比較シート",
        "",
        f"採用サンプル {len(review_accepted)} 件と、除外サンプル {len(review_rejected)} 件を抜き出しています。",
        "",
    ]

    for section_title, items in [("採用サンプル (accepted)", review_accepted), ("除外サンプル (rejected)", review_rejected)]:
        review_lines.extend([f"## {section_title}", ""])
        for rec in items:
            m = rec["filter_metrics"]
            review_lines.extend(
                [
                    f"### {rec['id']} (`{rec.get('category', '')}`)",
                    f"- status: `{rec['filter_status']}` / change_ratio: `{m['change_ratio']}` / reasons: `{rec['filter_reasons']}`",
                    f"- 質問: {rec['prompt']}",
                    "",
                    "**元の回答 (Qwen4):**",
                    "",
                    rec["original_response"],
                    "",
                    "**校正後 (Gemma 4):**",
                    "",
                    rec["revised_response"],
                    "",
                    "---",
                    "",
                ]
            )

    (out_dir / "human_review.md").write_text("\n".join(review_lines), encoding="utf-8")

    return {
        "total": len(records),
        "accepted": len(accepted),
        "unchanged": len(unchanged),
        "rejected": len(rejected),
        "dpo_count": len(dpo_records),
        "sft_count": len(sft_records),
        "orig_summary": orig_summary,
        "rev_summary": rev_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen4/Gemma4 校正ペアの自動品質検査と学習データ生成")
    parser.add_argument("--input", type=Path, required=True, help="校正ペア JSONL のパス")
    parser.add_argument("--out-dir", type=Path, required=True, help="出力ディレクトリ")
    parser.add_argument("--review-samples", type=int, default=20, help="人間レビュー抽出件数")
    parser.add_argument("--seed", type=int, default=42, help="乱数シード")
    args = parser.parse_args()

    summary = build_datasets(
        pairs_path=args.input,
        out_dir=args.out_dir,
        review_sample_size=args.review_samples,
        seed=args.seed,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
