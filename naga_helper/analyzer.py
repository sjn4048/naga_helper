import functools
import itertools
import json
import math
import os
import re
from collections import defaultdict

import demjson3 as demjson
import numpy as np
from bs4 import BeautifulSoup
from mahjong.shanten import Shanten
from mahjong.tile import TilesConverter
import sys
from tqdm import tqdm
import requests


def merge_tenhou_log_to_one(records: list[str], returns_prefix: bool = True) -> str:
    # 使用第一个牌谱的title, name, rule，合并所有牌谱的log
    logs = [json.loads(_r.replace('https://tenhou.net/6/#json=', ''))['log'] for _r in records]  # 获取JSON字符串
    # 解析URL
    first_json_str = records[0].replace('https://tenhou.net/6/#json=', '')

    # 解析JSON字符串
    first_json_data = json.loads(first_json_str)
    # 更新JSON数据
    first_json_data['log'] = sum(logs, [])
    ret = json.dumps(first_json_data, ensure_ascii=False, separators=(',', ':'))
    if returns_prefix:
        return 'https://tenhou.net/6/#json=' + ret
    return ret


_naga_B = {
    "1m": 0,
    "2m": 1,
    "3m": 2,
    "4m": 3,
    "5m": 4,
    "5mr": 4.1,
    "6m": 5,
    "7m": 6,
    "8m": 7,
    "9m": 8,
    "1p": 9,
    "2p": 10,
    "3p": 11,
    "4p": 12,
    "5p": 13,
    "5pr": 13.1,
    "6p": 14,
    "7p": 15,
    "8p": 16,
    "9p": 17,
    "1s": 18,
    "2s": 19,
    "3s": 20,
    "4s": 21,
    "5s": 22,
    "5sr": 22.1,
    "6s": 23,
    "7s": 24,
    "8s": 25,
    "9s": 26,
    "E": 27,
    "S": 28,
    "W": 29,
    "N": 30,
    "P": 31,
    "F": 32,
    "C": 33,
    "?": 34,
    "1z": 27,
    "2z": 28,
    "3z": 29,
    "4z": 30,
    "5z": 31,
    "6z": 32,
    "7z": 33,
}

_naga_B_rev = {v: k for k, v in _naga_B.items()}

# NAGA定义的副露类型
_naga_huro_types = {
    'pass': '0',
    'chi1': '1',  # 吃最小的牌
    'chi2': '2',  # 吃中间的牌
    'chi3': '3',  # 吃最大的牌
    'pon': '4',
    'kan': '5'
}

_naga_replace_d = {
    'E': '1z',
    'S': '2z',
    'W': '3z',
    'N': '4z',
    'P': '5z',
    'F': '6z',
    'C': '7z'
}

_total_hais = [f'{x}s' for x in range(1, 10)] + [f'{x}p' for x in range(1, 10)] + [f'{x}m' for x in range(1, 10)] + [
    f'{x}z' for x in range(1, 8)]


def _to_mortal_text(naga_text: str) -> str:
    naga_text = merge_tenhou_log_to_one(naga_text.strip().split('\n'))

    prevalents = ["東", "南", "西", "北"]
    for p in prevalents:
        naga_text = naga_text.replace(f'場風 {p}(1飜)', '役牌:場風牌(1飜)')
        naga_text = naga_text.replace(f'自風 {p}(1飜)', '役牌:自風牌(1飜)')
    naga_text = naga_text.replace('ダブル立直(2飜)"', '両立直(2飜)')
    naga_text = naga_text.replace('https://tenhou.net/6/#json=', '')  # 去除前缀，只取json
    return naga_text


# NAGA 在 2026-05 把 viewer 切到 SPA + `/reports/<id>.json.gz` 数据流。
# 新接口的 JSON 顶层 key 是 snake_case；原 HTML 内嵌变量是 camelCase。
# 下表是两边的对照。helper 内部统一以 camelCase 处理（与原始 HTML 时代一致），
# 并提供 `naga_data_to_var_dict` 把新版 dict 转成内部 var_dict。
_NAGA_DATA_SNAKE_TO_CAMEL = {
    'pred': 'pred',
    'player_info': 'playerInfo',
    'haihu_id': 'haihuId',
    'naga_version': 'nagaVersion',
    'game_type': 'gameType',
    'naga_types': 'nagaTypes',
    'data_version': 'dataVersion',
    'report_info': 'reportInfo',
    'eval_info': 'evalInfo',
    'naga_type_versions': 'nagaTypeVersions',
    'custom_haihu': 'customHaihu',
}

_NAGA_VAR_WHITELIST = list(_NAGA_DATA_SNAKE_TO_CAMEL.values())


def naga_data_to_var_dict(data: dict) -> dict:
    """把 NAGA 新版 `/reports/<id>.json.gz` 的 snake_case dict 转换为
    helper 内部使用的 camelCase 变量字典。

    未识别的字段会被忽略。

    特别地，``naga_types`` 在新版 JSON 里是 ``{"0": "オメガ", ...}`` (str key，
    JSON 规范决定的)，而旧自包含 HTML 时代是 inline JS 字面量 ``{0: ...}`` (int
    key)。helper 内部多处 (例如 ``max(naga_types.keys()) + 1``) 都依赖 int key，
    所以这里在转换时把 ``naga_types`` 的 key 还原为 int，保持与旧 HTML 入口
    完全一致的下游行为。
    """
    out = {camel: data[snake] for snake, camel in _NAGA_DATA_SNAKE_TO_CAMEL.items() if snake in data}
    naga_types = out.get('nagaTypes')
    if isinstance(naga_types, dict):
        out['nagaTypes'] = _normalize_naga_types_keys(naga_types)
    return out


def _normalize_naga_types_keys(naga_types: dict) -> dict:
    """把 nagaTypes 的 key 统一成 int（兼容来自 JSON 的 str key）。

    - 全数字字符串 / int → int(...)
    - 其他保持原样（防御性，不应该出现）
    """
    fixed = {}
    for k, v in naga_types.items():
        if isinstance(k, int):
            fixed[k] = v
        elif isinstance(k, str) and k.lstrip('-').isdigit():
            fixed[int(k)] = v
        else:
            fixed[k] = v
    return fixed


# ---- 切牌概率格式兼容 ----
#
# NAGA 2026-10 新增的类型（アナンタ、ウロボロス）与旧类型的切牌概率写法不同：
#   - 旧类型：``dahai_pred[i]`` 为 34 维整数（合计约 1e4）；已立直后的摸牌没有切牌选择，
#     写全 0（解析时 ``sum == 0`` 视为“没有切牌预测”）。
#   - 新类型：``dahai_pred[i]`` 为 None，真实数据在 ``dahai_detail[i] = [不立直 37 维, 立直 37 维]``
#     （37 维 = 34 种牌 + 赤 5m/5p/5s）；已立直后的摸牌 ``dahai_pred[i]`` 为 None 且没有 detail。
# 下面把新写法规范成旧写法，解析和 Mortal 合并都只需要处理 34 维 dahai_pred。
_DAHAI_DETAIL_WIDTH = 37
_AKA_TO_NORMAL = ((34, 4), (35, 13), (36, 22))  # 赤5m/5p/5s 的下标 -> 普通 5m/5p/5s 的下标


def _is_prob_list(v, n: int) -> bool:
    """长度为 n、元素都是有限非负数（排除 bool、NaN、inf、负数）的 list。"""
    return (isinstance(v, list) and len(v) == n
            and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                    and math.isfinite(x) and x >= 0 for x in v))


def _dahai_detail_to_pred(detail):
    """把合法的 ``[不立直 37 维, 立直 37 维]`` 合成 34 维切牌总概率；格式不合法时返回 None。"""
    if not (isinstance(detail, list) and len(detail) == 2
            and all(_is_prob_list(r, _DAHAI_DETAIL_WIDTH) for r in detail)):
        return None
    total = [a + b for a, b in zip(detail[0], detail[1])]
    out = total[:34]
    for aka, normal in _AKA_TO_NORMAL:
        out[normal] += total[aka]
    return out


def _normalize_turn_dahai_pred(turn: dict) -> None:
    """就地规范单个局面的 ``dahai_pred``（幂等）。

    只处理两种已确认的新写法，其余一律保持原样（解析时会照常报错，不会被静默当成 0）：
      1. ``dahai_pred[i] is None`` 且 ``dahai_detail[i]`` 是合法 2×37：合成 34 维总概率。
      2. ``dahai_pred[i] is None``、对应 detail 缺失（字段不存在 / 为 None / 合法列表里该槽位为 None），
         且该局面是已立直后的摸牌
         （``info.msg.type == 'tsumo'`` 且 ``info.msg.reached is True``）：写 34 维全 0，
         与旧类型对“没有切牌选择”的表示一致。
    """
    preds = turn.get('dahai_pred')
    if not isinstance(preds, list):
        # 没有 dahai_pred 字段的局面（如对手切牌）本来就不需要切牌预测，不凭空补
        return
    details = turn.get('dahai_detail')
    msg = (turn.get('info') or {}).get('msg') or {}
    riichi_tsumo = msg.get('type') == 'tsumo' and msg.get('reached') is True
    # detail 字段的三种状态：
    #   - 缺失：字段不存在，或值为 None（与不存在等价，按“没有 detail”处理）
    #   - 合法容器：list，且长度与 dahai_pred 一致（每个类型一个槽位）
    #   - 非法容器：其他任何情况（dict、字符串、数字、长度不一致的 list 等），整局面不做任何修改
    if details is not None and not (isinstance(details, list) and len(details) == len(preds)):
        return
    for i, p in enumerate(preds):
        if p is not None:
            continue
        slot = details[i] if details is not None else None
        if slot is not None:
            converted = _dahai_detail_to_pred(slot)
            if converted is not None:
                preds[i] = converted
            # 槽位有值但格式不合法：保持 None，不猜测
        elif riichi_tsumo:
            # detail 字段缺失，或合法容器里对应槽位为 None
            preds[i] = [0] * 34


def _normalize_pred_formats(var_dict: dict) -> None:
    """就地规范 var_dict['pred'] 里所有局面的切牌概率写法（幂等）。"""
    pred = var_dict.get('pred')
    if not isinstance(pred, list):
        return
    for game in pred:
        if not isinstance(game, list):
            continue
        for turn in game:
            if isinstance(turn, dict):
                _normalize_turn_dahai_pred(turn)


def _get_naga_var(text: str) -> dict[str, ...]:
    soup = BeautifulSoup(text, 'html.parser')
    # read variables
    script_tags = soup.find_all('script')
    variables_dict: dict[..., ...] = {}

    for script in script_tags:
        # 使用正则表达式找到所有的变量赋值
        matches = re.finditer(r'const\s+(\w+)\s*=\s*(.*?)\n', script.string if script.string else '')
        for match in list(matches):
            var_name = match.group(1)
            var_value = match.group(2)
            if var_name not in _NAGA_VAR_WHITELIST:
                continue
            try:
                var_value = json.loads(var_value.replace("'", '"'))
            except json.decoder.JSONDecodeError:
                try:
                    var_value = demjson.decode(var_value.replace("'", '"'))
                except demjson.JSONDecodeError:
                    pass
            variables_dict[var_name] = var_value
    return variables_dict


def _write_back_to_naga(var_dict: dict[str, ...], orig_text: str) -> str:
    soup = BeautifulSoup(orig_text, 'html.parser')
    script_tags = soup.find_all('script')

    for script in script_tags:
        if not script.string:
            continue
        script_content = script.string
        ignore_keys = ['playerInfo']  # playerInfo 需要忽略，否则里边有双引号的话会导致parsing出错
        for var_name, var_value in var_dict.items():
            # 将变量值转换为JSON字符串
            # 对nagaTypes特殊处理
            if var_name in ignore_keys:
                continue
            if var_name == 'nagaTypes':
                var_value_str = '{' + ', '.join(
                    f"{int(k)}: '{v}'" for k, v in var_value.items()) + '}'  # 允许整数作为key类型，与原始naga保持一致
            else:
                var_value_str = json.dumps(var_value, ensure_ascii=False, separators=(',', ':'))
            # 使用正则表达式替换变量赋值
            script_content = re.sub(
                rf'(const\s+{var_name}\s*=\s*)(.*?)\n',
                rf'const {var_name} = {var_value_str}\n',
                script_content
            )
        script.string.replace_with(script_content)

    return str(soup)


def _check_if_can_merge(naga_pred: list, mortal_data: dict[str, ...]):
    naga_game_count = len(naga_pred)
    mortal_game_count = len(mortal_data['review']['kyokus'])
    if naga_game_count != mortal_game_count:
        # print(f'Naga game count: {naga_game_count}, Mortal game count: {mortal_game_count}')
        return False
    # print(f'Naga game count: {naga_game_count}, Mortal game count: {mortal_game_count}')
    return True


def _get_riichi_pai(tehai: list[str]) -> list[str]:
    # 计算打哪张牌可以立直
    riichi_candidates = []
    assert len(tehai) % 3 == 2, tehai  # 可能有暗杠
    st = Shanten()

    for t in set(tehai):
        # 遍历每种牌，看看是否去掉之后向听数仍然为0
        tehai_cp = tehai[:]
        tehai_cp.remove(t)

        # mahjong库的七对子shanten计算有问题，体现在它会认为龙七对是合法听牌，需要手动处理
        # 0526: 它也会认为88889这种牌型可以打9立直
        tiles_34 = _naga_tehai_to_tiles(tehai_cp, None)
        regular_st = st.calculate_shanten_for_regular_hand(tiles_34)
        kokushi_st = st.calculate_shanten_for_kokushi_hand(tiles_34)
        chiitoitsu_st = st.calculate_shanten_for_chiitoitsu_hand(tiles_34)
        if chiitoitsu_st == 0:
            # 含有暗刻的13张牌无法视为七对听牌
            if any([x for x in tiles_34 if x == 3]):
                chiitoitsu_st = 1
        new_st = min([regular_st, kokushi_st, chiitoitsu_st])
        if new_st == 0:
            riichi_candidates.append(t)

    return riichi_candidates


_default_model_tag = 'Mortal'


# 每次只允许合并一个 Mortal 解析。m_model 是 NAGA中最终显示的唯一key。如果同一个 m_model 有多个视角，那么他们将被合并为一个。
def merge_mortal_to_naga(naga_text: str, m_text: str, m_model: str = None) -> str:
    """[Legacy] 从 NAGA 自包含 HTML 字符串读入，merge Mortal 后写回 HTML。

    新版 NAGA 的 JSON 数据流推荐使用 `merge_mortal_to_naga_data`。
    """
    try:
        mortal_data = json.loads(m_text)
    except json.decoder.JSONDecodeError:
        print('Cannot load mortal_text')
        return naga_text
    naga_dict = _get_naga_var(naga_text)
    _merge_mortal_into_var_dict(naga_dict, mortal_data, m_model)
    return _write_back_to_naga(naga_dict, naga_text)


def merge_mortal_to_naga_data(naga_data: dict, m_text: str, m_model: str = None) -> dict:
    """从 NAGA 新版 `/reports/<id>.json.gz` 的 snake_case dict 读入，merge Mortal。

    返回 merge 后的 camelCase 变量字典（与 `_get_naga_var` 兼容）。
    若解析 Mortal 失败，则返回原始 var_dict。
    不修改传入的 ``naga_data``（0.3.1 及之前会就地改动其中的 pred 等列表）。
    """
    import copy
    var_dict = naga_data_to_var_dict(copy.deepcopy(naga_data))
    try:
        mortal_data = json.loads(m_text)
    except json.decoder.JSONDecodeError:
        print('Cannot load mortal_text')
        return var_dict
    _merge_mortal_into_var_dict(var_dict, mortal_data, m_model)
    return var_dict


def _merge_mortal_into_var_dict(naga_dict: dict, mortal_data: dict, m_model: str = None) -> None:
    """In-place 把 Mortal 数据 merge 到 naga 的 camelCase 变量字典里。"""
    naga_replace_d_rev = {v: k for k, v in _naga_replace_d.items()}

    # 兜底：来自 JSON 反序列化的 nagaTypes 是 str key，下面 max(...) + 1 会爆
    # `str + int`。新接口在 naga_data_to_var_dict 已经处理过一次，这里再做一次
    # 幂等的 normalize，覆盖直接喂 var_dict 进来的 caller。
    if isinstance(naga_dict.get('nagaTypes'), dict):
        naga_dict['nagaTypes'] = _normalize_naga_types_keys(naga_dict['nagaTypes'])
    # 新类型的切牌概率写法先规范成 34 维，否则下面给每个局面追加 Mortal 位时会照搬 None
    _normalize_pred_formats(naga_dict)

    can_merge = _check_if_can_merge(naga_dict['pred'], mortal_data)

    if not m_model or m_model == _default_model_tag:
        try:
            # 自动检测model tag
            m_model = mortal_data['review']['model_tag']
        except (Exception,):
            m_model = _default_model_tag

    if not can_merge:
        print('Cannot merge mortal and naga. Try anyway')
    # add Mortal to naga player types
    naga_types: dict | None = naga_dict.get('nagaTypes', None)
    if naga_types is None:
        raise NotImplementedError('Does not support oldest naga reports')
    m_model_existed = m_model in naga_types.values()

    if not m_model_existed:
        # m_model 不存在时，才加入 naga_types
        mortal_idx = max(naga_types.keys()) + 1
        naga_types[mortal_idx] = m_model
        naga_dict['nagaTypes'] = naga_types

    naga_prob_sum = 10000
    m_actor_id = mortal_data['player_id']

    def _normalize_to_sum(lst: list[float], sum_v: int, precise: bool = False) -> list[float]:
        if not lst:
            return []

        if sum(lst) == 0:
            return lst

        # 计算放缩因子
        total = sum(lst)
        scale_factor = sum_v / total

        # 初步放缩并取整
        scaled_lst = [int(round(x * scale_factor)) for x in lst]

        if not precise:
            return scaled_lst

        # 计算初步放缩后的和
        current_sum = sum(scaled_lst)

        # 计算误差
        error = sum_v - current_sum

        # 调整误差
        if error != 0:
            # 计算每个元素的误差
            fractional_parts = [(x * scale_factor) - int(x * scale_factor) for x in lst]
            # 按误差的绝对值排序
            sorted_indices = sorted(range(len(lst)), key=lambda _i: fractional_parts[_i], reverse=(error > 0))

            # 调整误差
            for i in sorted_indices:
                if error == 0:
                    break
                adjustment = 1 if error > 0 else -1
                scaled_lst[i] += adjustment
                error -= adjustment

        return scaled_lst

    # add Mortal decisions to each round
    # enumerate games (naga and mortal)
    mgs = iter(mortal_data['review']['kyokus'])

    for game_idx, ng in enumerate(naga_dict['pred']):
        # 双链表结构，外层遍历mortal的切牌（因为更少）；内层遍历naga的切牌，且保持index递增。对照条件为left_hai_num相等
        # m_turns中，具体切牌结构在 'details' (list) 中，每个元素为 {action: {type, actor, pai, tsumogiri}, prob}.
        # n_turns中，具体切牌结构在 dahai_pred 中（可能不存在，不存在则跳过）
        # 如果两者对应上，则将n_turns每个action中的pai与对应prob写入turn['dahai_pred'][mortal_idx]中
        n_turns = ng

        # 寻找对应的Mortal的牌谱；可能有三种情况：完美匹配、Mortal缺失该局、Mortal中存在NAGA没有的对局
        bakaze_base = {
            'E': 0,
            'S': 1,
            'W': 2,
            'N': 3,
        }
        n_kyoku = (bakaze_base[n_turns[0]['info']['msg']['bakaze']] * 4 + n_turns[0]['info']['msg']['kyoku'] - 1,
                   n_turns[0]['info']['msg']['honba'])

        has_mortal_game = False

        while True:
            mg = next(mgs, None)
            if not mg:
                break  # 没有更多Mortal对局了
            m_kyoku = (mg['kyoku'], mg['honba'])
            if m_kyoku == n_kyoku:
                # print(f'Found match game: {m_kyoku}')
                has_mortal_game = True
                break  # 找到了对局

        if has_mortal_game:
            m_turns = mg['entries']

            m_turns_iter = iter(m_turns)
            m_turn = next(m_turns_iter, None)
        else:
            m_turn, m_turns_iter = None, None

        for turn_idx, n_turn in enumerate(n_turns):
            try:
                n_actor_id = n_turn['info']['msg']['actor']
            except (Exception,):
                # 一般是因为start_kyoku等全局事件，此时不做解析、不做修改
                continue

            n_left_hai_num = n_turn['info']['msg']['left_hai_num']
            is_naki_turn = False

            if not m_model_existed:
                # 当前 model 不存在时，做保底的修改。注意要拷贝值而不是引用，否则后面会改挂
                if 'huro' in n_turn:
                    for k in n_turn['huro']:
                        n_turn['huro'][k].append(n_turn['huro'][k][0].copy())
                if 'kan' in n_turn:
                    n_turn['kan'].append(n_turn['kan'][0])
                if 'reach' in n_turn:
                    n_turn['reach'].append(n_turn['reach'][0])
                if 'dahai_pred' in n_turn:
                    n_turn['dahai_pred'].append([0] * 34)
                    n_turn['info']['msg']['pred_dahai'].append(n_turn['info']['msg']['pred_dahai'][0][:])
                else:
                    # 没有dahai_pred直接continue
                    # continue
                    pass
            if not has_mortal_game:
                continue

            while m_turn and m_turn['tiles_left'] > n_turn['info']['msg']['left_hai_num']:
                m_turn = next(m_turns_iter, None)

            if 'huro' in n_turn:
                can_naki_ids = list(n_turn['huro'].keys())  # 副露信息会放在上一个人的切牌后面
                if str(m_actor_id) in can_naki_ids:
                    # 注意这里有一个小区别，如果上家打出的牌被碰走，NAGA仍然会有鸣牌条，但Mortal没有。
                    n_actor_id = m_actor_id  # 此时就需要处理
                    is_naki_turn = True
                    # print(f'{game_idx}-{n_left_hai_num} huro_info: {n_turn["huro"][str(n_actor_id)][0]}')

            if m_turn and m_turn['tiles_left'] == n_left_hai_num and n_actor_id == m_actor_id:
                m_pred = [0] * 34
                if is_naki_turn:
                    huro_info = n_turn['huro'][str(m_actor_id)][-1]
                else:
                    huro_info = {}

                # 下面的解析分为两次遍历；第一次获取是否有加杠/立直等meta信息，第二次真正做数据处理
                max_dahai_prob = 0
                sum_dahai_prob = 0  # 计算所有切牌（非立直、非加杠）概率之和。注意，这里要使用累加切牌概率，而不是1减去立直/加杠的概率，因为有时候Mortal的prob给的过于极端，使1 - riichi_prob_sum - kan_prob_sum之后为0，导致除0异常
                none_prob = -1  # 计算鸣牌巡 pass 的比例
                max_naki_prob = -1  # 计算鸣牌巡非 pass 操作中最高值；用于当有多个操作均高于 pass 时区分高低
                can_dahai = False
                reach_prob = 0  # 立直概率。如果不存在立直选项，则概率为0。只有立直需要特殊处理，暗杠不需要，因为暗杠的代替事件为打牌，但立直的代替事件为宣言+打牌
                for ma in m_turn['details']:
                    at = ma['action']['type']
                    ap = ma['prob']
                    if at == 'reach':
                        reach_prob = ap
                    if at == 'dahai':
                        can_dahai = True
                        sum_dahai_prob += ap
                        max_dahai_prob = max(max_dahai_prob, ap)
                    if at == 'none':
                        none_prob = ap
                    if at in ['chi', 'pon', 'kan', 'ankan']:
                        max_naki_prob = max(max_naki_prob, ap)

                for m_action in m_turn['details']:
                    action = m_action['action']

                    ap = m_action['prob']
                    if action['type'] == 'dahai':
                        m_pred[int(_naga_B[action['pai']])] += math.ceil(
                            ap / sum_dahai_prob * naga_prob_sum * (1 - reach_prob))  # 打牌时要减去立直概率，否则会出现Mortal满条立直，但是加权后打牌条中dama条更高的情况
                    if action['type'] == 'reach':
                        # dama自摸的时候可能没有reach条
                        if 'reach' in n_turn:
                            # 为了让立直条过线，立直概率不需要超过50%，仅需超过所有非立直切牌的max(prob)即可
                            n_turn['reach'][-1] = math.ceil(
                                ap / (max_dahai_prob + ap) * naga_prob_sum)

                    if action['type'] == 'pon':
                        pon_prob = _calc_mortal_naki_prob(ap, max_naki_prob, naga_prob_sum, none_prob)
                        huro_info[_naga_huro_types['pon']] = pon_prob
                        # print(f'pon: {pon_prob}')
                    elif action['type'] == 'none':
                        huro_info[_naga_huro_types['pass']] = math.ceil(ap * naga_prob_sum)
                    elif action['type'] == 'chi':
                        # 需要判定是哪一种吃
                        chi_pai = int(action['pai'][0])
                        consumed_pai = [int(x[0]) for x in action['consumed']]
                        if chi_pai < consumed_pai[0] and chi_pai < consumed_pai[1]:
                            naki_act = 'chi1'
                        elif chi_pai > consumed_pai[0] and chi_pai > consumed_pai[1]:
                            naki_act = 'chi3'
                        else:
                            naki_act = 'chi2'
                        chi_prob = _calc_mortal_naki_prob(ap, max_naki_prob, naga_prob_sum, none_prob)
                        # print(chi_prob)
                        huro_info[_naga_huro_types[naki_act]] = chi_prob
                        # print(f'{naki_act}: {chi_prob}')
                    elif action['type'] in ['kan', 'ankan']:
                        if can_dahai:
                            # 同理，暗杠/加杠概率不需要超过50%，仅需超过所有非加杠切牌的max(prob)即可
                            kan_prob = math.ceil(ap / (max_dahai_prob + ap) * naga_prob_sum * (1 - reach_prob))
                        else:
                            # 大明杠正常处理
                            kan_prob = _calc_mortal_naki_prob(ap, max_naki_prob, naga_prob_sum, none_prob)

                        # 判断是暗杠还是加杠。Mortal格式中action['type']加杠也会填 ankan，因此不能按此判断。
                        is_kakan = False
                        try:
                            fuuros = m_turn['state']['fuuros']
                            for f in fuuros:
                                if m_turn['tile'] in f['consumed']:
                                    is_kakan = True
                                    break
                        except (Exception,):
                            pass

                        if 'kan' in n_turn:
                            n_turn['kan'][-1] = {'0': naga_prob_sum - kan_prob, '2' if is_kakan else '1': kan_prob}
                        huro_info[_naga_huro_types['kan']] = kan_prob
                        # print(f'kan: {kan_prob}')
                if is_naki_turn:
                    # print(f'changed huro_info: {huro_info}')
                    n_turn['huro'][str(m_actor_id)][-1] = huro_info
                    # print(n_turn['huro'])

                # 宣言和立直在Mortal(mjai)是两个事件，NAGA是一个事件，需要把宣言牌的概率加到NAGA上
                player_chosen_riichi = m_turn['actual']['type'] == 'reach'
                if player_chosen_riichi:
                    # Mortal立直概率
                    riichi_candidates = _get_riichi_pai(m_turn['state']['tehai'])
                    # print(f'player chosen riichi: {riichi_candidates} ({game_idx})')
                    for m_action in m_turn['details']:
                        if m_action['action']['type'] == 'reach':
                            m_riichi_prob = m_action['prob']
                            break
                    else:
                        raise ValueError(f'Cannot find reach action from Mortal when player called riichi: {m_turn}')

                    # fix, 20250525: 如果玩家在选择立直之后还有切牌选择，此时一般是暗杠。
                    # 原先写法无论如何都会向后取一个切牌，导致暗杠选择被吞掉。因此必须做精准匹配
                    if len(riichi_candidates) == 0:
                        raise ValueError(f'Cannot find riichi candidate when player called riichi: {m_turn}')
                    elif len(riichi_candidates) == 1:
                        m_pred[int(_naga_B[riichi_candidates[0]])] += naga_prob_sum * m_riichi_prob
                    else:
                        # 有不止一种切法，将立直条赋值给立直巡目
                        should_use_fallback = False
                        try:
                            # 试探性地获取下一个turn，看看是否是立直后的切牌选择
                            # 使用tee创建备份，这样如果试探失败可以回退
                            m_turns_iter, m_turns_iter_backup = itertools.tee(m_turns_iter, 2)
                            riichi_m_turn = next(m_turns_iter)

                            if riichi_m_turn['tiles_left'] != m_turn['tiles_left']:
                                # 确实有下一个切牌，但是并非立直当巡。一般出现在①立直巡首先错判了宣言数量 ②后面还有暗杠巡。是个很稀少的情况
                                # 回退到备份位置，使用兜底逻辑
                                m_turns_iter = m_turns_iter_backup
                                should_use_fallback = True
                            else:
                                # 正常情况，处理立直后的切牌选择
                                for a in riichi_m_turn['details']:
                                    if a['action']['type'] == 'dahai':
                                        m_pred[int(_naga_B[a['action']['pai']])] += int(
                                            a['prob'] * naga_prob_sum * m_riichi_prob)
                        except StopIteration:
                            should_use_fallback = True
                        
                        if should_use_fallback:
                            # 此处是因为riichi_candidate给出了错误的选项。当手里有四张相同牌时，这张牌将不能成为单骑的选项。因此，这张牌实际上才是唯一的切牌候补
                            if len(riichi_candidates) == 3:
                                raise ValueError(f'Cannot find riichi-candidate selection action when player called riichi3: {m_turn}')
                            count_dict = defaultdict(int)
                            tehai = m_turn['state']['tehai']

                            for t in tehai:
                                count_dict[_to_normal_hai(t)] += 1

                            for r in riichi_candidates:
                                if count_dict[_to_normal_hai(r)] == 4:
                                    # True candidate
                                    m_pred[int(_naga_B[r])] += naga_prob_sum * m_riichi_prob
                                    break
                            else:
                                raise ValueError(
                                    f'Cannot find riichi-candidate selection action when player called riichi2: {m_turn}')

                m_pred = _normalize_to_sum(m_pred, naga_prob_sum, precise=False)
                # 将Mortal结果写回NAGA
                if 'dahai_pred' in n_turn:
                    n_turn['dahai_pred'][-1] = m_pred
                    n_turn['info']['msg']['pred_dahai'][-1] = (
                        naga_replace_d_rev.get(_naga_B_rev[np.argmax(m_pred)], _naga_B_rev[np.argmax(m_pred)]))
                try:
                    m_turn = next(m_turns_iter, None)  # 本turn信息使用完毕，跳下一turn
                except StopIteration:
                    pass


def _calc_mortal_naki_prob(ap, max_naki_prob, prob_sum, none_prob):
    assert none_prob >= 0, f'none prob should exist. Got {none_prob}'
    if ap > none_prob and ap != max_naki_prob:
        # 高于None，但是有其他更高的选项。此时按比例折算鸣牌条
        ret = math.ceil((0.5 + (max_naki_prob / (max_naki_prob + none_prob) - 0.5) * ap / max_naki_prob) * prob_sum)
    else:
        ret = math.ceil(ap / (ap + none_prob) * prob_sum)
    return ret


def _naga_tehai_to_tiles(tehai: list[str], nakis: list[str] = None):
    if nakis is None:
        nakis = []
    tehai = tehai.copy()
    for n in nakis:
        try:
            tehai.remove(n)
        except ValueError as ex:
            print(f'[ERROR] {n} not in {tehai}.')
            raise ex

    ms, ps, ss, zs = [], [], [], []
    tehai = sorted([_naga_replace_d.get(x, x) for x in tehai])
    for t in tehai:
        if t[1] == 'm':
            ms.append(t[0])
        if t[1] == 'p':
            ps.append(t[0])
        if t[1] == 's':
            ss.append(t[0])
        if t[1] == 'z':
            zs.append(t[0])
    return TilesConverter.string_to_34_array(man=''.join(ms), pin=''.join(ps), sou=''.join(ss), honors=''.join(zs))


def _calculate_maisuu(tehai: list[str], visible_maisuu: dict[str, int], nakis: list[str] = None) \
        -> tuple[int, list[str]]:
    # 计算进张枚数
    result = 0
    result_hais = []
    assert len(tehai) == 13, tehai
    assert len(_total_hais) == 34, _total_hais
    st = Shanten()
    current_st = st.calculate_shanten(_naga_tehai_to_tiles(tehai, nakis))
    if current_st == 0:
        # 已经听牌的进张枚数是0
        return 0, []
    count_dict = defaultdict(int)
    for t in tehai:
        count_dict[t] += 1
    for x in _total_hais:
        if count_dict[x] == 4:
            continue
        # 枚举可能摸进的所有牌，看是否能推进向听
        new_tehai = tehai.copy()
        new_tehai.append(x)
        new_st = st.calculate_shanten(_naga_tehai_to_tiles(new_tehai, nakis))
        if new_st < current_st:
            result += 4 - visible_maisuu.get(x, 0)
            result_hais.append(x)
    return result, result_hais


def _to_normal_hai(s: str) -> str:
    # 转化成标准的1-9mps1-7z格式，忽略赤宝
    return _naga_replace_d.get(s, s).removesuffix('r')


@functools.lru_cache(maxsize=100, typed=False)
def parse_report(text: str) -> dict:
    """[Legacy] 解析 NAGA 自包含 HTML，返回每个玩家的统计指标。

    新版 NAGA 的 JSON 数据流推荐使用 `parse_report_from_data`。
    """
    return _parse_report_from_var_dict(_get_naga_var(text))


def parse_report_from_data(data: dict) -> dict:
    """解析 NAGA 新版 `/reports/<id>.json.gz` 的 snake_case dict，返回每个玩家的统计指标。"""
    return _parse_report_from_var_dict(naga_data_to_var_dict(data))


def _naga_tile_index(tile: str) -> int:
    if tile in _naga_B:
        # 5mr/5pr/5sr have float ordering keys in _naga_B but share the
        # normal five's 34-dimensional probability index.
        return int(_naga_B[tile])
    raise ValueError('Invalid NAGA tile')


def _naga_best_special_action(turn: dict, model_idx: int) -> tuple[str, float | None]:
    """Return the official first candidate among discard/reach and special actions."""
    msg = turn['info']['msg']
    candidates = []
    hora = turn.get('hora') or {}
    win = slot_model(hora.get(str(msg.get('actor')), hora.get(msg.get('actor'))), model_idx)
    if win is not None:
        candidates.append(('hora', _naga_probability(win)))
    kyushu = slot_model(turn.get('kyushu'), model_idx)
    if kyushu is not None:
        candidates.append(('kyushu', _naga_probability(kyushu)))
    for action in ('ankan_pai', 'kakan_pai'):
        choices = slot_model(turn.get(action), model_idx)
        if isinstance(choices, dict):
            for value in choices.values():
                candidates.append((action, _naga_probability(value)))

    recommended = msg.get('pred_dahai')
    recommended = slot_model(recommended, model_idx)
    detail = slot_model(turn.get('dahai_detail'), model_idx)
    discard_probability = None
    if recommended is not None and recommended not in ('?', None):
        if detail is not None:
            tile_idx = {'5mr': 34, '5pr': 35, '5sr': 36}.get(
                recommended, _naga_tile_index(recommended))
            discard_probability = max(
                _naga_probability(detail[0][tile_idx]),
                _naga_probability(detail[1][tile_idx]),
            )
        else:
            special_sum = sum(value for _, value in candidates if value is not None)
            discard_probability = max(0.0, 1.0 - special_sum)
            # Official legacy reports use reach as an additional special action.
            reach = slot_model(turn.get('reach'), model_idx)
            if reach is not None:
                candidates.append(('reach', _naga_probability(reach)))
    if discard_probability is not None:
        candidates.append(('dahai', discard_probability))
    if not candidates:
        return 'dahai', None
    # JS reduce keeps the first item on ties. Hora/kyushu/kan precede discard;
    # for the two discard rows, reach wins an equal comparison only when its row
    # is strictly greater in the dedicated detail calculation below.
    best_action, best_value = candidates[0]
    for action, value in candidates[1:]:
        if value > best_value:
            best_action, best_value = action, value
    if detail is not None and recommended is not None and recommended not in ('?', None):
        tile_idx = {'5mr': 34, '5pr': 35, '5sr': 36}.get(
            recommended, _naga_tile_index(recommended))
        if _naga_probability(detail[1][tile_idx]) > _naga_probability(detail[0][tile_idx]):
            if best_action == 'dahai':
                best_action = 'reach'
    return best_action, best_value


def slot_model(values, model_idx: int):
    if values is None:
        return None
    if not isinstance(values, list):
        raise ValueError('Invalid NAGA model array')
    return values[model_idx] if model_idx < len(values) else None


def _naga_probability(value) -> float:
    if (not isinstance(value, (int, float)) or isinstance(value, bool)
            or not math.isfinite(value) or value < 0):
        raise ValueError('Invalid NAGA probability')
    return value / 10000


def _naga_similarity_stats(pred: list, naga_types: dict) -> dict:
    """Official raw similarity, accuracy denominator and legacy bad-rate base.

    The report's recommended discard is authoritative, not argmax after folding
    red fives. New models exclude turns whose first candidate is win/kyushu/kan
    from both accuracy and similarity. Missing model recommendations do not
    create synthetic predictions.
    """
    models = list(naga_types)
    counts = [0] * 4
    covered = [{i: False for i in models} for _ in range(4)]
    losses = [{i: 0.0 for i in models} for _ in range(4)]
    mismatch = [{i: 0 for i in models} for _ in range(4)]
    bad = [{i: 0 for i in models} for _ in range(4)]
    adjusted_losses = [{i: 0.0 for i in models} for _ in range(4)]
    new_types = {
        i: any(slot_model(turn.get('dahai_detail'), i) is not None
               for game in pred for turn in game)
        for i in models
    }
    for game in pred:
        for turn in game:
            msg = turn['info']['msg']
            real = msg.get('real_dahai')
            if (msg['type'] not in ('tsumo', 'chi', 'pon') or not real
                    or real == '?' or msg.get('reached')):
                continue
            seat = msg['actor']
            if real not in _naga_B or type(seat) is not int or seat not in range(4):
                raise ValueError('Invalid NAGA similarity discard or seat')
            real_idx = _naga_tile_index(real)
            counts[seat] += 1
            for i in models:
                adj_container = turn.get('dahai_adj')
                recommended = slot_model(msg.get('pred_dahai'), i)
                if recommended is None:
                    raw = slot_model(turn.get('dahai_pred'), i)
                    if ((any(raw) if isinstance(raw, list) else False)
                            or slot_model(turn.get('dahai_detail'), i) is not None):
                        raise ValueError('Missing NAGA recommended discard')
                    continue
                if recommended not in _naga_B or recommended == '?':
                    raise ValueError('Invalid NAGA recommended discard')
                if new_types[i]:
                    action, _ = _naga_best_special_action(turn, i)
                    if action not in ('dahai', 'reach'):
                        continue
                detail = slot_model(turn.get('dahai_detail'), i)
                raw = slot_model(turn.get('dahai_pred'), i)
                # Current reports keep raw probabilities in dahai_pred and the
                # two-row detail for the legacy/reach view. Do not reconstruct
                # raw from detail: that changes the official raw NAGA degree.
                if adj_container is not None and (raw is None or (detail is not None and not any(raw))):
                    # For loss-enabled types Qe.dahai reads evalDahai.raw;
                    # new models carry that raw array in dahai_adj.
                    if True:
                        values = [0] * 34
                        adj_rows_for_raw = slot_model(adj_container, i)
                        if isinstance(adj_rows_for_raw, list):
                            for row in adj_rows_for_raw[:2]:
                                if not isinstance(row, list):
                                    continue
                                for idx in range(min(37, len(row))):
                                    value = row[idx]
                                    if value is None:
                                        continue
                                    target = {34: 4, 35: 13, 36: 22}.get(idx, idx)
                                    if target < 34:
                                        values[target] += value
                elif detail is not None:
                    # Legacy reports retain the original detail reconstruction.
                    if not isinstance(turn.get('dahai_pred'), list):
                        raise ValueError('Missing NAGA similarity discard array')
                    values = _dahai_detail_to_pred(detail)
                    if values is None:
                        raise ValueError('Invalid NAGA similarity discard detail')
                elif raw is None:
                    values = [0] * 34
                elif _is_prob_list(raw, 34):
                    values = raw
                else:
                    raise ValueError('Invalid NAGA similarity discard probabilities')
                predicted_idx = _naga_tile_index(recommended)
                p_raw_real = values[real_idx] / 10000
                p_raw_pred = values[predicted_idx] / 10000
                p_real, p_pred = p_raw_real, p_raw_pred
                covered[seat][i] |= any(values)

                adj_rows = slot_model(adj_container, i) if adj_container is not None else None
                if isinstance(adj_rows, list):
                    adj_values = []
                    for tile_idx in (real_idx, predicted_idx):
                        total = 0.0
                        found = False
                        for row in adj_rows[:2]:
                            if not isinstance(row, list):
                                continue
                            indices = {4: (4, 34), 13: (13, 35), 22: (22, 36)}.get(
                                tile_idx, (tile_idx,))
                            for idx in indices:
                                if idx < len(row) and row[idx] is not None:
                                    total += _naga_probability(row[idx])
                                    found = True
                        adj_values.append(total if found else None)
                    if adj_values[0] is not None and adj_values[1] is not None:
                        p_real, p_pred = adj_values
                        adjusted_losses[seat][i] += abs(p_real - p_pred)
                    else:
                        # A missing adjusted recommendation is not a zero-loss
                        # mismatch: official skips this turn's loss difference.
                        pass
                else:
                    # No adjusted view for this model/turn: use raw loss.
                    adjusted_losses[seat][i] += abs(p_raw_real - p_raw_pred)
                if real_idx != predicted_idx:
                    losses[seat][i] += abs(p_raw_real - p_raw_pred)
                    mismatch[seat][i] += 1
                    if p_raw_real < 0.05:
                        bad[seat][i] += 1
    rates = [{i: (counts[s] - losses[s][i]) / counts[s] * 100
              if counts[s] and covered[s][i] else 0.0 for i in models}
             for s in range(4)]
    adjusted_rates = [{i: (counts[s] - adjusted_losses[s][i]) / counts[s] * 100
                       if counts[s] and covered[s][i] else 0.0 for i in models}
                      for s in range(4)]
    return {
        'counts': counts,
        'losses': losses,
        'rates': rates,
        'adjusted_losses': adjusted_losses,
        'adjusted_rates': adjusted_rates,
        'mismatch': mismatch,
        'bad': bad,
        'new_types': new_types,
    }


# ---- 損失ベース eval 指标（官方 1.3.29 Qe.diffBuild/evalDecision/evalSummary）----
#
# 原始字段全部是 1e4 定点：
#   eval_real[i] / own_eval[i] / huro_eval[seat][i][action] =
#       [adj, ge_top, conf, loss]（新报告可能带第 5 个 bool flag）
#   dahai_adj / dahai_ge_top / dahai_bad_conf / dahai_loss[i][row][tile]
# 官方 fe 模块把它们除以 1e4 后再使用。


def _naga_eval_type_config(eval_info, model_idx: int) -> dict:
    """官方 fe.LG：按类型取 rule/bad_rule/share/pt_mult，并保留“未配置”状态。

    ``enabled`` 对应 fe.o / byAdj：只有 ``rule == "loss11"``，或未写 rule 且
    ``bad_rule.loss_ge``、``bad_rule.conf_ge`` 都是有限数时，才是损失模型。
    旧模型没有这两个阈值，不能臆造 0.6/0.95（尤其不能套到新 loss11 上）。
    """
    info = eval_info if isinstance(eval_info, dict) else {}
    types = info.get('types')
    type_cfg = {}
    if isinstance(types, dict):
        type_cfg = types.get(model_idx)
        if type_cfg is None:
            type_cfg = types.get(str(model_idx))
        if not isinstance(type_cfg, dict):
            type_cfg = {}
    bad_rule = info.get('bad_rule') if isinstance(info.get('bad_rule'), dict) else {}
    type_bad = type_cfg.get('bad_rule') if isinstance(type_cfg.get('bad_rule'), dict) else {}

    def number(value):
        # JS Number.isFinite：bool/null/字符串都不算有限数。
        return (value if isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(value) else None)

    # 官方 fe.LG 的阈值原样使用，不除 1e4：eval record 在 fe.u 里 /1e4，
    # 因此实际报告下发的是 0.6 / 0.95 这类 0..1 阈值。
    loss_ge = number(type_bad.get('loss_ge'))
    conf_ge = number(type_bad.get('conf_ge'))
    if loss_ge is None:
        loss_ge = number(bad_rule.get('loss_ge'))
    if conf_ge is None:
        conf_ge = number(bad_rule.get('conf_ge'))
    rule = type_cfg.get('rule')
    enabled = rule == 'loss11' or (rule is None and loss_ge is not None and conf_ge is not None)
    share = type_cfg.get('share')
    # byFlag：loss11 且 share 缺省 / policy；显式其他 kind 时官方用 adj < adj_lt。
    by_flag = enabled and (share is None or (isinstance(share, dict) and share.get('kind') == 'policy'))
    adj_lt = number(type_bad.get('adj_lt'))
    if adj_lt is None:
        adj_lt = number(bad_rule.get('adj_lt'))
    if adj_lt is None:
        adj_lt = 0.05
    conf_gt = number(bad_rule.get('conf_gt'))
    if conf_gt is None:
        conf_gt = 0.5
    pt_mult = number(type_cfg.get('pt_mult'))
    if pt_mult is None:
        pt_mult = 30.0
    return {
        'enabled': enabled,
        'loss_ge': loss_ge,
        'conf_ge': conf_ge,
        'conf_gt': conf_gt,
        'by_flag': by_flag,
        'adj_lt': adj_lt,
        'pt_mult': pt_mult,
        'scope': type_cfg.get('scope'),
        'raw': type_cfg,
    }


def _naga_eval_record(value) -> dict | None:
    """fe.u 的 n()：[adj, geTop, conf, loss] -> 0..1 dict；null 表示无此判断。"""
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) < 4:
        raise ValueError('Invalid NAGA eval record')
    scaled = []
    for item in value[:4]:
        if (not isinstance(item, (int, float)) or isinstance(item, bool)
                or not math.isfinite(item) or item < 0):
            raise ValueError('Invalid NAGA eval value')
        scaled.append(item / 10000)
    flag = bool(value[4]) if len(value) > 4 and value[4] is not None else None
    return {
        'adj': scaled[0],
        'ge_top': scaled[1],
        'conf': scaled[2],
        'loss': scaled[3],
        'flag': flag,
    }


def _naga_eval_is_same(record: dict) -> bool:
    """第一候选 geTop>=.99995 且 conf==0（官方 evalDecision 的 h）。"""
    return record['ge_top'] >= 0.99995 and record['conf'] == 0


def _naga_eval_is_bad(cfg: dict, record: dict, adj_max: float = 0.0) -> bool:
    """fe.QK：显式 flag 优先；否则 byFlag 用 loss/conf 阈值，byAdj 用 adj 阈值。

    调用方必须先处理 same（官方在 same 时仍计数，但强制 conf/loss=0；bad 判定
    使用原始 record，因此这里也保留原始值，由汇总阶段清零）。
    """
    if record.get('flag') is not None:
        return bool(record['flag'])
    if cfg['by_flag']:
        loss_ge = cfg['loss_ge']
        conf_ge = cfg['conf_ge']
        if loss_ge is None or conf_ge is None:
            # loss11 但阈值未随报告下发：官方 JS 会退化为 Infinity（永不命中），
            # 这里同样不能拿 0.6/0.95 顶替。
            return False
        return record['loss'] >= loss_ge and record['conf'] >= conf_ge
    if cfg['enabled'] and not cfg['by_flag']:
        # byAdj：a.adj < adjLt（adj 是该行动校正后的推荐度，不是与最佳的差）。
        return record['adj'] < cfg['adj_lt']
    if cfg['enabled']:
        return False
    return record['conf'] > cfg['conf_gt']


def _naga_eval_next_non_dora(game: list, idx: int):
    """Qe.Ge：从 idx+1 起跳过 reach_accepted/dora，返回第一个后续 turn。"""
    for turn in game[idx + 1:]:
        msg = turn.get('info', {}).get('msg') or {}
        if msg.get('type') not in ('reach_accepted', 'dora'):
            return turn
    return None


def _naga_eval_huro_probabilities(turn: dict, seat: int, model_idx: int) -> dict:
    """fe.Oi 视图下某家对模型的鸣牌/和了概率（/1e4），用于 Xe 特殊排除。"""
    huro = turn.get('huro') or {}
    row = huro.get(str(seat), huro.get(seat))
    out = {}
    if isinstance(row, list) and model_idx < len(row) and isinstance(row[model_idx], dict):
        for action, value in row[model_idx].items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                out[int(action)] = value / 10000
    hora = turn.get('hora') or {}
    win_row = hora.get(str(seat), hora.get(seat))
    if isinstance(win_row, list) and model_idx < len(win_row):
        value = win_row[model_idx]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            out[6] = value / 10000
    return out


def _naga_eval_react_excluded(game: list, idx: int, actor: int,
                              end_msgs: list, model_idx: int) -> bool:
    """Qe.Xe：在“他家打牌后”的反应判断里排除特殊防守/鸣牌情形。

    仅当当前 turn 是 dahai、下一有效 turn 是 actor 的 pon/daiminkan，且该模型
    对这次鸣牌存在 1/2/3 类概率时排除；若后面没有有效 turn，则只在“actor 未和了
    而别人家和了”时排除。官方用这一规则避免把打牌后的鸣牌/防守判断重复计入。
    """
    turn = game[idx]
    msg = turn.get('info', {}).get('msg') or {}
    if msg.get('type') != 'dahai':
        return False
    nxt = _naga_eval_next_non_dora(game, idx)
    if nxt is None:
        horas = [m for m in (end_msgs or []) if isinstance(m, dict) and m.get('type') == 'hora']
        if horas:
            return (any(m.get('actor') != actor for m in horas)
                    and not any(m.get('actor') == actor for m in horas))
        return False
    nxt_msg = nxt.get('info', {}).get('msg') or {}
    # 官方 Xe: `!(o.actor===i || !["pon","daiminkan"].includes(o.type))` 才继续，
    # 即下一动作必须是**别家**（actor != reactor）的 pon/daiminkan：reactor
    # 自己没有鸣这次时，其对该打牌的“见送り”判断要排除。
    if nxt_msg.get('actor') == actor or nxt_msg.get('type') not in ('pon', 'daiminkan'):
        return False
    probs = _naga_eval_huro_probabilities(turn, actor, model_idx)
    return any(action in probs for action in (1, 2, 3))


def _naga_eval_dahai_record(turn: dict, model_idx: int, tile) -> dict | None:
    """从 dahai_adj/ge_top/bad_conf/loss/flag 取实际切牌的 eval 记录。

    原始形状（fe.u）：``field[model][row][tile]``，row 0 = 通常打牌、
    row 1 = 立直打牌；tile 用 34 下标，赤 5m/5p/5s 分别用 34/35/36。
    同一牌在两行都可能有值。实际动作是立直声明（``msg.type == 'reach'``）时
    取 row 1，否则取 row 0；对应行缺失时不跨 row 猜测。
    """
    if tile is None or tile == '?':
        return None
    if tile not in _naga_B:
        raise ValueError('Invalid NAGA eval discard')
    normal_idx = int(_naga_B[tile])
    detail_idx = {'5mr': 34, '5pr': 35, '5sr': 36}.get(tile, normal_idx)
    msg = (turn.get('info') or {}).get('msg') or {}
    row = 1 if msg.get('type') == 'reach' else 0

    def row_value(container):
        if not isinstance(container, list) or model_idx >= len(container):
            return None
        model_rows = container[model_idx]
        if not isinstance(model_rows, list) or row >= len(model_rows):
            return None
        values = model_rows[row]
        if not isinstance(values, list) or detail_idx >= len(values):
            return None
        return values[detail_idx]

    def pick(container):
        value = row_value(container)
        if value is None:
            return None
        if (not isinstance(value, (int, float)) or isinstance(value, bool)
                or not math.isfinite(value) or value < 0):
            raise ValueError('Invalid NAGA dahai eval value')
        return value / 10000

    adj = pick(turn.get('dahai_adj'))
    if adj is None:
        return None
    flag = row_value(turn.get('dahai_flag'))
    return {
        'adj': adj,
        # fe.u's dahai conversion initializes a missing ge array to zero.
        # New loss-only reports omit dahai_ge_top; null tiles also map to 0.
        'ge_top': pick(turn.get('dahai_ge_top')) or 0.0,
        'conf': pick(turn.get('dahai_bad_conf')) or 0.0,
        'loss': pick(turn.get('dahai_loss')),
        'flag': flag if isinstance(flag, bool) else None,
    }


def _naga_eval_stats(pred: list, naga_types: dict, eval_info=None,
                     report_info=None, player_names=None) -> dict:
    """计算官方 loss 口径的评估统计（独立于现有 accuracy/rate/bad_rate）。

    参数
    ----
    pred : list[list[dict]]
        原始（未规范化也可）``report['pred']``，保留 eval_* 字段。
    naga_types : dict
        model idx -> 类型名；str/int key 均可。
    eval_info : dict | None
        新版 ``report['eval_info']``，提供 ``types[i].bad_rule/pt_mult/scope``
        以及顶层 ``bad_rule``。没有它时只对显式 ``rule == "loss11"`` 的类型
        启用 loss 判定；其余类型返回 ``available=False``，绝不臆造阈值。
    report_info : dict | None
        ``report['report_info']``。官方 1.3.29 的 pt 倍率完全由
        ``eval_info.types[i].pt_mult``（缺省 30）决定；report_info 仅用于
        调用方核对段位 pt 配置，本函数不据此改倍率。
    player_names : list[str] | None
        若给出，额外按玩家名返回与 parse_report 相同的 key 结构。

    返回
    ----
    ``{seat: {model_idx: {...}}}``；每个模型条目：

    - ``available``: 该类型是否存在 eval 数据（不代表已启用 loss 阈值）。
    - ``enabled``: 是否满足官方 fe.o（loss11 或下发了 loss_ge/conf_ge）。
      False 时 ``loss_bad_count/rate`` 走 conf_gt（默认 .5）的旧 rec 口径，
      调用方不应把它当成官方“損失悪手”。
    - ``loss_bad_rate``: 0..1（官方 lossBadRate / 100），无判断时 None。
    - ``mean_bad_conf``: 0..1，same 记 0；无判断时 None。
    - ``total_loss_pt``: sum(max(0, loss)) * pt_mult；无判断时 None。
    - ``mean_loss_pt``: total_loss_pt / eval_count；无判断时 None。
    - ``eval_count``: own + react 判断数（分母）；不可用时为 0。
    - ``loss_bad_count``: 命中 bad_rule 的判断数（核对用）。
    - ``own_count`` / ``react_count`` / ``same_count`` / ``pt_mult`` / ``scope``。
    - ``dahai_only``: 仅自己打牌且有 ``dahai_*`` 记录的子集，始终可核对。
    - ``dahai_only.loss_bad_rate/mean_bad_conf/total_loss_pt/mean_loss_pt/eval_count``。

    旧报告没有任何 eval 字段时：所有数值为 None、``available=False``，而不是 0。

    已知边界：react 排除已实现 Qe.Xe（dahai 后 pon/daiminkan 且模型 huro
    1/2/3 概率存在，以及终局无后续动作的和了判断）。但 Xe 依赖的 ``huro`` /
    ``hora`` 必须是**未过 fe.u 校正**的原始 1e4 概率；本函数直接读原始报告，
    因此与官方 ``Je(... eval_info)`` 校正后再判断可能有边界差异。缺少这些结构
    时无法证明“不应排除”，此时全判断分母可能偏大；``dahai_only`` 不受影响。
    """
    models = []
    for key in naga_types:
        try:
            models.append(int(key))
        except (TypeError, ValueError):
            continue
    configs = {i: _naga_eval_type_config(eval_info, i) for i in models}
    stats = {}
    for seat in range(4):
        stats[seat] = {}
        for model_idx in models:
            cfg = configs[model_idx]
            stats[seat][model_idx] = {
                'available': False,
                'loss_bad_rate': None,
                'mean_bad_conf': None,
                'total_loss_pt': None,
                'mean_loss_pt': None,
                'eval_count': 0,
                'loss_bad_count': 0,
                'own_count': 0,
                'react_count': 0,
                'same_count': 0,
                'pt_mult': cfg['pt_mult'],
                'scope': cfg['scope'],
                'dahai_only': {
                    'loss_bad_rate': None,
                    'mean_bad_conf': None,
                    'total_loss_pt': None,
                    'mean_loss_pt': None,
                    'eval_count': 0,
                    'loss_bad_count': 0,
                },
                '_sum_conf': 0.0,
                '_sum_loss': 0.0,
                '_dahai_sum_conf': 0.0,
                '_dahai_sum_loss': 0.0,
            }

    any_eval_field = False
    for game in pred or []:
        if not isinstance(game, list):
            continue
        end_msgs = []
        if game:
            end_msgs = ((game[0].get('info') or {}).get('msg') or {}).get('end_msgs') or []
        for idx, turn in enumerate(game):
            if not isinstance(turn, dict):
                continue
            msg = (turn.get('info') or {}).get('msg') or {}
            msg_type = msg.get('type')
            actor = msg.get('actor')
            if type(actor) is not int or actor not in range(4):
                actor = None

            # ---- own：tsumo/chi/pon，未立直，evalReal[model] ----
            if (msg_type in ('tsumo', 'chi', 'pon') and actor is not None
                    and not msg.get('reached')):
                real_rows = turn.get('eval_real')
                if isinstance(real_rows, list):
                    any_eval_field = True
                    for model_idx in models:
                        if model_idx >= len(real_rows) or real_rows[model_idx] is None:
                            continue
                        record = _naga_eval_record(real_rows[model_idx])
                        if record is None:
                            continue
                        cfg = configs[model_idx]
                        entry = stats[actor][model_idx]
                        same = _naga_eval_is_same(record)
                        bad = False if same and cfg['enabled'] else _naga_eval_is_bad(cfg, record)
                        entry['available'] = True
                        entry['own_count'] += 1
                        entry['eval_count'] += 1
                        entry['same_count'] += int(same)
                        entry['loss_bad_count'] += int(bad)
                        entry['_sum_conf'] += 0.0 if same else record['conf']
                        loss = 0.0 if same else max(0.0, record['loss'])
                        entry['_sum_loss'] += loss

            # ---- react：dahai/kakan 后他家的 evalHuroReal[seat][model] ----
            if msg_type in ('dahai', 'kakan'):
                huro_real = turn.get('huro_real')
                if isinstance(huro_real, dict):
                    any_eval_field = True
                    for seat_key, rows in huro_real.items():
                        try:
                            react_seat = int(seat_key)
                        except (TypeError, ValueError):
                            continue
                        if react_seat not in range(4) or not isinstance(rows, list):
                            continue
                        for model_idx in models:
                            if model_idx >= len(rows) or rows[model_idx] is None:
                                continue
                            record = _naga_eval_record(rows[model_idx])
                            if record is None:
                                continue
                            entry = stats[react_seat][model_idx]
                            if _naga_eval_react_excluded(game, idx, react_seat,
                                                         end_msgs, model_idx):
                                continue
                            cfg = configs[model_idx]
                            same = _naga_eval_is_same(record)
                            bad = False if same and cfg['enabled'] else _naga_eval_is_bad(cfg, record)
                            entry['available'] = True
                            entry['react_count'] += 1
                            entry['eval_count'] += 1
                            entry['same_count'] += int(same)
                            entry['loss_bad_count'] += int(bad)
                            entry['_sum_conf'] += 0.0 if same else record['conf']
                            loss = 0.0 if same else max(0.0, record['loss'])
                            entry['_sum_loss'] += loss

            # ---- dahai-only 子集：实际切牌的 dahai_* 记录 ----
            # 官方 dahai() 处理 tsumo/chi/pon 的打牌，以及 reach 声明 turn
            # （其 real_dahai 是立直切牌，eval 行 1）。
            if (actor is not None and msg_type in ('tsumo', 'chi', 'pon', 'reach')
                    and not msg.get('reached') and msg.get('real_dahai')
                    and msg.get('real_dahai') != '?'):
                for model_idx in models:
                    record = _naga_eval_dahai_record(turn, model_idx, msg['real_dahai'])
                    if record is None:
                        continue
                    entry = stats[actor][model_idx]
                    same = _naga_eval_is_same(record)
                    cfg = configs[model_idx]
                    bad = False if same and cfg['enabled'] else _naga_eval_is_bad(cfg, record)
                    entry['dahai_only']['eval_count'] += 1
                    entry['dahai_only']['loss_bad_count'] += int(bad)
                    entry['_dahai_sum_conf'] += 0.0 if same else record['conf']
                    entry['_dahai_sum_loss'] += 0.0 if same else max(0.0, record['loss'])

    for seat in range(4):
        for model_idx in models:
            entry = stats[seat][model_idx]
            # 只有启用 loss 规则的类型才输出“损失恶手”；但 eval 计数和 loss/conf
            # 对旧模型仍有核对价值，故 available 只表示有数据，enabled 另行记录。
            entry['enabled'] = configs[model_idx]['enabled']
            count = entry['eval_count']
            if count:
                entry['loss_bad_rate'] = entry['loss_bad_count'] / count
                entry['mean_bad_conf'] = entry['_sum_conf'] / count
                entry['total_loss_pt'] = entry['_sum_loss'] * entry['pt_mult']
                entry['mean_loss_pt'] = entry['_sum_loss'] / count * entry['pt_mult']
            dc = entry['dahai_only']
            dc_count = dc['eval_count']
            if dc_count:
                dc['loss_bad_rate'] = dc['loss_bad_count'] / dc_count
                dc['mean_bad_conf'] = entry['_dahai_sum_conf'] / dc_count
                dc['total_loss_pt'] = entry['_dahai_sum_loss'] * entry['pt_mult']
                dc['mean_loss_pt'] = entry['_dahai_sum_loss'] / dc_count * entry['pt_mult']
            entry.pop('_sum_conf', None)
            entry.pop('_sum_loss', None)
            entry.pop('_dahai_sum_conf', None)
            entry.pop('_dahai_sum_loss', None)
            if not any_eval_field and entry['eval_count'] == 0:
                entry['available'] = False

    if player_names:
        named = {}
        for seat, name in enumerate(player_names[:4]):
            if name not in named:
                named[name] = {}
            for model_idx, entry in stats[seat].items():
                type_name = naga_types.get(model_idx, naga_types.get(str(model_idx), model_idx))
                named[name][type_name] = entry
        return {'by_seat': stats, 'by_player': named}
    return stats


def _parse_report_from_var_dict(variables_dict: dict) -> dict:
    """parse_report 的实际实现：在 camelCase 变量字典上跑统计。

    注意：本函数会就地修改 `variables_dict` 内部的 list/dict（动态维护手牌、副露
    等状态），所以调用前必须确保不会和别人共享底层结构。这里统一做一次深拷贝避免
    任何调用方踩坑。
    """
    import copy
    variables_dict = copy.deepcopy(variables_dict)
    _original_pred_for_similarity = copy.deepcopy(variables_dict.get('pred') or [])
    _normalize_pred_formats(variables_dict)

    stc = Shanten()

    decision_count = defaultdict(int)
    decision_same = defaultdict(lambda: defaultdict(int))
    difficulty_rate = defaultdict(lambda: defaultdict(float))
    bad_moves = defaultdict(lambda: defaultdict(int))
    bad_moves_info = defaultdict(lambda: defaultdict(list))
    deal_in_avoided_count = defaultdict(lambda: defaultdict(int))  # 避铳次数
    decision_danger = defaultdict(float)
    rank_uplift = defaultdict(float)
    naga_consensus = defaultdict(int)
    shantens = defaultdict(int)
    shanten_start = defaultdict(dict)
    shantens_diff = defaultdict(int)
    deal_in_count = defaultdict(int)  # 放铳次数
    common_bad_moves = defaultdict(int)
    common_diff_moves = defaultdict(int)

    try:
        player_names = variables_dict['playerInfo']['name']
    except (ValueError, TypeError):
        player_names = ['P1', 'P2', 'P3', 'P4']

    # Player Names中可能出现同名（比如大战三个NoName），此时需要根据座位来区分。如果没有重名，则不需要修改；有重名，则改为原名 + (seat)
    seat_names = ['E', 'S', 'W', 'N']
    name_count = defaultdict(int)
    for name in player_names:
        name_count[name] += 1

    # 如果有重复的名称，根据座位来区分
    if any(count > 1 for count in name_count.values()):
        unique_player_names = []
        for i, name in enumerate(player_names):
            if name_count[name] > 1:
                unique_name = f"{name}({seat_names[i]})"
            else:
                unique_name = name
            unique_player_names.append(unique_name)
        player_names = unique_player_names

    naga_types: dict | None = variables_dict.get('nagaTypes', None)
    if naga_types is None:
        raise NotImplementedError('Does not support oldest naga reports')
    naga_types = {int(k): v for k, v in naga_types.items()}
    one_naga_idx = list(naga_types.keys())[0]  # 当不需要指定nagaType的时候，随便用一个
    # _normalize_pred_formats fills legacy dahai_pred from dahai_detail for
    # bad-info/difficulty. Official raw similarity instead reads the original
    # evalDahai.raw (dahai_adj for new models), so pass a deep-copied pred with
    # the normalized arrays removed where they were originally absent.
    similarity_pred = copy.deepcopy(variables_dict['pred'])
    for original, raw_pred in zip(_original_pred_for_similarity, similarity_pred):
        for orig_turn, sim_turn in zip(original, raw_pred):
            if 'dahai_pred' in orig_turn:
                sim_turn['dahai_pred'] = copy.deepcopy(orig_turn.get('dahai_pred'))
    similarity = _naga_similarity_stats(similarity_pred, naga_types)
    eval_stats = _naga_eval_stats(
        variables_dict['pred'], naga_types,
        eval_info=variables_dict.get('evalInfo'),
        report_info=variables_dict.get('reportInfo'),
    )
    player_seats = {name: seat for seat, name in enumerate(player_names)}

    # 恶手解析
    # 当有人立直时不打危险牌
    # 牌效率（进张枚数）
    # etc.

    for game_idx, game in enumerate(variables_dict['pred']):
        last_actor_idx = None
        last_expect_rank = None
        tehais: list[list[str]] = []  # 四家手牌，需要动态维护
        nakis: list[list[str]] = []  # 四家副露牌，需要动态维护
        scores: list[float] = []  # 四家分数，需要动态维护
        riichi_players = []  # 立直的玩家
        game_name = f"{game[0]['info']['msg']['bakaze']}{game[0]['info']['msg']['kyoku']}"
        if (honba := game[0]['info']['msg']['honba']) > 0:
            game_name += f'.{honba}'
        is_all_last = game_name.startswith('S4')
        actor_rounds = defaultdict(int)
        # 四家可见的枚数，第一层key为actor_idx，第二层key为replace后的牌名([1-9][mps]/[1-7]z)。如下几种情况会增加：宝牌指示牌（TODO：新杠宝指示牌）、他牌家河、自家自摸、他家副露、他家杠
        visible_maisuu = defaultdict(lambda: defaultdict(int))
        dora_marker = game[0]['info']['msg']['dora_marker']
        dora_marker = _to_normal_hai(dora_marker)

        end_msg = game[0]['info']['msg']['end_msgs']
        # 放铳玩家
        deal_in_actor = None
        for em in end_msg:
            if em['type'] == 'hora' and em['target'] != em['actor']:
                deal_in_actor = int(em['target'])
                # print(f'{game_name} deal_in_actor: {deal_in_actor} ({em})')
                break

        for turn_idx, turn in enumerate(game):
            is_deal_in_round = deal_in_actor is not None and turn_idx == len(game) - 2

            if 'tehais' in turn['info']['msg']['p_msg']:
                # 首巡初始化手牌与副露牌
                tehais = turn['info']['msg']['p_msg']['tehais']
                for i in range(4):
                    tehais[i] = [_to_normal_hai(s) for s in tehais[i]]
                    nakis.append([])

                for a_idx, th in enumerate(tehais):
                    for t in th:
                        visible_maisuu[a_idx][_to_normal_hai(t)] += 1  # 记录起始枚数
                    visible_maisuu[a_idx][dora_marker] += 1  # 记录宝牌指示牌
                scores = turn['info']['msg']['p_msg']['scores']
            # calc expect rank
            expect_ranks = {}
            for i, rks in enumerate(turn['game_rank']):
                expect_ranks[i] = (1 * rks[0] + 2 * rks[1] + 3 * rks[2] + 4 * rks[3]) / 1e4

            if last_actor_idx is not None:
                assert last_expect_rank is not None
                rank_uplift[player_names[last_actor_idx]] += last_expect_rank - expect_ranks[last_actor_idx]
                last_actor_idx = last_expect_rank = None

            # 记录立直玩家
            if turn['info']['msg']['type'] == 'reach_accepted':
                riichi_players.append(turn['info']['msg']['actor'])

            if 'dahai_pred' not in turn:
                continue

            # 更新actor_idx
            actor_idx = turn['info']['msg']['actor']
            actor_name = player_names[actor_idx]
            actor_rounds[actor_idx] += 1
            if sum(turn['dahai_pred'][one_naga_idx]) == 0:
                # 没有pred不考虑（一般是因为立直了）
                continue
            if is_deal_in_round:
                # 如果放铳，那么最后的切牌者一定是放铳者
                assert deal_in_actor is None or deal_in_actor == actor_idx
                # print('Dealt in!')
                deal_in_count[actor_name] += 1

            real_dahai: str | None = turn['info']['msg'].get('real_dahai')
            if not real_dahai:
                # 胡牌
                continue
            if real_dahai == '?':
                # 不知道打了啥，一般是因为杠
                count_dict = defaultdict(int)
                new_pai = _to_normal_hai(turn['info']['msg']['pai'])

                tehais[actor_idx].append(new_pai)
                for t in tehais[actor_idx]:
                    count_dict[_to_normal_hai(t)] += 1
                # 从下一turn的数据中找杠了哪个
                next_turn = game[turn_idx + 1]
                next_turn_t = next_turn['info']['msg']['type']
                if next_turn_t == 'kakan':
                    k = _to_normal_hai(next_turn['info']['msg']['pai'])
                elif next_turn_t == 'ankan':
                    k = _to_normal_hai(next_turn['info']['msg']['consumed'][0])
                else:
                    raise ValueError(f'Expected ankan/kakan after real_dahai == ?. Got {next_turn_t}')

                for a_idx in range(4):
                    visible_maisuu[a_idx][k] = 4

                if nakis[actor_idx].count(k) < 3:
                    # 暗杠，加入副露牌；明杠不加
                    nakis[actor_idx].extend([k, k, k])
                tehais[actor_idx].remove(k)
                continue

            real_dahai = _to_normal_hai(real_dahai)  # TODO：目前对赤的处理缺失
            real = int(_naga_B[real_dahai])
            last_actor_idx = actor_idx
            last_expect_rank = expect_ranks[last_actor_idx]
            for a_idx in range(4):
                if a_idx == actor_idx:
                    continue
                visible_maisuu[a_idx][_to_normal_hai(real_dahai)] += 1

            # 顺位
            score_rank = np.argsort(scores)[::-1][actor_idx] + 1

            naga_player_pred = []
            all_bad_move = True
            all_diff_move = True
            decision_count[actor_name] += 1

            # 摸牌前的向听
            shanten_before = stc.calculate_shanten(_naga_tehai_to_tiles(tehais[actor_idx], nakis[actor_idx]))

            # 摸到的牌加入手牌计算向听
            if turn['info']['msg']['type'] != 'tsumo':
                for h in turn['info']['msg']['consumed']:
                    nakis[actor_idx].append(_to_normal_hai(h))
                nakis[actor_idx].append(_to_normal_hai(turn['info']['msg']['pai']))
                for a_idx in range(4):
                    if a_idx == actor_idx:
                        continue
                    for h in turn['info']['msg']['consumed']:
                        visible_maisuu[a_idx][_to_normal_hai(h)] += 1

            new_pai = turn['info']['msg']['pai']
            new_pai = _to_normal_hai(new_pai)
            visible_maisuu[actor_idx][new_pai] += 1
            tehais[actor_idx].append(new_pai)
            tehais_14 = tehais[actor_idx].copy()
            shanten_after_draw = stc.calculate_shanten(_naga_tehai_to_tiles(tehais[actor_idx], nakis[actor_idx]))
            # 切牌
            try:
                tehais[actor_idx].remove(real_dahai)
            except (Exception,):
                raise ValueError(
                    f'未找到切牌: {game_name}-{actor_rounds[actor_idx]}:{actor_name} {tehais[actor_idx]} - {real_dahai}')
            shanten_after_discard = stc.calculate_shanten(_naga_tehai_to_tiles(tehais[actor_idx], nakis[actor_idx]))

            shantens[actor_name] += shanten_after_draw
            if game_idx not in shanten_start[actor_name]:
                shanten_start[actor_name][game_idx] = shanten_after_draw
            shantens_diff[actor_name] += max(0, shanten_before - shanten_after_draw)

            # 所有34张牌的危险度
            total_danger = np.sum(
                [turn['danger_k'][actor_idx], turn['danger_t'][actor_idx], turn['danger_s'][actor_idx]], axis=0)
            my_danger = total_danger[real] - total_danger.min()
            decision_danger[actor_name] += my_danger
            # 手里14张牌的危险度
            my_hand_danger = total_danger[[int(_naga_B[x]) for x in tehais_14]]
            # 切出手牌的危险度
            discard_danger_order = len([x for x in my_hand_danger if x >= my_hand_danger[tehais_14.index(real_dahai)]])

            for naga_idx, naga_name in naga_types.items():
                sum_prob = sum(turn['dahai_pred'][naga_idx])
                if sum_prob == 0:
                    continue
                # Keep the legacy argmax-based bad-info/difficulty analysis;
                # official accuracy/bad-rate are computed independently below.
                norm_pred = np.array(turn['dahai_pred'][naga_idx]) / sum_prob
                pred = np.argmax(norm_pred)
                naga_player_pred.append(pred)
                is_bad_move = norm_pred[real] < .05
                is_diff_move = pred != real
                if not is_bad_move:
                    all_bad_move = False
                if not is_diff_move:
                    all_diff_move = False
                decision_same[naga_name][actor_name] += int(pred == real)
                clipped_pred = np.clip(norm_pred, 1e-10, 1 - 1e-10)
                entropy = -np.sum(clipped_pred * np.log(clipped_pred))
                max_entropy = np.log(len(clipped_pred))
                difficulty_rate[naga_name][actor_name] += entropy / max_entropy

                if is_deal_in_round and pred != real:
                    # 视为可以避铳
                    # TODO：有时候AI判断不一致，但也会放铳，要判断。但如果只使用machi字段，会导致形听判断错误。终极解决方法还是引入有役判断
                    deal_in_avoided_count[naga_name][actor_name] += 1

                if is_bad_move:
                    bad_moves[naga_name][actor_name] += 1
                    # 可能的恶手原因
                    possible_reasons = []
                    # 场况条件
                    situation_tags = []
                    if riichi_players:
                        situation_tags.append(f'{len(riichi_players)}家立直')
                    if is_all_last:
                        situation_tags.append('AL')
                    situation_tags.append(f'{score_rank}位')
                    if shanten_after_draw == 0:
                        situation_tags.append(f'听牌')
                    else:
                        situation_tags.append(f'{shanten_after_draw}向听')
                    # TODO 幺九与役牌选择
                    real_maisuu, _ = _calculate_maisuu(tehais[actor_idx], visible_maisuu[actor_idx], nakis[actor_idx])
                    tehais_after_pred = tehais_14.copy()
                    for t in tehais_after_pred:
                        if int(_naga_B[t]) == pred:
                            pred_name = t
                            tehais_after_pred.remove(t)
                            break
                    else:
                        raise ValueError(f'Cannot find discard target {pred} from {tehais_after_pred} ({game_name}-{turn_idx})')
                    pred_maisuu, _ = _calculate_maisuu(tehais_after_pred, visible_maisuu[actor_idx], nakis[actor_idx])

                    # 进攻系列
                    pred_danger_order = len(
                        [x for x in my_hand_danger if x >= my_hand_danger[tehais_14.index(pred_name)]])
                    if shanten_after_discard > shanten_after_draw:
                        possible_reasons.append(['牌效率', '退向听'])
                    elif real_maisuu < pred_maisuu:
                        possible_reasons.append(['牌效率', '进张枚数'])
                    elif pred_danger_order < discard_danger_order:
                        possible_reasons.append(['防守', '危牌先走'])
                    elif actor_rounds[actor_idx] <= 5:
                        possible_reasons.append(['牌效率', '早巡浮牌手顺'])

                    if riichi_players and shanten_after_draw + len(
                            riichi_players) >= 3 and pred_danger_order > discard_danger_order:
                        possible_reasons.append(['防守', '面对立直家按安全度全弃'])

                    bad_moves_info[naga_name][actor_name].append({
                        'reasons': possible_reasons,
                        'situation': situation_tags,
                        'game': game_name,
                        'turn': actor_rounds[actor_idx],
                        'pred': _naga_replace_d.get(pred_name, pred_name),
                        'real': _naga_replace_d.get(real_dahai, real_dahai)
                    })

            # NAGA不同模型的一致性
            naga_consensus[actor_name] += int(len(set(naga_player_pred)) == 1)
            if all_bad_move:
                common_bad_moves[actor_name] += 1
            if all_diff_move:
                common_diff_moves[actor_name] += 1

    ret = {}
    for k in decision_count.keys():
        for naga_idx, naga_name in naga_types.items():
            if k not in ret:
                ret[k] = {
                    'count': decision_count[k],
                    'danger': round(decision_danger[k] / decision_count[k] / 10000, 3),
                    'rank_uplift': round(rank_uplift[k], 3),
                    'consensus': round(naga_consensus[k] / decision_count[k], 3),
                    'shanten_avg': round(shantens[k] / decision_count[k], 3),
                    'shanten_uplift': round(shantens_diff[k] / decision_count[k], 3),
                    'shanten_start': round(sum(shanten_start[k].values()) / max(1, len(shanten_start[k])), 3),
                    'deal_in_count': deal_in_count[k],
                    'common_bad_rate': round(common_bad_moves[k] / decision_count[k], 3),  # 新增：写入统计结果
                    'common_diff_rate': round(common_diff_moves[k] / decision_count[k], 3),  # 新增：写入统计结果
                }
            # Accuracy uses per-model eligible decisions; similarity and rec
            # bad-rate use the seat's full discard count even when a new model
            # skips a win/kyushu/kan first candidate (zero loss for that turn).
            model_count = (similarity['counts'][player_seats[k]]
                           if similarity['new_types'][naga_idx] else decision_count[k])
            seat = player_seats[k]
            ev = eval_stats[seat][naga_idx]
            ret[k][naga_name] = {
                'accuracy': round(1 - similarity['mismatch'][seat][naga_idx] / model_count, 3)
                            if model_count else 0.0,
                'difficulty': round(difficulty_rate[naga_name][k] / decision_count[k], 3),
                # Current official `rate` is loss-adjusted when eval data exists.
                # Until the adjusted loss formula is fully verified, keep the
                # legacy raw value separately and expose it as raw; do not
                # fabricate the adjusted similarity from loss_pt.
                'rate': round(similarity['adjusted_rates'][seat][naga_idx], 3)
                        if ev['available'] else round(similarity['rates'][seat][naga_idx], 3),
                'rate_raw': round(similarity['rates'][seat][naga_idx], 3),
                'bad_rate': round(similarity['bad'][seat][naga_idx] / decision_count[k], 3)
                            if decision_count[k] else 0.0,
                'bad_rate_raw': round(similarity['bad'][seat][naga_idx] / decision_count[k], 3)
                            if decision_count[k] else 0.0,
                'loss_bad_rate': round(ev['loss_bad_rate'], 3)
                                 if ev['enabled'] and ev['loss_bad_rate'] is not None else None,
                'mean_bad_conf': round(ev['mean_bad_conf'], 3)
                                 if ev['mean_bad_conf'] is not None else None,
                'total_loss_pt': round(ev['total_loss_pt'], 3)
                                 if ev['total_loss_pt'] is not None else None,
                'mean_loss_pt': round(ev['mean_loss_pt'], 3)
                                 if ev['mean_loss_pt'] is not None else None,
                'eval_count': ev['eval_count'] if ev['available'] else None,
                'loss_bad_count': ev['loss_bad_count'] if ev['enabled'] else None,
                'bad_info': bad_moves_info[naga_name][k],
                'deal_in_avoided_count': deal_in_avoided_count[naga_name][k],
            }
            # check for rate NaN
            if ret[k][naga_name]['rate'] != ret[k][naga_name]['rate']:
                ret[k][naga_name]['rate'] = 0
    return ret


def get_naga_text(key: str, cache: bool = False) -> str:
    if 'naga.dmv.nico' not in key:
        _naga_url = f'https://naga.dmv.nico/htmls/{key}.html'
    else:
        _naga_url = key
    _filename = _naga_url.split('/')[-1]

    path = 'data/cached/naga'
    if cache:
        os.makedirs(path, exist_ok=True)
        if os.path.exists(f'{path}/{_filename}'):
            with open(f'{path}/{_filename}', 'r', encoding='utf8') as f:
                return f.read()
    with requests.get(_naga_url) as _r:
        _r.encoding = 'utf-8'
    _content = _r.text

    if cache:
        with open(f'{path}/{_filename}', 'w', encoding='utf8') as f:
            f.write(_content)
    return _content


def get_mortal_text(key: str, cache: bool = False) -> str:
    path = 'data/cached/mortal'
    if not key.endswith('.json'):
        _filename = key + '.json'
    else:
        _filename = key

    if cache:
        os.makedirs(path, exist_ok=True)
        if os.path.exists(f'{path}/{_filename}'):
            with open(f'{path}/{_filename}', 'r', encoding='utf8') as f:
                return f.read()
    _content = requests.get(f'https://mjai.ekyu.moe/report/{key}.json').text

    if cache:
        with open(f'{path}/{_filename}', 'w', encoding='utf8') as f:
            f.write(_content)
    return _content


def main():
    naga_url = sys.argv[1]
    if naga_url == 'test':
        from analyzer_test import collected_testcases
        test_path = 'data/cached/result'
        os.makedirs(test_path, exist_ok=True)
        for idx, c in enumerate(tqdm(collected_testcases)):
            if isinstance(c, str):
                content = get_naga_text(c, cache=True)
                ret = parse_report(content)
            elif isinstance(c, list):
                n, m = c
                content = get_naga_text(n, cache=True)
                if not m:
                    raise ValueError(f'Expected mortal info. Got {m} in {c}')
                # 需要合并Mortal进来
                assert isinstance(m, dict)
                for m_model, m_key in m.items():
                    m_model = None
                    if isinstance(m_key, str):
                        content = merge_mortal_to_naga(content, get_mortal_text(m_key), m_model)
                    else:
                        for mk in m_key:
                            content = merge_mortal_to_naga(content, get_mortal_text(mk), m_model)
                ret = parse_report(content)
            else:
                raise TypeError(f'Expected string or list. Got {type(c)}: {c}')
            with open(f'{test_path}/case-{idx}.html', 'w', encoding='utf8') as f:
                f.write(content)
            with open(f'{test_path}/case-{idx}.json', 'w', encoding='utf8') as f:
                json.dump(ret, f, ensure_ascii=False, indent=4)

        return

    if len(sys.argv) >= 3:
        mtk = sys.argv[2]
    else:
        mtk = None
    content = get_naga_text(naga_url, cache=True)
    if mtk:
        # 需要合并Mortal进来
        content = merge_mortal_to_naga(content, get_mortal_text(mtk))
    print(parse_report(content))


if __name__ == '__main__':
    main()
