"""新类型（dahai_detail / 立直后摸牌 None）切牌概率格式兼容的测试。

运行：python -m unittest discover -s tests -v
fixture ``new_types_one_kyoku.json.gz``：NAGA 3D 界面自带的示例报告（七种类型）截取东一局，
玩家名、段位、牌谱 ID、hash 均已替换或删除；其中含新类型 detail、已立直摸牌（新类型 None、旧类型全 0）等局面。
"""
import copy
import gzip
import json
import math
import os
import unittest

from naga_helper import analyzer as A

HERE = os.path.dirname(os.path.abspath(__file__))


def load_fixture():
    with gzip.open(os.path.join(HERE, 'fixtures', 'new_types_one_kyoku.json.gz'), 'rt', encoding='utf-8') as f:
        return json.load(f)


def detail(no_riichi, riichi):
    return [list(no_riichi), list(riichi)]


def zeros37():
    return [0] * 37


def make_turn(msg_type='tsumo', reached=False, preds=None, details=None):
    t = {'info': {'msg': {'type': msg_type, 'reached': reached, 'actor': 0}}}
    if preds is not None:
        t['dahai_pred'] = preds
    if details is not None:
        t['dahai_detail'] = details
    return t


def norm_turn(t):
    A._normalize_turn_dahai_pred(t)
    return t


# 不触发 Mortal 局面匹配的最小 Mortal 报告：只走“新增 Mortal 类型位”的分支
EMPTY_MORTAL = json.dumps({'player_id': 0, 'review': {'kyokus': [], 'model_tag': 'TestMortal'}})


class DetailToPredTest(unittest.TestCase):
    def test_sum_and_aka_fold(self):
        a, b = zeros37(), zeros37()
        a[0], b[0] = 100, 50            # 1m
        a[4], b[34] = 10, 7             # 普通 5m 与 赤 5m
        a[13], a[35] = 3, 4             # 5p 与 赤 5p
        b[22], b[36] = 5, 6             # 5s 与 赤 5s
        out = A._dahai_detail_to_pred(detail(a, b))
        self.assertEqual(len(out), 34)
        self.assertEqual(out[0], 150)
        self.assertEqual(out[4], 17)
        self.assertEqual(out[13], 7)
        self.assertEqual(out[22], 11)
        self.assertEqual(sum(out), sum(a) + sum(b))

    def test_invalid_details_rejected(self):
        ok = zeros37()
        cases = {
            '长度不对': [ok, [0] * 36],
            '只有一组': [ok],
            '三组': [ok, ok, ok],
            '不是 list': 'x',
            '含 None': [ok, [None] + [0] * 36],
            '含字符串': [ok, ['1'] + [0] * 36],
            '含 bool': [ok, [True] + [0] * 36],
            '含 NaN': [ok, [math.nan] + [0] * 36],
            '含 inf': [ok, [math.inf] + [0] * 36],
            '含负数': [ok, [-1] + [0] * 36],
        }
        for name, d in cases.items():
            with self.subTest(name):
                self.assertIsNone(A._dahai_detail_to_pred(d))


class NormalizeTurnTest(unittest.TestCase):
    def test_detail_fills_only_matching_index(self):
        a = zeros37(); a[1] = 9999
        t = norm_turn(make_turn(preds=[[1] * 34, None, None], details=[None, detail(a, zeros37()), None]))
        self.assertEqual(t['dahai_pred'][0], [1] * 34)            # 已有预测不动
        self.assertEqual(t['dahai_pred'][1][1], 9999)              # 下标 1 用自己的 detail
        self.assertIsNone(t['dahai_pred'][2])                      # 下标 2 没 detail、未立直：保持 None

    def test_riichi_tsumo_without_detail_becomes_zero(self):
        t = norm_turn(make_turn('tsumo', True, preds=[[0] * 34, None, None]))
        self.assertEqual(t['dahai_pred'], [[0] * 34, [0] * 34, [0] * 34])

    def test_riichi_tsumo_detail_list_with_none_slot(self):
        t = norm_turn(make_turn('tsumo', True, preds=[None], details=[None]))
        self.assertEqual(t['dahai_pred'], [[0] * 34])

    def test_riichi_tsumo_with_valid_detail_uses_detail(self):
        a = zeros37(); b = zeros37(); b[2] = 5000; a[2] = 4999
        t = norm_turn(make_turn('tsumo', True, preds=[None], details=[detail(a, b)]))
        self.assertEqual(t['dahai_pred'][0][2], 9999)

    def test_not_filled_when_conditions_missing(self):
        cases = {
            '未立直摸牌': make_turn('tsumo', False, preds=[None]),
            'reached 为真值但不是 True': make_turn('tsumo', 1, preds=[None]),
            '立直但不是 tsumo（碰）': make_turn('pon', True, preds=[None]),
            '立直但不是 tsumo（切牌）': make_turn('dahai', True, preds=[None]),
            '没有 info': {'dahai_pred': [None]},
        }
        for name, t in cases.items():
            with self.subTest(name):
                norm_turn(t)
                self.assertEqual(t['dahai_pred'], [None])

    def test_invalid_detail_not_replaced_even_if_riichi(self):
        t = norm_turn(make_turn('tsumo', True, preds=[None], details=[[zeros37(), [0] * 10]]))
        self.assertEqual(t['dahai_pred'], [None])   # detail 损坏：不当作“无预测”填 0

    def test_detail_field_none_treated_as_missing(self):
        # dahai_detail 字段存在但值为 None：与字段不存在等价，按“没有 detail”处理
        t = make_turn('tsumo', True, preds=[None, [3] * 34])
        t['dahai_detail'] = None
        norm_turn(t)
        self.assertEqual(t['dahai_pred'], [[0] * 34, [3] * 34])
        self.assertIsNone(t['dahai_detail'])

    def test_invalid_detail_container_untouched(self):
        # 坏容器 / 长度与 dahai_pred 不一致的列表：整局面不改，即使是已立直摸牌也不填 0
        a = zeros37(); a[0] = 1
        cases = {
            'dict': {'0': None},
            'dict（含合法 detail）': {'0': detail(a, zeros37())},
            '字符串': 'broken',
            '整数': 42,
            '空列表': [],
            '截断列表（越界）': [None],
            '截断列表（含合法 detail）': [detail(a, zeros37())],
            '过长列表': [None, None, None],
        }
        for name, d in cases.items():
            with self.subTest(name):
                t = make_turn('tsumo', True, preds=[None, None])
                t['dahai_detail'] = d
                before = copy.deepcopy(t)
                norm_turn(t)
                self.assertEqual(t, before)

    def test_invalid_detail_container_untouched_when_not_riichi(self):
        t = make_turn('tsumo', False, preds=[None])
        t['dahai_detail'] = 'broken'
        norm_turn(t)
        self.assertEqual(t['dahai_pred'], [None])

    def test_missing_dahai_pred_field_untouched(self):
        a = zeros37(); a[0] = 1
        t = norm_turn(make_turn('tsumo', True, preds=None, details=[detail(a, zeros37())]))
        self.assertNotIn('dahai_pred', t)

    def test_idempotent(self):
        a = zeros37(); a[3] = 77
        t = make_turn('tsumo', True, preds=[None, None, [2] * 34], details=[detail(a, zeros37()), None, None])
        once = copy.deepcopy(norm_turn(t))
        twice = norm_turn(t)
        self.assertEqual(once, twice)


class EntryPointsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_fixture()

    def test_fixture_has_new_format(self):
        kinds = set()
        for turn in self.data['pred'][0]:
            dp, dd, m = turn.get('dahai_pred'), turn.get('dahai_detail'), turn['info']['msg']
            if isinstance(dp, list) and None in dp:
                kinds.add('detail' if dd else ('riichi_tsumo' if m['type'] == 'tsumo' and m.get('reached') else 'other'))
        self.assertEqual(kinds, {'detail', 'riichi_tsumo'})

    def test_raw_new_report_parses_without_prefill(self):
        res = A.parse_report_from_data(self.data)
        self.assertEqual(set(res.keys()), {'P1', 'P2', 'P3', 'P4'})

    def test_parse_does_not_modify_input(self):
        snap = copy.deepcopy(self.data)
        A.parse_report_from_data(self.data)
        self.assertEqual(self.data, snap)

    def test_html_and_dict_entries_agree(self):
        var = A.naga_data_to_var_dict(copy.deepcopy(self.data))
        html = '<html><body><script>\n' + ''.join(
            'const %s = %s\n' % (k, json.dumps(v, ensure_ascii=False, separators=(',', ':')))
            for k, v in var.items()) + '</script></body></html>'
        self.assertEqual(A.parse_report(html), A.parse_report_from_data(self.data))

    def test_merge_entries(self):
        snap = copy.deepcopy(self.data)
        merged = A.merge_mortal_to_naga_data(self.data, EMPTY_MORTAL)
        self.assertEqual(self.data, snap, 'merge_mortal_to_naga_data 不应修改传入的 dict')
        self.assertIn('TestMortal', merged['nagaTypes'].values())
        for turn in merged['pred'][0]:
            if 'dahai_pred' in turn:
                self.assertNotIn(None, turn['dahai_pred'])
                self.assertEqual(len(turn['dahai_pred']), len(merged['nagaTypes']))
        res = A._parse_report_from_var_dict(merged)
        self.assertEqual(set(res.keys()), {'P1', 'P2', 'P3', 'P4'})

    def test_normalization_matches_reference_fold(self):
        """与网站侧现有实现（两组相加、赤 5 并入普通 5）结果一致。"""
        var = A.naga_data_to_var_dict(copy.deepcopy(self.data))
        A._normalize_pred_formats(var)
        for raw, got in zip(self.data['pred'][0], var['pred'][0]):
            for i, p in enumerate(raw.get('dahai_pred') or []):
                if p is None and raw.get('dahai_detail') and raw['dahai_detail'][i]:
                    d = raw['dahai_detail'][i]
                    total = [x + y for x, y in zip(d[0], d[1])]
                    ref = total[:34]
                    ref[4] += total[34]; ref[13] += total[35]; ref[22] += total[36]
                    self.assertEqual(got['dahai_pred'][i], ref)


class OriginalFailureReproTest(unittest.TestCase):
    def test_unhandled_none_still_raises(self):
        """不满足任何规范化条件的 None 仍按原样报错，不被静默吞掉。"""
        data = load_fixture()
        for turn in data['pred'][0]:
            if turn.get('dahai_detail'):
                turn['dahai_detail'] = [None] * len(turn['dahai_detail'])   # 去掉 detail，未立直局面的 None 无法补
        with self.assertRaises(TypeError):
            A.parse_report_from_data(data)


if __name__ == '__main__':
    unittest.main()
