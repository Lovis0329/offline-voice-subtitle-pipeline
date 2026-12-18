"""评测指标单元测试：中文归一化（繁转简、数字折算）、编辑距离、CER / WER。"""
from __future__ import annotations

from evaluate.metrics import cer, edit_distance, normalize_en, normalize_zh, wer


def test_normalize_zh_strips_punct_and_case():
    assert normalize_zh("你好，世界！ Hello World.") == "你好世界helloworld"


def test_normalize_zh_t2s():
    # 繁体（Whisper 偶发输出）应折成简体
    assert normalize_zh("李嘉誠軍師拋售馬雲") == normalize_zh("李嘉诚军师抛售马云")


def test_normalize_zh_numbers_equal_written_forms():
    # 中文数字与阿拉伯数字应折算为同一写法，避免书写差异算成错误
    assert normalize_zh("五千米") == normalize_zh("5000米") == "5000米"
    assert normalize_zh("七千亿元") == normalize_zh("7000亿元")
    assert normalize_zh("二十多岁到五十九岁") == normalize_zh("20多岁到59岁")
    assert normalize_zh("一五亿") == normalize_zh("15亿") == "1500000000"
    assert normalize_zh("三亿五千万") == normalize_zh("3.5亿") == "350000000"
    assert normalize_zh("十九点六") == normalize_zh("19.6")
    assert normalize_zh("百分之五十") == normalize_zh("50%")
    assert normalize_zh("2.5万") == normalize_zh("两万五千")
    assert normalize_zh("1,000") == normalize_zh("一千")


def test_normalize_zh_keeps_lone_dot_untouched():
    # 单独的句点不应被当成数字 0
    assert normalize_zh("Hello. World") == "helloworld"


def test_normalize_en():
    assert normalize_en("MISTER QUILTER IS THE APOSTLE, don't Stop!") == \
        "mister quilter is the apostle dont stop"
    assert normalize_en("  multiple   spaces  ") == "multiple spaces"


def test_edit_distance():
    assert edit_distance("abc", "abc") == 0
    assert edit_distance("", "abc") == 3
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance([1, 2, 3], [1, 3]) == 1


def test_cer_corpus():
    r = cer(["你好世界", "今天天气不错"], ["你好世界", "今天天气很好"])
    # 第 1 句 0 错；第 2 句“不错”→“很好”各错 1 字，共 2 错，参考共 4+6=10 字
    assert (r["errors"], r["ref_len"], r["utterances"]) == (2, 10, 2)
    assert r["cer"] == 0.2


def test_cer_number_and_variant_normalization():
    # 数字写法 + 繁体差异不应计为错误
    r = cer(["毛利率为十九点六", "李嘉誠軍師"], ["毛利率为19.6", "李嘉诚军师"])
    assert r["errors"] == 0 and r["cer"] == 0.0


def test_wer_corpus():
    r = wer(["THE CAT SAT ON THE MAT", "HELLO WORLD"], ["the cat is on the mat", "hello world"])
    # 第 1 句 1 个替换错误，参考共 6+2=8 词
    assert (r["errors"], r["ref_words"], r["utterances"]) == (1, 8, 2)
    assert r["wer"] == round(1 / 8, 4)