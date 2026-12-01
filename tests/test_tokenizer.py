"""
Tests unitaires pour le CharTokenizer.
"""

from src.data_prep import split_files_80_10_10
from src.error_analysis import classify_code_errors
from src.tokenizer import CharTokenizer


def test_encode_decode_roundtrip():
    text = "def hello(x):\n    return x + 1\n"
    tok = CharTokenizer.from_text(text)
    encoded = tok.encode(text)
    decoded = tok.decode(encoded)
    assert decoded == text


def test_unknown_character_handling():
    tok = CharTokenizer.from_text("abc")
    encoded = tok.encode("abz")
    assert encoded[-1] == tok.unk_id
    assert tok.decode(encoded) == f"ab{tok.UNK_TOKEN}"


def test_save_and_load(tmp_path):
    tok = CharTokenizer.from_text("import torch\n")
    save_path = tmp_path / "tokenizer.json"
    tok.save(save_path)
    loaded = CharTokenizer.load(save_path)
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.stoi == tok.stoi
    assert loaded.itos == tok.itos


def test_split_files_80_10_10_no_leakage():
    files = [f"file_{i} = {i}" for i in range(10)]
    train_f, val_f, test_f = split_files_80_10_10(files, train_ratio=0.8, val_ratio=0.1)
    assert len(train_f) == 8
    assert len(val_f) == 1
    assert len(test_f) == 1
    assert set(train_f).isdisjoint(val_f)
    assert set(train_f).isdisjoint(test_f)
    assert set(val_f).isdisjoint(test_f)


def test_error_analysis_classification():
    res_valid = classify_code_errors("def f(x):\n    return x + 1\n")
    assert res_valid["ast_valid"] is True
    assert res_valid["unclosed_brackets"] is False

    res_bad = classify_code_errors("deff f(x:\nreturn x")
    assert res_bad["ast_valid"] is False
    assert res_bad["unclosed_brackets"] is True
    assert any("deff->def" in kw for kw in res_bad["corrupted_keywords"])
