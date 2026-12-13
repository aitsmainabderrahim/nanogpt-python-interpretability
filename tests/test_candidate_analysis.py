import pytest

from src.candidate_analysis import analyze
from src.selection import select, prepare, close_brackets


PROMPT = "def parse_headers(lines):\n    headers = {}\n    for line in lines:\n"


def test_unknown_cannot_win_by_length():
    bad = PROMPT + "        x = lin\n" + "        x = x + 1\n" * 15
    good = PROMPT + "        headers[line] = line\n    return headers\n"
    assert select([bad, good], PROMPT)[0] == good.rstrip()
    assert "lin" in select([bad], PROMPT)[1]


def test_cut_name_and_no_synthetic_pass():
    raw = PROMPT + "        headers[line] = line\n        lin"
    code, status = select([raw], PROMPT)
    assert code == raw.rsplit("\n", 1)[0]
    assert "tronquée" in status
    malformed = PROMPT + "        if line:"
    assert select([malformed], PROMPT)[0] == malformed
    assert "0/1" in select([malformed], PROMPT)[1]


def test_nested_scopes_and_control_flow():
    assert analyze("def f(x): return x\ndef g(): return x", "").unknown == ["x"]
    assert analyze("def f(): return self.name", "").unknown == ["self"]
    assert not analyze("def f(x):\n def g(): return x\n return g()", "").unknown
    assert not analyze("def f(xs): return [x for x in xs]", "").unknown
    assert analyze("def f():\n print(x)\n x = 1", "").warnings
    assert prepare("def f():\n    break", "def f():\n") is None


@pytest.mark.parametrize("suffix", [
    "headers.append(line)",
    "line = line.endswith('/')\n        line.endswith('/')",
    "line.split(':')\n        line.append(1)",
    "for k in line.startswith('/'):\n            print(k)",
    "line = line.endswith('/')[:-1]",
    "headers['k'] = 'x' + []",
])
def test_incompatibilities(suffix):
    assert analyze(PROMPT + "        " + suffix, PROMPT).risks


def test_scope_boundary_and_brackets():
    complete = PROMPT + "        print('[')\n    return headers\n"
    assert select([complete + "\ndef other():\n    pass"], PROMPT)[0] == complete.rstrip()
    assert close_brackets("f('['") == "f('[')"
    assert select([complete], PROMPT)[0].startswith(PROMPT)


def test_repeated_terminator_and_excess_closer():
    raw = PROMPT + "        continue\n        continue\n"
    assert select([raw], PROMPT)[0].count("continue") == 1
    assert close_brackets("print(')'))") == "print(')')"
