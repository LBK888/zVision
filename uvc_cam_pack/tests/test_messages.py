"""Everything the user can read exists in the three languages."""
import ast
import re
from pathlib import Path

import pytest

from uvc_lab import i18n, messages
from uvc_lab.editor.text import TEXT as EDITOR
from uvc_lab.messages import explain

SOURCE = Path(messages.__file__).parent
# Answers to other programs, and mistakes in settings files that were written by hand.
NOT_SHOWN = ("Stale request ID", "No active arrival request", "Capture has not completed", "Invalid body size", "Unknown camera action",
             "known_objects entries", "timestamp_color must", "Class similarity keys", "keypoint_labels must", "Model class filters")
SAMPLE = {"missing": "x", "count": "5", "found": "3", "index": "7", "name": "imgsz", "low": "1", "high": "5", "allowed": "['a', 'b']", "code": "3", "len(names)": "3",
          "free / 1000000000.0": "4.2", "image.shape": "(480, 640, 3)", "kind.__name__": "ROI", "item": "x", "k": "7"}


def raised():
    for path in SOURCE.glob("*.py"):
        if path.stem in ("i18n", "messages", "selftest", "train_job", "agent", "mcp_server", "colab_analysis"):
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call) and node.exc.args:
                text, parts = node.exc.args[0], []
                while isinstance(text, ast.BinOp):                      # "text"+details
                    text, parts = text.left, ["sample"]
                tail, parts = parts, []
                for part in text.values if isinstance(text, ast.JoinedStr) else [text]:
                    if isinstance(part, ast.Constant) and isinstance(part.value, str):
                        parts.append(part.value)
                    elif isinstance(part, ast.FormattedValue):
                        source = ast.unparse(part.value)
                        parts.append(repr("x") if part.conversion == ord("r") else SAMPLE.get(source, "sample"))
                if parts and any(re.search("[A-Za-z]{3}", p) for p in parts) and ast.unparse(node.exc.func) not in ("Problem", "KeyError"):
                    message = "".join(parts+(tail if parts[-1][-1] in ": " else [])).splitlines()[0]
                    if " " in message:
                        yield f"{path.name}:{node.lineno}", message


def test_every_error_is_explained_in_every_language():
    found = [(where, m) for where, m in raised() if not m.startswith(NOT_SHOWN)]
    assert len(found) > 100
    missing = []
    for where, message in found:
        chinese, english, japanese = (explain("ValueError: "+message, language) for language in ("zh_TW", "en", "ja"))
        if not re.search("[\u4e00-\u9fff]", chinese) or not re.search("[\u3040-\u30ff\u4e00-\u9fff]", japanese) or "Error:" in english:
            missing.append((where, message))
        assert not re.search(r"\{\w+\}", chinese+english+japanese), message
    assert not missing, "\n".join(map(str, missing))


def test_messages_keep_what_matters():
    text = "Traceback (most recent call last):\nValueError: Cannot decode frame 12 in D:/a b/film.mp4"
    assert explain(text, "zh_TW").splitlines()[-1] == "無法讀取 D:/a b/film.mp4 的第 12 格，影片可能不完整。"
    assert explain("imgsz: expected a whole number from 1 to 9", "ja") == "「モデル入力サイズ (px)」は 1〜9 の整数にしてください。"
    assert "C:/x.db" in explain("[Errno 13] Permission denied: 'C:/x.db'", "en") and "Another program" in explain("[Errno 13] Permission denied: 'C:/x.db'", "en")
    assert explain("The analysis process ended unexpectedly (code 3)\nlast words", "zh_TW") == "分析程序意外結束（代碼 3）。\nlast words"
    for unknown in ("something nobody has seen", "", "a\nb"):
        assert explain(unknown, "zh_TW") == unknown


@pytest.mark.parametrize("texts", [i18n.TEXT, EDITOR], ids=["program", "editor"])
def test_texts_are_complete_and_in_their_language(texts):
    simplified = set("这们为后来对时间关书长门问题网络图标设单击鼠选择删复杂确认软视频录当过还进实现类标训练")-set("來對時間關書長門問題網絡圖標設單擊鼠選擇刪複雜確認軟視頻錄當過還進實現類標訓練后")
    for key, words in texts.items():
        assert len(words) == 3 and all(w.strip() for w in words), key
        chinese, english, japanese = words
        holes = [sorted(re.findall(r"\{(\w*)[^}]*\}", w)) for w in words]
        assert set(holes[0]) == set(holes[1]) == set(holes[2]), key
        assert not re.search("[\u3040-\u30ff\u4e00-\u9fff]", english), key
        assert not re.search("[\u3040-\u30fa]", chinese) and not set(chinese) & simplified, (key, set(chinese) & simplified)
        if re.search("[\u4e00-\u9fff]", chinese) and re.search("[a-z]{3,} [a-z]{3,} [a-z]{3,}", english):
            assert re.search("[\u3040-\u30ff\u4e00-\u9fff]", japanese), key


def test_texts_asked_for_exist():
    """Keys written in the code are really in the table."""
    calls = re.compile(r"""(?:self\.t|window\.t|\bt|Problem|confirm|confirm_info)\(\s*["']([a-z][a-z0-9_]+)["']\s*[,)]""")
    for path in SOURCE.glob("*.py"):
        if path.stem != "i18n":
            for key in calls.findall(path.read_text(encoding="utf-8")):
                assert key in i18n.TEXT, (path.name, key)
    for path in (SOURCE/"editor").glob("*.py"):
        for key in re.findall(r"""\bsay\(["']([a-z][a-z0-9_]+)["']\s*[,)]""", path.read_text(encoding="utf-8")):
            assert key in EDITOR, (path.name, key)
