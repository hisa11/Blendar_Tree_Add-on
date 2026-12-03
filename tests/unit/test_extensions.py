"""拡張機能の仕組み（登録簿）。bpy なしで、読み込み・有効化・インストール・フックの呼び出しを確かめる。"""
import zipfile

import pytest

from tree_forge.extensions import ExtContext, Extension, ExtensionError, Registry

USER_EXT = '''
from tree_forge_ext_api import Extension

class Doubler(Extension):
    id = "doubler"
    name = "二倍にする"
    version = "1.2.3"

    def on_leaves(self, ctx, leaves):
        leaves.append(leaves[-1] * 2)
        return leaves

EXTENSION = Doubler
'''


def make_registry(tmp_path):
    return Registry(user_dir=tmp_path / "ext", state_file=tmp_path / "state.json")


class Spy(Extension):
    id = "spy"
    name = "spy"

    def __init__(self):
        self.calls = []

    def classes(self):
        return ("ClsA", "ClsB")

    def register(self):
        self.calls.append("register")

    def unregister(self):
        self.calls.append("unregister")

    def on_leaves(self, ctx, leaves):
        self.calls.append("leaves")
        leaves.append("spy")
        return leaves

    def on_built(self, ctx):
        self.calls.append("built")


def test_enable_registers_classes_in_order_and_disable_reverses(tmp_path):
    reg = make_registry(tmp_path)
    log = []
    reg.register_class = lambda c: log.append(("reg", c))
    reg.unregister_class = lambda c: log.append(("unreg", c))
    spy = Spy()
    reg.add(spy)
    assert log == [("reg", "ClsA"), ("reg", "ClsB")] and spy.calls == ["register"]
    reg.disable("spy")
    assert log[2:] == [("unreg", "ClsB"), ("unreg", "ClsA")] and spy.calls == ["register", "unregister"]
    reg.disable("spy")                                                      # 二度目は何もしない
    assert len(log) == 4


def test_hooks_run_only_for_enabled_extensions_in_order(tmp_path):
    reg = make_registry(tmp_path)
    spy = Spy()
    reg.add(spy)
    assert reg.run_leaves(ExtContext(), []) == ["spy"]
    reg.run_built(ExtContext())
    assert spy.calls[-2:] == ["leaves", "built"]
    reg.disable("spy")
    assert reg.run_leaves(ExtContext(), []) == []


def test_a_failing_hook_does_not_stop_the_others(tmp_path):
    class Bad(Extension):
        id = "bad"

        def on_leaves(self, ctx, leaves):
            raise RuntimeError("boom")

        def on_built(self, ctx):
            raise RuntimeError("boom2")

    reg = make_registry(tmp_path)
    reg.add(Bad)
    spy = Spy()
    reg.add(spy)
    assert reg.run_leaves(ExtContext(), []) == ["spy"]
    reg.run_built(ExtContext())
    assert "boom" in reg.errors["bad"] and spy.calls[-1] == "built"


def test_rejects_duplicate_invalid_id_and_wrong_api_version(tmp_path):
    reg = make_registry(tmp_path)
    reg.add(Spy())
    with pytest.raises(ExtensionError):
        reg.add(Spy())

    class NoId(Extension):
        id = "1bad id"

    class OldApi(Extension):
        id = "old"
        api_version = 0

    for cls in (NoId, OldApi, object):
        with pytest.raises(ExtensionError):
            reg.add(cls)


def test_install_py_loads_persists_and_survives_a_restart(tmp_path):
    src = tmp_path / "doubler.py"
    src.write_text(USER_EXT, encoding="utf-8")
    reg = make_registry(tmp_path)
    assert reg.install(src) == "doubler"
    assert (tmp_path / "ext" / "doubler.py").exists()
    assert reg.run_leaves(ExtContext(), [3]) == [3, 6]
    reg.disable("doubler")

    reg2 = make_registry(tmp_path)                                          # 再起動: 無効のままで、読み込みはされる
    reg2.load_state()
    assert reg2.load_user_dir() == ["doubler"]
    assert "doubler" in reg2.exts and "doubler" not in reg2.enabled
    reg2.enable("doubler")
    assert reg2.run_leaves(ExtContext(), [1]) == [1, 2]


def test_install_broken_extension_is_rolled_back(tmp_path):
    reg = make_registry(tmp_path)
    for name, code in (("syntax.py", "def (:"), ("noext.py", "x = 1\n"), ("raises.py", "raise RuntimeError('x')\n")):
        src = tmp_path / name
        src.write_text(code, encoding="utf-8")
        with pytest.raises(ExtensionError):
            reg.install(src)
        assert not (tmp_path / "ext" / name).exists()
    assert reg.exts == {}


def test_install_zip_with_a_package_folder(tmp_path):
    z = tmp_path / "pkg.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("fancy/__init__.py", USER_EXT.replace("doubler", "fancy"))
        f.writestr("fancy/data.txt", "x")
    reg = make_registry(tmp_path)
    assert reg.install(z) == "fancy"
    assert (tmp_path / "ext" / "fancy" / "data.txt").exists()
    reg.uninstall("fancy")
    assert not (tmp_path / "ext" / "fancy").exists() and "fancy" not in reg.exts


def test_install_zip_rejects_path_traversal_and_multiple_tops(tmp_path):
    reg = make_registry(tmp_path)
    bad1, bad2 = tmp_path / "bad1.zip", tmp_path / "bad2.zip"
    with zipfile.ZipFile(bad1, "w") as f:
        f.writestr("../evil.py", "x = 1")
    with zipfile.ZipFile(bad2, "w") as f:
        f.writestr("a.py", USER_EXT)
        f.writestr("b.py", USER_EXT)
    for z in (bad1, bad2):
        with pytest.raises(ExtensionError):
            reg.install(z)
    assert not (tmp_path / "evil.py").exists()


def test_reinstall_replaces_the_old_one_and_builtin_cannot_be_removed(tmp_path):
    src = tmp_path / "doubler.py"
    src.write_text(USER_EXT, encoding="utf-8")
    reg = make_registry(tmp_path)
    reg.install(src)
    src.write_text(USER_EXT.replace('"1.2.3"', '"2.0.0"'), encoding="utf-8")
    reg.install(src)
    assert reg.exts["doubler"].version == "2.0.0"
    reg.add(Spy())
    with pytest.raises(ExtensionError):
        reg.uninstall("spy")


def test_the_documented_example_extension_installs_and_thins_the_leaves(tmp_path):
    from pathlib import Path

    from tests.unit.helpers import gen
    root = Path(__file__).resolve().parents[2]
    reg = make_registry(tmp_path)
    assert reg.install(root / "docs" / "examples" / "leaf_thinner.py") == "leaf_thinner"
    t = gen("keyaki", quality="PREVIEW")
    n_leaf, n_flower = int(t.leaves.is_leaf.sum()), int(t.leaves.is_flower.sum())
    out = reg.run_leaves(ExtContext(), t.leaves)
    assert int(out.is_leaf.sum()) == pytest.approx(0.8 * n_leaf, rel=0.05)
    assert int(out.is_flower.sum()) == n_flower
    assert len(out.pos) == len(out.quat) == len(out.scale) == len(out.var) == out.n
