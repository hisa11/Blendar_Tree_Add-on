"""拡張機能の登録簿（bpy 非依存）。読み込み・有効化・インストール・フックの呼び出し。

bpy のクラスの登録/解除は register_class / unregister_class（既定は何もしない）を差し替えて行う。
Blender 側では extensions.host.setup() が bpy.utils のものに差し替える。
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import traceback
import types
import zipfile
from pathlib import Path

from . import base
from .base import API_VERSION, Extension, ExtContext, is_valid_id

API_MODULE = "tree_forge_ext_api"


class ExtensionError(Exception):
    pass


def _instance(obj) -> Extension:
    ext = obj() if isinstance(obj, type) else obj
    if not isinstance(ext, Extension):
        raise ExtensionError("EXTENSION は Extension のサブクラス（またはそのインスタンス）にしてください")
    if not is_valid_id(ext.id):
        raise ExtensionError(f"id が使えません: {ext.id!r}（英数字と _ のみ、数字で始めない）")
    if ext.api_version != API_VERSION:
        raise ExtensionError(f"api_version {ext.api_version} は未対応です（この TreeForge は {API_VERSION}）")
    return ext


class Registry:
    def __init__(self, user_dir: Path | None = None, state_file: Path | None = None):
        self.user_dir = Path(user_dir) if user_dir else None
        self.state_file = Path(state_file) if state_file else None
        self.exts: dict[str, Extension] = {}
        self.source: dict[str, str] = {}            # id → "builtin" / ファイルのパス
        self.errors: dict[str, str] = {}            # id またはファイル名 → エラー文
        self.enabled: set[str] = set()
        self.register_class = lambda cls: None
        self.unregister_class = lambda cls: None
        self._registered: dict[str, list] = {}
        self._disabled: set[str] = set()
        self._publish_api()

    # --- 拡張機能 API モジュール（ユーザーの拡張機能が import する） ---------------------------
    @staticmethod
    def _publish_api() -> None:
        if API_MODULE not in sys.modules:
            mod = types.ModuleType(API_MODULE)
            for k in ("Extension", "ExtContext", "API_VERSION"):
                setattr(mod, k, getattr(base, k))
            sys.modules[API_MODULE] = mod

    # --- 状態の保存 ---------------------------------------------------------------------
    def load_state(self) -> None:
        self._disabled = set()
        if self.state_file and self.state_file.exists():
            try:
                self._disabled = set(json.loads(self.state_file.read_text(encoding="utf-8")).get("disabled", []))
            except (OSError, ValueError):
                self._disabled = set()

    def save_state(self) -> None:
        if not self.state_file:
            return
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        disabled = sorted(i for i in self.exts if i not in self.enabled)
        self.state_file.write_text(json.dumps({"disabled": disabled}, ensure_ascii=False, indent=2), encoding="utf-8")

    # --- 追加・読み込み -----------------------------------------------------------------
    def add(self, ext_or_cls, source: str = "builtin", enable: bool | None = None) -> str:
        ext = _instance(ext_or_cls)
        if ext.id in self.exts:
            raise ExtensionError(f"id が重複しています: {ext.id}")
        self.exts[ext.id] = ext
        self.source[ext.id] = source
        if enable is None:
            enable = ext.id not in self._disabled
        if enable:
            self.enable(ext.id, save=False)
        return ext.id

    def load_file(self, path: Path) -> str | None:
        """ユーザーの拡張機能 1 つ（.py またはフォルダ）を読み込む。失敗したら errors に残して None を返す。"""
        path = Path(path)
        name = path.stem if path.is_file() else path.name
        try:
            mod_name = f"tree_forge_user_ext_{name}"
            if path.is_dir():
                spec = importlib.util.spec_from_file_location(mod_name, path / "__init__.py",
                                                              submodule_search_locations=[str(path)])
            else:
                spec = importlib.util.spec_from_file_location(mod_name, path)
            if spec is None or spec.loader is None:
                raise ExtensionError("Python として読み込めません")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            keep = sys.dont_write_bytecode
            sys.dont_write_bytecode = True                      # 同じ秒に書き換えた同サイズのファイルで、古い .pyc が使われないように
            try:
                spec.loader.exec_module(mod)
            except BaseException:
                sys.modules.pop(mod_name, None)
                raise
            finally:
                sys.dont_write_bytecode = keep
            target = getattr(mod, "EXTENSION", None)
            if target is None:
                raise ExtensionError("モジュールに EXTENSION がありません")
            ext_id = self.add(target, source=str(path))
            self.errors.pop(name, None)
            return ext_id
        except Exception as e:  # noqa: BLE001 - 壊れた拡張機能で TreeForge 全体を止めない
            self.errors[name] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
            return None

    def load_user_dir(self) -> list[str]:
        if not self.user_dir or not self.user_dir.is_dir():
            return []
        found = []
        for p in sorted(self.user_dir.iterdir()):
            if p.name.startswith(("_", ".")):
                continue
            if (p.is_file() and p.suffix == ".py") or (p.is_dir() and (p / "__init__.py").exists()):
                i = self.load_file(p)
                if i:
                    found.append(i)
        return found

    # --- 有効化・無効化 -----------------------------------------------------------------
    def enable(self, ext_id: str, save: bool = True) -> None:
        ext = self.exts[ext_id]
        if ext_id in self.enabled:
            return
        done: list = []
        try:
            for cls in ext.classes():
                self.register_class(cls)
                done.append(cls)
            ext.register()
        except Exception as e:  # noqa: BLE001
            for cls in reversed(done):
                try:
                    self.unregister_class(cls)
                except Exception:  # noqa: BLE001
                    pass
            self.errors[ext_id] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
            return
        self._registered[ext_id] = done
        self.enabled.add(ext_id)
        self.errors.pop(ext_id, None)
        if save:
            self.save_state()

    def disable(self, ext_id: str, save: bool = True) -> None:
        ext = self.exts[ext_id]
        if ext_id not in self.enabled:
            return
        try:
            ext.unregister()
        except Exception:  # noqa: BLE001
            traceback.print_exc()
        for cls in reversed(self._registered.pop(ext_id, [])):
            try:
                self.unregister_class(cls)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
        self.enabled.discard(ext_id)
        if save:
            self.save_state()

    def shutdown(self) -> None:
        """全部を解除する（アドオンの unregister 用）。保存はしない。"""
        for i in list(self.enabled):
            self.disable(i, save=False)
        self.exts.clear()
        self.source.clear()

    # --- インストール・削除 -------------------------------------------------------------
    def install(self, src: Path) -> str:
        """.py / .zip / フォルダを user_dir へ入れて読み込む。読み込めなければ取り消して ExtensionError。"""
        if self.user_dir is None:
            raise ExtensionError("ユーザーの拡張機能フォルダが決まっていません")
        src = Path(src)
        self.user_dir.mkdir(parents=True, exist_ok=True)
        if src.is_file() and src.suffix == ".zip":
            dest = self._extract_zip(src)
        elif src.is_file() and src.suffix == ".py":
            dest = self.user_dir / src.name
            shutil.copyfile(src, dest)
        elif src.is_dir() and (src / "__init__.py").exists():
            dest = self.user_dir / src.name
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(src, dest, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            raise ExtensionError(".py、.zip、または __init__.py のあるフォルダを選んでください")
        old = [i for i, s in self.source.items() if Path(s) == dest]
        for i in old:
            self.uninstall(i, delete=False)
        ext_id = self.load_file(dest)
        if ext_id is None:
            err = self.errors.get(dest.stem if dest.is_file() else dest.name, "読み込めませんでした")
            self._delete(dest)
            raise ExtensionError(err)
        self.save_state()
        return ext_id

    def _extract_zip(self, src: Path) -> Path:
        with zipfile.ZipFile(src) as z:
            names = [n for n in z.namelist() if not n.endswith("/")]
            root = self.user_dir.resolve()
            for n in names:
                if Path(n).is_absolute() or ".." in Path(n).parts or not (root / n).resolve().is_relative_to(root):
                    raise ExtensionError(f"zip の中に使えないパスがあります: {n}")
            tops = {Path(n).parts[0] for n in names}
            if len(tops) != 1:
                raise ExtensionError("zip の最上位は、.py ファイル 1 つか、フォルダ 1 つにしてください")
            top = next(iter(tops))
            if (self.user_dir / top).exists():
                self._delete(self.user_dir / top)
            z.extractall(self.user_dir)
        dest = self.user_dir / top
        if dest.is_dir() and not (dest / "__init__.py").exists():
            self._delete(dest)
            raise ExtensionError("zip のフォルダに __init__.py がありません")
        return dest

    @staticmethod
    def _delete(path: Path) -> None:
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        elif path.exists():
            path.unlink()

    def uninstall(self, ext_id: str, delete: bool = True) -> None:
        if self.source.get(ext_id, "builtin") == "builtin":
            raise ExtensionError("同梱の拡張機能は削除できません（無効にはできます）")
        path = Path(self.source[ext_id])
        self.disable(ext_id, save=False)
        self.exts.pop(ext_id)
        self.source.pop(ext_id)
        sys.modules.pop(f"tree_forge_user_ext_{path.stem if path.is_file() else path.name}", None)
        if delete:
            self._delete(path)
            self.save_state()

    # --- フック -------------------------------------------------------------------------
    def active(self) -> list[Extension]:
        return [e for i, e in self.exts.items() if i in self.enabled]

    def run_leaves(self, ctx: ExtContext, leaves):
        for ext in self.active():
            try:
                leaves = ext.on_leaves(ctx, leaves)
            except Exception as e:  # noqa: BLE001
                self.errors[ext.id] = f"on_leaves: {type(e).__name__}: {e}"
                traceback.print_exc()
        return leaves

    def run_built(self, ctx: ExtContext) -> None:
        for ext in self.active():
            try:
                ext.on_built(ctx)
            except Exception as e:  # noqa: BLE001
                self.errors[ext.id] = f"on_built: {type(e).__name__}: {e}"
                traceback.print_exc()
