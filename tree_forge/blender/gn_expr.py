"""Geometry Nodes を式のように組むための小さなビルダー（拡張機能で共通）。

値は float / タプル / ソケット。`b.add(a, b)` のように書くと、Math ノードなどが作られて出力ソケットが返る。
"""
from __future__ import annotations


class ExprBuilder:
    """ノードを式のように組むための小さなビルダー。値は float / タプル / ソケット。"""

    def __init__(self, ng):
        self.ng = ng
        self._i = 0

    def node(self, idname, **props):
        n = self.ng.nodes.new(idname)
        n.location = ((self._i % 14) * 190 - 700, -(self._i // 14) * 170)
        self._i += 1
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def put(self, node, idx, v):
        sock = node.inputs[idx]
        if isinstance(v, (int, float)):
            sock.default_value = float(v)
        elif isinstance(v, (tuple, list)):
            sock.default_value = tuple(v)
        else:
            self.ng.links.new(v, sock)
        return node

    # --- 数値 ---
    def math(self, op, a, b=None, c=None):
        n = self.node("ShaderNodeMath", operation=op)
        self.put(n, 0, a)
        if b is not None:
            self.put(n, 1, b)
        if c is not None:
            self.put(n, 2, c)
        return n.outputs[0]

    def add(self, a, b):
        return self.math("ADD", a, b)

    def sub(self, a, b):
        return self.math("SUBTRACT", a, b)

    def mul(self, a, b):
        return self.math("MULTIPLY", a, b)

    def div(self, a, b):
        return self.math("DIVIDE", a, b)

    def sin(self, a):
        return self.math("SINE", a)

    def cos(self, a):
        return self.math("COSINE", a)

    def exp(self, a):
        return self.math("EXPONENT", a)

    def mx(self, a, b):
        return self.math("MAXIMUM", a, b)

    def mn(self, a, b):
        return self.math("MINIMUM", a, b)

    # --- 判定・切り替え ---
    def cmp(self, op, a, b):
        n = self.node("FunctionNodeCompare", data_type="FLOAT", operation=op)
        self.put(n, 0, a)
        self.put(n, 1, b)
        return n.outputs[0]

    def band(self, a, b):
        n = self.node("FunctionNodeBooleanMath", operation="AND")
        self.put(n, 0, a)
        self.put(n, 1, b)
        return n.outputs[0]

    def bor(self, a, b):
        n = self.node("FunctionNodeBooleanMath", operation="OR")
        self.put(n, 0, a)
        self.put(n, 1, b)
        return n.outputs[0]

    def switch(self, kind, cond, false, true):
        n = self.node("GeometryNodeSwitch", input_type=kind)
        self.put(n, 0, cond)
        self.put(n, 1, false)
        self.put(n, 2, true)
        return n.outputs[0]

    # --- ベクトル・属性 ---
    def attr(self, name, dtype):
        n = self.node("GeometryNodeInputNamedAttribute", data_type=dtype)
        n.inputs["Name"].default_value = name
        n.label = name
        return n.outputs["Attribute"]

    def xyz(self, v):
        n = self.node("ShaderNodeSeparateXYZ")
        self.put(n, 0, v)
        return n.outputs[0], n.outputs[1], n.outputs[2]

    def vec(self, x, y, z):
        n = self.node("ShaderNodeCombineXYZ")
        self.put(n, 0, x)
        self.put(n, 1, y)
        self.put(n, 2, z)
        return n.outputs[0]

    # --- 追加（イルミネーションなどで使う） ---
    def fract(self, a):
        return self.math("FRACT", a)

    def pow(self, a, b):
        return self.math("POWER", a, b)

    def abs(self, a):
        return self.math("ABSOLUTE", a)

    def clamp01(self, a):
        return self.mn(self.mx(a, 0.0), 1.0)

    def smoothstep(self, lo, hi, x):
        """Hermite の smoothstep（lo, hi は数値でもソケットでもよい。hi > lo）。"""
        t = self.clamp01(self.div(self.sub(x, lo), self.sub(hi, lo)))
        return self.mul(self.mul(t, t), self.sub(3.0, self.mul(2.0, t)))

    def vmath(self, op, a, b=None, scale=None):
        n = self.node("ShaderNodeVectorMath", operation=op)
        self.put(n, 0, a)
        if b is not None:
            self.put(n, 1, b)
        if scale is not None:
            self.put(n, "Scale", scale)
        return n.outputs["Vector"]

    def scene_seconds(self):
        return self.node("GeometryNodeInputSceneTime").outputs["Seconds"]

    def const(self, v):
        n = self.node("ShaderNodeValue")
        n.outputs[0].default_value = float(v)
        return n.outputs[0]
