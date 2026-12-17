"""Plan-local TipShape1: flatpick.TipShape with the thumb tip opposing the INDEX tip alone (a tablet is narrower
than the index + middle pair), the middle held >= 10 mm above the index tip. Built by source edits of flatpick.TipShape
so the solver and the aperture table stay the library's."""
import inspect
import textwrap

from _lib import flatpick as FK

TUCK = (1.25, 1.5)          # middle / ring / little mcp flex, curl (rad): tucked into the palm
_src = textwrap.dedent(inspect.getsource(FK.TipShape))
_rep = [
    ('class TipShape:', 'class TipShape1:'),
    ('key = f"flatpick_shape_', 'key = f"tip1_shape_'),
    ('ef = 0.5 * (e["index"] + e["middle"])', 'ef = e["index"]'),
    ('s = a["thumb"] + a["index"] + a["middle"]', 's = a["thumb"] + a["index"]'),
    ('c += sum(float(np.sum((a[f] - (ct * d - st * u)) ** 2)) for f in ("index", "middle"))',
     'c += float(np.sum((a["index"] - (ct * d - st * u)) ** 2))'),
    ('c += 4e4 * (((e["index"] - e["middle"]) @ (csk * d + ssk * v)) ** 2 + ((e["index"] - e["middle"]) @ u) ** 2)',
     'c += 0.0'),
    ('c += sum(4e4 * float(np.sum((e[f] - (e0[f] + 0.5 * dw * u)) ** 2)) for f in ("index", "middle"))',
     'c += 4e4 * float(np.sum((e["index"] - (e0["index"] + 0.5 * dw * u)) ** 2))'),
    ('for f, (m, c) in (("index", (x[5], x[6])), ("middle", (x[7], x[8])), ("ring", (x[7], x[8] + self.tuck)),\n                          ("little", (x[7], x[8] + self.tuck))):',
     'for f, (m, c) in (("index", (x[5], x[6])), ("middle", (TUCK[0], TUCK[1])), ("ring", (TUCK[0], TUCK[1])), ("little", (TUCK[0], TUCK[1]))):'),
    ('c += 0.2 * sum(float(np.sum((a[f] - (ct * d - st * u)) ** 2)) for f in ("index", "middle"))',
     'c += 0.2 * float(np.sum((a["index"] - (ct * d - st * u)) ** 2))'),
    ('self.low = max(float(e[g] @ d) + self.r[g] for g in e)', 'self.low = max(float(e[g] @ d) + self.r[g] for g in ("thumb", "index"))'),
]
for a, b in _rep:
    assert a in _src, a
    _src = _src.replace(a, b)
_ns = dict(vars(FK))
_ns['TUCK'] = TUCK
exec(compile(_src, "tip1_TipShape1", "exec"), _ns)
TipShape1 = _ns["TipShape1"]
