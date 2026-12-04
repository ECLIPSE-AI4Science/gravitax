"""Instruction-level reader of compiled program text, for the bf16x3 check of los_gemm.

The check asks: does every dot of the chi-sum contraction carry the dot algorithm dot_bf16_bf16_f32_x3, and is there no
reduce over bf16-converted operands (see los_gemm)? The module parses instructions (computation by computation) and looks at opcodes:

* every 'dot' / 'convolution' instruction, in every computation including fused ones, is collected;
* 'fusion' call lines and 'custom-call' wrappers are never counted as dots (a gemm custom call with no dot anywhere
  is checked through the algorithm name in its backend_config, since then it is the contraction);
* a 'reduce' whose operands (through elementwise ops, within its computation) come from a convert to bf16 is the strength-reduced form.
"""
import re
from collections import namedtuple

Instr = namedtuple("Instr", "comp name opcode type operands attrs line")

ALG_BF16X3 = "dot_bf16_bf16_f32_x3"
_COMP_RE = re.compile(r'^\s*(?:ENTRY\s+)?%?([\w.\-$]+)\s*(?:\(.*\))?\s*(?:->.*)?\{\s*$')
_INSTR_RE = re.compile(r'^\s*(?:ROOT\s+)?%?([\w.\-$]+)\s*=\s*(.*)$')
_ELEMENTWISE = {"multiply", "convert", "bitcast", "reshape", "transpose", "broadcast", "copy", "slice", "add", "subtract",
                "negate", "select", "pad", "concatenate", "bitcast-convert", "get-tuple-element"}


def _split_top(s, sep=","):
    out, depth, cur = [], 0, []
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == sep and depth == 0:
            out.append("".join(cur)); cur = []
        else:
            cur.append(ch)
    if cur:
        out.append("".join(cur))
    return out


def _balanced(s, i):
    """Index just past the group that opens at s[i] ('(' / '[' / '{')."""
    depth = 0
    for j in range(i, len(s)):
        if s[j] in "([{":
            depth += 1
        elif s[j] in ")]}":
            depth -= 1
            if depth == 0:
                return j + 1
    return len(s)


def _parse_rhs(rhs):
    """rhs = '<type> <opcode>(<operands>)<, attrs>' -> (type, opcode, operands list, attrs str) or None."""
    rhs = rhs.strip()
    i = 0
    if rhs.startswith("("):                     # tuple type
        i = _balanced(rhs, 0)
    else:                                       # f32[2,3]{1,0:T(8,128)} or token[]: up to the first space outside brackets
        depth = 0
        while i < len(rhs) and not (rhs[i] == " " and depth == 0):
            depth += (rhs[i] in "([{") - (rhs[i] in ")]}")
            i += 1
    typ, rest = rhs[:i], rhs[i:].strip()
    m = re.match(r'([A-Za-z_][\w\-]*)\(', rest)
    if not m:
        return None
    end = _balanced(rest, m.end() - 1)
    ops = [o.strip() for o in _split_top(rest[m.end():end - 1])]
    return typ, m.group(1), ops, rest[end:].lstrip(", ")


def parse_hlo(text):
    """List of Instr over all computations of an HLO module text."""
    comp, out = "?", []
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith(("HloModule", "//", "#")):
            continue
        s = line.strip()
        if s == "}":
            continue
        if s.endswith("{") and "=" not in s.split("(")[0]:
            m = _COMP_RE.match(line)
            if m:
                comp = m.group(1)
                continue
        m = _INSTR_RE.match(line)
        if not m:
            continue
        parsed = _parse_rhs(m.group(2))
        if parsed is None:
            continue
        typ, opcode, ops, attrs = parsed
        out.append(Instr(comp, m.group(1), opcode, typ, ops, attrs, s))
    return out


def _operand_name(op):
    toks = op.split()
    return toks[-1].lstrip("%") if toks else ""


def _operand_dtype(op):
    m = re.match(r'\s*([a-z]+\d*)\[', op)
    return m.group(1) if m else None


def _reduce_over_bf16(instrs):
    """Names of reduce instructions whose operand cone (within the computation, through elementwise ops) holds a convert to bf16."""
    by = {(i.comp, i.name): i for i in instrs}
    bad = []
    for r in instrs:
        if r.opcode != "reduce":
            continue
        seen, stack, hit = set(), [(r.comp, _operand_name(o)) for o in r.operands], False
        while stack and not hit:
            key = stack.pop()
            if key in seen or key not in by:
                continue
            seen.add(key)
            i = by[key]
            if i.opcode == "convert" and i.type.startswith("bf16"):
                hit = True
            elif i.opcode in _ELEMENTWISE:
                stack += [(i.comp, _operand_name(o)) for o in i.operands]
        if hit:
            bad.append(r.name)
    return bad


def check_bf16x3(text, operand_dtypes=("f32", "bf16", None)):
    """(ok, reason, info) for the compiled program text of a program whose chi-sum contractions must be bf16x3.
    A dot counts as a chi-sum dot when its operand dtypes are in operand_dtypes (default: float32 / bfloat16 / unknown, so the
    float64 dots of a full post are not asked for the algorithm). ok iff there is at least one such dot, each carries
    algorithm=dot_bf16_bf16_f32_x3, and no reduce is fed by a bf16 convert."""
    instrs = parse_hlo(text)
    info = {"n_instructions": len(instrs), "n_dots": 0, "n_dots_with_algorithm": 0, "bad_reduces": [], "gemm_custom_calls": 0}
    info["bad_reduces"] = _reduce_over_bf16(instrs)
    dots = [i for i in instrs if i.opcode in ("dot", "convolution")
            and (not i.operands or any(_operand_dtype(o) in operand_dtypes for o in i.operands[:2]))]
    info["n_dots"] = len(dots)
    withalg = [d for d in dots if ALG_BF16X3 in d.attrs]
    info["n_dots_with_algorithm"] = len(withalg)
    gemm_cc = [i for i in instrs if i.opcode == "custom-call" and re.search(r'gemm|cublas', i.line, re.I)]
    info["gemm_custom_calls"] = len(gemm_cc)
    if info["bad_reduces"]:
        n_bf = sum(1 for i in instrs if i.opcode == "convert" and i.type.startswith("bf16"))
        return False, (f"reduce over bf16-converted operands ({len(info['bad_reduces'])} reduce, {n_bf} bf16 converts, "
                       f"{len(dots)} dots): the contraction was strength-reduced"), info
    if not dots:
        ok_cc = [i for i in gemm_cc if re.search(ALG_BF16X3, i.line, re.I)]
        if gemm_cc and len(ok_cc) == len(gemm_cc):
            return True, f"no dot instruction; {len(ok_cc)} gemm custom calls name {ALG_BF16X3}", info
        return False, ("no dot instruction found" + (f" ({len(gemm_cc)} gemm custom calls without the algorithm name)"
                                                                    if gemm_cc else "")), info
    bad = [d for d in dots if ALG_BF16X3 not in d.attrs]
    if bad:
        return False, (f"{len(bad)} of {len(dots)} dots lack algorithm={ALG_BF16X3} "
                       f"(first: {bad[0].name} in {bad[0].comp}: {bad[0].line[:140]})"), info
    return True, f"{len(dots)} dots (including fused), all with algorithm={ALG_BF16X3}", info
