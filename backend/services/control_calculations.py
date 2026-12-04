"""Arithmetic checks for explicitly specified continuous-time textbook exercises."""
from fractions import Fraction
import math
import re
import unicodedata


_NUMBER = r"(?:\d{1,7}(?:\.\d{1,6})?)"
_MONOMIAL = rf"(?:(?:{_NUMBER}\*?)?s(?:\^[0-8])?|{_NUMBER})"
_POLYNOMIAL = rf"[+-]?{_MONOMIAL}(?:[+-]{_MONOMIAL}){{1,12}}"
_ROUTH = re.compile(rf"(?<![\w+*/^.-])({_POLYNOMIAL})(?![a-zA-Z0-9+*/^.-])", re.ASCII)
_TRANSFER = re.compile(rf"(?<![a-z])([gt])\(s\)=({_NUMBER})/\(({_POLYNOMIAL})\)(?![a-z0-9+*/^-])")
_GAIN = re.compile(rf"g\(s\)=k/([\[(])s\(s\+({_NUMBER})\)([\])])(?![a-z0-9+*/^-])")
ROUTH_TOPIC = re.compile(r"劳[斯思]|routh", re.I)


def _normalize(text):
    text = text.translate(str.maketrans({"²": "^2", "³": "^3", "⁴": "^4", "−": "-", "×": "*"}))
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"\^\{([0-8])\}", r"^\1", text)
    text = re.sub(r"\\(?:d?frac)\{([\dk.]+)\}\{([\dsk.^+*() -]+)\}", r"\1/(\2)", text)
    return re.sub(r"[\s$]", "", text)


def _coefficients(expr):
    powers = {}
    for term in re.findall(r"[+-]?[^+-]+", expr):
        factor, variable, power = term.partition("s")
        degree = int(power[1:]) if power else int(bool(variable))
        factor = factor.rstrip("*")
        number = Fraction(factor + "1" if factor in ("", "+", "-") else factor)
        powers[degree] = powers.get(degree, 0) + number
    return [powers.get(i, Fraction(0)) for i in reversed(range(max(powers) + 1))]


def _routh_check(coefficients):
    # A zero pivot or zero row needs the special Routh construction.
    if len(coefficients) < 3 or not coefficients[0]:
        return ""
    upper, lower = coefficients[::2], coefficients[1::2]
    lower += [Fraction(0)] * (len(upper) - len(lower))
    column = [upper[0], lower[0]]
    rows = [upper, lower]
    while len(column) < len(coefficients):
        if not lower[0]:
            return ""
        new = [upper[i] - upper[0] * lower[i] / lower[0] for i in range(1, len(lower))] + [Fraction(0)]
        column.append(new[0])
        rows.append(new)
        upper, lower = lower, new
    if not column[-1]:
        return ""
    changes = sum((a > 0) != (b > 0) for a, b in zip(column, column[1:]))
    signs = "、".join("正" if value > 0 else "负" for value in column)
    degree = len(coefficients) - 1
    table = ["| 幂次 | " + " | ".join(f"第 {i+1} 列" for i in range(len(upper))) + " |",
             "|" + "---|" * (len(upper) + 1)]
    for i, row in enumerate(rows):
        table.append(f"| $s^{{{degree-i}}}$ | " + " | ".join(map(str, row)) + " |")
    a, c = rows[0][:2]
    b, d = rows[1][:2]
    arithmetic = f"第三行首项用前两行计算，$[({b})({c})-({a})({d})]/({b})={column[2]}$。"
    return ("\n".join(table) + "\n\n" + arithmetic
            + f"\n\n劳斯表首列依次为 {', '.join(map(str, column))}。符号依次为{signs}，共变号 {changes} 次，右半平面根数为 {changes}。")


def asks_for_routh_table(question, check):
    """Use the computed table as the full answer only for table/root-count questions."""
    if not check.startswith("| 幂次 |") or not re.search(r"首列|第一列|变号|根数|几个根|多少个?根", question):
        return False
    # An extra instruction, such as drawing the root locus or proving the
    # criterion, needs the tutor as well as the arithmetic.
    remainder = _ROUTH.sub("", _normalize(question))
    remainder = re.sub(r"已知|给定|特征多项式|特征方程|系统|连续|劳[斯思]|routh|判据|列表|阵列|"
                       r"第一列|首列|右半平面|根数|变号|符号变化|次数|个数|几个|多少|"
                       r"逐对|检查|统计|判断|计算|列出|求出|给出|分别|请问|答出|写出|"
                       r"的|及|和|与|表|列|符号|有|个|根|为|是|请|求|在|用|并|对|按|p\(s\)", "", remainder)
    return not re.search(r"[\w\u3400-\u9fff]", remainder.replace("0", ""))


def calculation_check(question, previous=()):
    """Return checked facts for recognized inputs. Leave ambiguous inputs to the tutor."""
    text = _normalize(question)
    if re.search(r"单位正反馈|离散|单位圆|\(z\)", text):
        return ""
    if ROUTH_TOPIC.search(text):
        polys = [poly for poly in _ROUTH.findall(text) if "s^" in poly]
        if len(polys) == 1:
            return _routh_check(_coefficients(polys[0]))
    # A short follow-up may name only the new reference input. Recover the
    # last student's stated system, never a formula inferred by the model.
    if (not re.search(r"[a-z]\([sz]\)=|开环|闭环|系统为", text)
            and re.search(r"斜坡|阶跃|稳态误差", text)):
        for message in reversed(previous):
            if message.get("role") == "user":
                last = _normalize(str(message.get("content", "")))
                if "单位负反馈" in last and len(_TRANSFER.findall(last)) == 1:
                    text = last + "；当前输入：" + text
                break
    gain = _GAIN.search(text)
    if gain and "单位负反馈" in text and gain[3] == {"[": "]", "(": ")"}[gain[1]]:
        a = Fraction(gain[2])
        if a > 0:
            return (f"闭环特征式 s^2+{a}s+K。对 K>0，两项系数均为正，所有极点实部为负。"
                    f"K={a*a/4} 时重根为 {-a/2}，此时临界阻尼且渐近稳定。")
    transfers = _TRANSFER.findall(text)
    if len(transfers) != 1:
        return ""
    name, numerator, denominator = transfers[0]
    coeff = _coefficients(denominator)
    b = Fraction(numerator)
    if name == "g" and len(coeff) == 2 and "单位负反馈" in text and re.search(r"误差", text):
        leading, constant = coeff
        if leading <= 0 or constant <= 0 or b <= 0:
            return ""
        return (f"单位负反馈闭环极点为 {-(constant+b)/leading}。"
                f"单位阶跃稳态误差为 1/(1+G(0))={constant/(b+constant)}。"
                "单位斜坡时，速度误差系数为 lim(s→0) sG(s)=0，故稳态误差无界。")
    if name == "t" and len(coeff) == 3 and re.search(r"二阶|阻尼|超调|峰值", text):
        a, linear, constant = coeff
        if min(a, linear, constant, b) <= 0:
            return ""
        alpha, natural_sq = linear / (2*a), constant / a
        damped_sq = natural_sq - alpha**2
        if damped_sq > 0:
            wd, wn = math.sqrt(damped_sq), math.sqrt(natural_sq)
            return (f"自然频率 √({natural_sq})={wn:.6g} rad/s，阻尼比 {float(alpha)/wn:.6g}，"
                    f"阻尼振荡频率 √({damped_sq}) rad/s，单位阶跃峰值时间 π/√({damped_sq})"
                    f"≈{math.pi/wd:.4f} s，百分比超调量 {100*math.exp(-math.pi*float(alpha)/wd):.2f}%。")
        if damped_sq == 0:
            return f"重极点为 {-alpha}，临界阻尼且渐近稳定，阶跃超调量为零。"
    return ""
