"""Regression coverage for the delimiters returned by the course models."""

import pytest

from frontend.math_rendering import renderable_math


def test_converts_model_answer_to_streamlit_katex_without_touching_citation():
    text = r"考虑线性时不变(LTI)系统的闭环传递函数为\[G_{cl}(s) = \frac{N(s)}{D(s)}\]其中，\(D(s)\) 的根满足 \(\Re(p_i)<0\)。[S1]"
    wanted = "考虑线性时不变(LTI)系统的闭环传递函数为\n\n$$\n" + r"G_{cl}(s) = \frac{N(s)}{D(s)}" + "\n$$\n\n其中，" + r"$D(s)$ 的根满足 $\Re(p_i)<0$。[S1]"
    assert renderable_math(text) == wanted
    assert renderable_math(wanted) == wanted


@pytest.mark.parametrize("text", [
    r"看 $p_i$ 与 $\Re(p_i)<0$ [S1]。",
    "$$\n" + r"\begin{aligned}x&=a\\y&=b\end{aligned}" + "\n$$",
    r"点开[〔S1〕](?chat=abc&turn=1&source=S1)或[公式](https://school.example/handout/(p_i))。",
    "普通文本 (LTI)、(see notes)、[S1]、[S2]、[参考文献]。",
    r"内联示例 `\(x_i\)`",
    "```" + "tex\n" + r"\(p_i\)" + "\n" + "```",
    "```" + "tex\n" + r"\[p_i\]",
    "~~~tex\n" + r"\[p_i\]" + "\n~~~",
    r"尚未结束的公式：\[G_{cl}(s)=\frac{N(s)}",
])
def test_preserves_markdown_and_partial_stream(text):
    assert renderable_math(text) == text


def test_older_bare_formula_wrappers_keep_prose_parentheses():
    text = r"其中 (D(s)) 的根满足 (\Re(p_i)<0)，(LTI) 系统包含 (e^{p_it})。"
    assert renderable_math(text) == r"其中 $D(s)$ 的根满足 $\Re(p_i)<0$，(LTI) 系统包含 $e^{p_it}$。"
    assert renderable_math(r"[G_{cl}(s)=\frac{1}{s+1}]") == "\n\n$$\n" + r"G_{cl}(s)=\frac{1}{s+1}" + "\n$$\n\n"


def test_multiline_display_and_multiple_adjacent_formulas():
    aligned = "\\begin{aligned}\nx &= a \\\\\ny &= b\n\\end{aligned}"
    assert renderable_math("\\[\n" + aligned + "\n\\]") == "\n\n$$\n" + aligned + "\n$$\n\n"
    assert renderable_math(r"比较 \(x_i\)、\(y_i\)。") == "比较 $x_i$、$y_i$。"
