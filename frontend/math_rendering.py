"""Adapt course LaTeX to Streamlit Markdown without changing the saved source."""

import re


# Skip Markdown syntax that may contain literal examples of math delimiters.
# Prioritize fenced code over inline code, and double dollars over singles.
_TOKENS = re.compile(
    r"(?P<keep>"
    r"^ {0,3}(?P<fence>`{3,}|~{3,})[^\n]*(?:\n.*?(?:^ {0,3}(?P=fence)[`~]*[ \t]*(?=\n|\Z)|\Z)|\Z)"
    r"|(?P<ticks>`+)(?!`).*?(?<!`)(?P=ticks)(?!`)"
    r"|!?\[(?:[^\[\]\n]|\[[^\]\n]*\])*\]\((?:[^()\n]|\([^()\n]*\))*\)"
    r"|<https?://[^>\n]+>|https?://[^\s<>]+"
    r"|(?<!\\)\$\$.*?(?<!\\)\$\$"
    r"|(?<![\\$])\$(?![\s$])(?:\\[^\n]|[^\\$\n])*?(?<![\\\s])\$(?!\$))"
    r"|(?<!\\)\\\[(?P<display>.*?)\\\]"
    r"|(?<!\\)\\\((?P<inline>(?:(?!\\\(|\n\s*\n).)*?)\\\)"
    r"|(?<![A-Za-z0-9_\\])\[(?P<bare_square>[^\[\]\n\u3400-\u9fff]+)\](?![\[(])"
    r"|(?<![A-Za-z0-9_\\])\((?P<bare_round>(?:[^()\n\u3400-\u9fff]|\([^()\n\u3400-\u9fff]*\))+)\)",
    re.MULTILINE | re.DOTALL,
)

# Some legacy answers contain bare ASCII brackets. Recognize strong TeX
# signals, but leave ambiguous prose like (LTI), [S1] and (see note) intact.
_FORMULA = re.compile(
    r"\\(?:frac|sqrt|left|right|Re|Im|cdot|sum|prod|int|omega|zeta|alpha|beta|pi)\b"
    r"|(?<![a-zA-Z])[a-zA-Z][_^](?:\{[^}]+\}|[a-zA-Z0-9])"
    r"|^[A-Za-z]\([A-Za-z]\)$"
)


def renderable_math(text: str) -> str:
    """Return Markdown using dollar delimiters recognized by Streamlit's KaTeX."""
    def convert(match):
        if match["keep"] is not None:
            return match[0]
        display = match["display"]
        inline = match["inline"]
        if display is None and inline is None:
            content = (match["bare_square"] or match["bare_round"]).strip()
            if not _FORMULA.search(content):
                return match[0]
            # A legacy bracketed equation, or an inline sub-expression.
            if match["bare_square"] is not None and "=" in content:
                display = content
            else:
                inline = content
        if display is not None:
            return "\n\n$$\n" + display.strip() + "\n$$\n\n"
        return "$" + inline.strip() + "$"

    return _TOKENS.sub(convert, text)
