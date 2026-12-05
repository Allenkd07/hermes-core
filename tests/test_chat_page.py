"""The generic chat page's Markdown renderer must never let model output become markup."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = Path(__file__).parent.parent / "src" / "api" / "templates" / "chat.html"

CASES = {
    "<script>alert(1)</script>": "<p>&lt;script&gt;alert(1)&lt;/script&gt;</p>",
    "<img src=x onerror=alert(1)>": "<p>&lt;img src=x onerror=alert(1)&gt;</p>",
    "[click](javascript:alert(1))": "<p>[click](javascript:alert(1))</p>",
    '[x](https://a.com/"onmouseover="alert(1))':
        '<p><a href="https://a.com/&quot;onmouseover=&quot;alert(1" target="_blank" rel="noopener noreferrer">x</a>)</p>',
    "# Title\n**bold** `c`\n- one\n- two":
        "<h1>Title</h1><p><strong>bold</strong> <code>c</code></p><ul><li>one</li><li>two</li></ul>",
    "```\n<b>x</b>\n```": "<pre><code>&lt;b&gt;x&lt;/b&gt;\n</code></pre>",
}


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js to run the page's JavaScript")
def test_markdown_renderer_escapes_model_output(tmp_path):
    html = PAGE.read_text(encoding="utf-8")
    renderer = html[html.index("  const escapeHtml"):html.index("  // Browser-scoped id")]
    script = tmp_path / "render.js"
    script.write_text(renderer + f"\nconsole.log(JSON.stringify({json.dumps(list(CASES))}.map(renderMarkdown)));",
                      encoding="utf-8")
    out = subprocess.run(["node", str(script)], capture_output=True, text=True, check=True).stdout
    assert dict(zip(CASES, json.loads(out))) == CASES


def test_page_basics():
    html = PAGE.read_text(encoding="utf-8")
    assert '<label for="input"' in html and 'aria-live="polite"' in html
    assert "e.origin !== location.origin" in html      # postMessage origin check
    assert "e.isComposing" in html                     # IME-safe Enter
    assert "res.ok" in html and "AbortController" in html
