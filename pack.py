"""Refresh the inline styles and 3D renderer from their editable source files."""
from pathlib import Path
import re
root = Path(__file__).resolve().parent
page = root / 'index.html'
html = page.read_text()
for name,tag in [('styles.css','style'),('assets/overview-lite.js','script'),('cases.js','script')]:
    source=(root/name).read_text()
    assert '</'+tag not in source
    block=f'<{tag} data-inline="{name}">\n{source}\n</{tag}>'
    pattern=f'<{tag} data-inline="{re.escape(name)}">.*?</{tag}>'
    html,count=re.subn(pattern,lambda _:block,html,flags=re.S)
    assert count==1, name
page.write_text(html)
