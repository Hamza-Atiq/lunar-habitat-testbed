"""Build the static Vercel site from site/final (the artifact sources) into site/vercel.

The artifact files are written without <!doctype>/<head> (the artifact host adds them). For Vercel, each page gets
a real HTML skeleton with charset and viewport. Never copies the paper or page images (IEEE-copyrighted).

python site/build_vercel.py
"""
import pathlib
import re
import shutil

SRC = pathlib.Path(__file__).parent / "final"
OUT = pathlib.Path(__file__).parent / "vercel"
HEAD = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n')


def wrap(html):
    m = re.search(r"</style>", html)
    head, body = html[:m.end()], html[m.end():]                 # title, metas, font links, style -> <head>
    return HEAD + head + "\n</head>\n<body>\n" + body + "\n</body>\n</html>\n"


if OUT.exists():
    shutil.rmtree(OUT)
(OUT / "img").mkdir(parents=True)
for name in ("index.html", "game.html"):
    (OUT / name).write_text(wrap((SRC / name).read_text(encoding="utf-8")), encoding="utf-8")
for f in (SRC / "img").iterdir():
    shutil.copy2(f, OUT / "img" / f.name)
for p in OUT.rglob("*"):
    assert not any(x in p.name.lower() for x in (".pdf", "ieee", "p-0", "p-1")), p
print("built", sorted(str(p.relative_to(OUT)) for p in OUT.rglob("*") if p.is_file()))
