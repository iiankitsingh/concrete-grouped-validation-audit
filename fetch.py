import hashlib,urllib.request
from pathlib import Path
URL="https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip"
SHA="dad85d14de8aee4e07479daa774e6b569a313715b71a3b92c95a07cf91c2c9a7"
dst=Path(__file__).parent/"data"/"source.zip"
if dst.exists():
    if hashlib.sha256(dst.read_bytes()).hexdigest()!=SHA:raise ValueError("Existing archive differs")
else:
    with urllib.request.urlopen(URL,timeout=120) as r:a=r.read()
    if hashlib.sha256(a).hexdigest()!=SHA:raise ValueError("Source archive differs")
    dst.parent.mkdir(exist_ok=True);dst.write_bytes(a)
print("Official archive hash verified:",SHA)
