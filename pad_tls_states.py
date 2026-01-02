# pad_tls_states.py  -- USE WITH CAUTION (creates backup)
from pathlib import Path
import xml.etree.ElementTree as ET
p = Path("sumo_example/tls.add.xml")
if not p.exists():
    print("tls.add.xml not found")
    raise SystemExit(1)

bak = p.with_suffix(".bak.xml")
p.replace(bak)  # move original to backup
tree = ET.parse(bak)
root = tree.getroot()

changed = False
for tl in root.findall(".//tlLogic"):
    phases = tl.findall("phase")
    if not phases:
        continue
    maxlen = max(len(p.get("state","")) for p in phases)
    for ph in phases:
        s = ph.get("state","")
        if len(s) < maxlen:
            ph.set("state", s + "r"*(maxlen - len(s)))
            changed = True
            print(f"Padded tlLogic '{tl.get('id')}' phase from '{s}' to '{ph.get('state')}'")

if changed:
    tree.write(p, encoding="utf-8", xml_declaration=True)
    print("Patched tls.add.xml and original saved as", bak)
else:
    print("No changes needed; all phases already same length.")
