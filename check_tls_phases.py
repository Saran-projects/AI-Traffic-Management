# check_tls_phases.py
import xml.etree.ElementTree as ET
from pathlib import Path

cfg = Path("sumo_example/tls.add.xml")
if not cfg.exists():
    print("tls.add.xml not found at sumo_example/tls.add.xml")
    raise SystemExit(1)

tree = ET.parse(cfg)
root = tree.getroot()

print("Inspecting tlLogic entries in tls.add.xml\n")
for tl in root.findall(".//tlLogic"):
    tid = tl.get("id")
    program = tl.get("programID") or "unspecified"
    phases = tl.findall("phase")
    if not phases:
        print(f" - TLS '{tid}': no <phase> entries found")
        continue
    lengths = [len(p.get("state","")) for p in phases]
    unique_lengths = sorted(set(lengths))
    print(f" - TLS '{tid}' program '{program}': {len(phases)} phases, phase lengths = {lengths}")
    if len(unique_lengths) != 1:
        print(f"   >>> MISMATCH: phases have differing lengths: {unique_lengths}")
    else:
        print(f"   OK: all phases have same length {unique_lengths[0]}")
print("\nDone. If you see 'MISMATCH' for any TLS, open tls.add.xml and make all <phase state=...> strings the same length.")
