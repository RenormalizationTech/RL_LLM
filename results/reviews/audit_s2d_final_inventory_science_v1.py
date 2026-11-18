"""Harmless stdlib inventory counterexample; no product or launch/semantic data."""
import importlib.util,json,os
from pathlib import Path
p=Path('results/reviews/s2d_outer_mechanism_pm_v1.py');s=importlib.util.spec_from_file_location('s2d_inventory_only',p);h=importlib.util.module_from_spec(s);s.loader.exec_module(h)
r=Path('artifacts/judge-fixtures/s2d/science-final-source-review-v1/directory-counterexample');r.mkdir(exist_ok=False)
a=r/'audit';o=r/'output';a.mkdir();o.mkdir()
for i in range(7):(a/f'a{i}').write_bytes(b'x')
for i in range(8):(o/f'f{i}').write_bytes(b'x')
(o/'blobs').mkdir();(o/'blobs'/'one.bin').write_bytes(b'x')
for i in range(240):(o/f'empty{i:03}').mkdir()
owned_a=h.Owned(a,create=False);owned_o=h.Owned(o,create=False)
try:
 af=owned_a.snapshot(contents=True);of=owned_o.snapshot(contents=True)
 formula=len(af)+len(of)+2
 def count(path):return sum(1 for _ in path.rglob('*'))
 actual=count(a)+count(o)+1 # actual receipt file contributes1, root directories excluded.
 assert formula==18 and actual==258 and formula<=256<actual
 print(json.dumps({'scope':'inventory-mechanism only; not a full valid integration output or semantic failure','each_original_helper_snapshot_passes_256_bound':True,'outer_v2_formula':formula,'actual_combined_entries_including_receipt':actual,'extra_empty_directories_not_in_file_refs':240,'all_extra_directory_bytes':0,'actual_launches_or_product_calls':0},sort_keys=True,indent=2))
finally:owned_a.close();owned_o.close()
