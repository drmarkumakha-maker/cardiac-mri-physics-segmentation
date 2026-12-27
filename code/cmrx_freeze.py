"""Freeze the protocol after step 01 and before step 02.

Hashes the config, every script, the protocol PDF and the step-01 outputs that fix the
design (split, parameters, slice arrays). Email freeze_record.json to the supervisors
(and deposit it on OSF if possible) before running step 02.
"""
import datetime, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cmrx_config as C
import cmrx_lib as L

if C.TAU is None:
    raise SystemExit("Set TAU in cmrx_config.py to the thesis Eq. 3.7 value before freezing.")
if not os.path.exists(C.PROTOCOL_PDF):
    raise SystemExit(f"Export the protocol doc to PDF and save it as {C.PROTOCOL_PDF}.")

hashes = {name: L.sha256(os.path.join(L.code_dir(), name)) for name in L.FROZEN_FILES}
hashes["protocol.pdf"] = L.sha256(C.PROTOCOL_PDF)
for name in ("split.json", "tissue_params.csv", "cine_slices.npz", "flow.json"):
    hashes[name] = L.sha256(os.path.join(C.WORK, name))
rec = {"frozen_at_utc": datetime.datetime.utcnow().isoformat(timespec="seconds"), "hashes": hashes,
       "tau": C.TAU, "flow": L.load_json(os.path.join(C.WORK, "flow.json"))}
path = os.path.join(C.WORK, "freeze_record.json")
if os.path.exists(path):
    raise SystemExit("freeze_record.json already exists. A re-freeze is a deviation: log it and "
                     "rename the old record first.")
L.save_json(rec, path)
print("Frozen. Send this file to your supervisors now:", path)
