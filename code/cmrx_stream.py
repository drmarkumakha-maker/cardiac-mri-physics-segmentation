"""Stream the CMRxRecon 2023 challenge archive (61 parts x 8.6 GB, ~520 GB) through tar and keep only
what the study needs: single-coil, fully sampled T1/T2 mapping k-space and CSVs, and the expert masks
(SegmentROI) for cine and mapping, training set only. Each part is deleted once it has been read.

Run in Colab with:  %run /content/drive/MyDrive/cmrx_physics_study/cmrx_stream.py
You type your Synapse token when asked; it is not stored. If the session dies, rerun from the start
(a gzip stream cannot resume part-way).
"""
import getpass, os, queue, shutil, subprocess, sys, threading, time
import synapseclient

PARTS_PARENT = "syn53192104"            # ChallengeData_ folder: ChallengeData.tar.gz-part-00 .. -60
LOCAL = "/content/cmrx_local"
DATA, TMP = LOCAL + "/data", LOCAL + "/parts"
KEEP = ["*SingleCoil/Mapping/TrainingSet/FullSample/*",
        "*SingleCoil/Mapping/TrainingSet/SegmentROI/*",
        "*SingleCoil/Cine/TrainingSet/SegmentROI/*",
        "*irectory*"]
EXCLUDE = ["*cine_lax*", "*.jpg"]      # jpg previews in SegmentROI are not needed
os.makedirs(DATA, exist_ok=True)
os.makedirs(TMP, exist_ok=True)

syn = synapseclient.Synapse()
syn.login(authToken=getpass.getpass("Synapse personal access token: "), silent=True)
parts = sorted((c for c in syn.getChildren(PARTS_PARENT, includeTypes=["file"])
                if ".tar.gz-part-" in c["name"]), key=lambda c: c["name"])
print(len(parts), "parts; disk free", round(shutil.disk_usage("/content").free / 1e9), "GB", flush=True)

q = queue.Queue(maxsize=1)   # at most ~3 parts on disk: downloading, queued, being read


def fetch():
    for c in parts:
        for attempt in range(3):
            try:
                e = syn.get(c["id"], downloadLocation=TMP, ifcollision="overwrite.local")
                q.put((c["name"], e.path))
                break
            except Exception as ex:  # noqa: BLE001 - retried, then reported
                print("retry", c["name"], ex, flush=True)
                time.sleep(30)
        else:
            q.put((c["name"], None))
            return
    q.put(None)


threading.Thread(target=fetch, daemon=True).start()
cmd = ["tar", "-xzf", "-", "-C", DATA, "--wildcards"]
for x in EXCLUDE:
    cmd += ["--exclude", x]
tar = subprocess.Popen(cmd + KEEP, stdin=subprocess.PIPE)
t0, done = time.time(), 0
while True:
    item = q.get()
    if item is None:
        break
    name, path = item
    if path is None:
        tar.kill()
        raise SystemExit("download failed after 3 tries: " + name)
    with open(path, "rb") as fh:
        shutil.copyfileobj(fh, tar.stdin, 1 << 24)
    os.remove(path)
    done += 1
    print(f"{done}/{len(parts)} {name} read; {(time.time() - t0) / 60:.0f} min; "
          f"disk free {shutil.disk_usage('/content').free / 1e9:.0f} GB", flush=True)
tar.stdin.close()
rc = tar.wait()
print("tar exit code", rc, "(2 can mean a keep-pattern matched nothing)")
kept = [os.path.join(r, f) for r, _, fs in os.walk(DATA) for f in fs]
print(len(kept), "files kept,", round(sum(os.path.getsize(p) for p in kept) / 1e9, 1), "GB")
for key in ("T1map.mat", "T2map.mat", "T1map.csv", "label", "forlabel"):
    print(f"  {key}: {sum(key in os.path.basename(p) for p in kept)}")
print(f"total time {(time.time() - t0) / 60:.0f} min", flush=True)

# ---- keep a copy of the kept subset in Drive, so a dropped session does not cost another download
DRIVE = "/content/drive/MyDrive/cmrx_physics_study"
size = sum(os.path.getsize(p) for p in kept)
if shutil.disk_usage(DRIVE).free > size * 1.2:
    subprocess.run(["tar", "-cf", DRIVE + "/cmrx_challenge_subset.tar", "-C", DATA, "."], check=True)
    print("subset saved to Drive:", DRIVE + "/cmrx_challenge_subset.tar", flush=True)
else:
    print("NOT saved to Drive: not enough free space", flush=True)

# ---- step 01 straight away (no idle gap), then copy its outputs to Drive
CODE = "/content/cmrx_code"
shutil.rmtree(CODE, ignore_errors=True)
subprocess.run(["unzip", "-o", "-q", DRIVE + "/cmrx_code.zip", "-d", CODE], check=True)
r = subprocess.run([sys.executable, "cmrx_01_prepare.py"], cwd=CODE, env=dict(os.environ, CMRX_ROOT=LOCAL),
                   capture_output=True, text=True)
print(r.stdout[-6000:], r.stderr[-3000:], flush=True)
if os.path.isdir(LOCAL + "/work"):
    shutil.copytree(LOCAL + "/work", DRIVE + "/work", dirs_exist_ok=True)
    print("step 01 outputs copied to", DRIVE + "/work", flush=True)
