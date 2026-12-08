# 1
source .venv/bin/activate
pip install <your-package>

# Python script (searches venv + HF cache + docling cache)
python3 find_docling_models.py

# Did the wheel itself ship weights? (replace with real package names)
pip show -f docling docling-ibm-models <your-bundle> | grep -iE 'safetensors|\.pt$|\.onnx|heron|tableformer'

# Raw find over the venv
find .venv -type f \( -iname '*.safetensors' -o -iname '*.pt' -o -iname '*.onnx' -o -iname '*.pth' \) -exec ls -lh {} \;
find .venv ~/.cache -iname '*heron*' -o -iname '*tableformer*' 2>/dev/null

# Where docling will look
env | grep -iE 'docling|hf_|huggingface|transformers'
grep -rn "DOCLING_ARTIFACTS_PATH\|artifacts_path" .venv/lib/python3*/site-packages/docling/datamodel/settings.py

#2
IMG=quay.io/docling-project/docling-serve:latest   # or your image/tag

# Env vars & build history (shows if a "models download" step was baked in)
podman image inspect $IMG --format '{{range .Config.Env}}{{println .}}{{end}}' | grep -iE 'docling|hf|artifacts'
podman history --no-trunc $IMG | grep -iE 'download|models|docling-tools'

# Run the same script inside the image (:Z is needed for SELinux on CentOS)
podman run --rm -v "$PWD/find_docling_models.py:/tmp/f.py:Z" \
  --entrypoint python3 $IMG /tmp/f.py /opt /usr

# Or plain find, without the script
podman run --rm --entrypoint /bin/sh $IMG -c \
  "find / -xdev \( -iname '*heron*' -o -iname '*tableformer*' -o -iname '*.safetensors' \) 2>/dev/null | xargs -r ls -lh"

  #3
  podman unshare sh -c 'M=$(podman image mount '"$IMG"'); find "$M" -iname "*heron*" -o -iname "*tableformer*"; podman image unmount '"$IMG"
# or: podman save $IMG -o img.tar && tar -tvf img.tar   (then list each layer tar for *.safetensors)


-------------------------------------------------------
#!/usr/bin/env python3
"""
docling_venv_only.py - convert a PDF with Docling using ONLY what is inside the venv.

- Uses the package's own defaults (no pipeline options forced), so a custom docling
  build behaves the way its author configured it (OCR engine, table model, ...).
- Isolation: HOME and all caches -> empty temp dir. Network is BLOCKED and every attempt
  is logged with the target host and the library code that tried it.
- Records every model file opened or memory-mapped (.safetensors .onnx .pt .bin ...)
  and tags where it came from: VENV / HOME (your real home) / OTHER.
- Saves <out>/<name>.docling.json, <name>.md, report.json, run.log

Usage:
  python docling_venv_only.py file.pdf
  python docling_venv_only.py file.pdf --out out_dir
  python docling_venv_only.py file.pdf --no-isolate     # compare with normal behaviour
"""
import argparse, json, os, sys, tempfile, time

MODEL_EXT = (".safetensors", ".onnx", ".pt", ".pth", ".bin", ".ckpt", ".pdparams", ".pkl")
CFG = ("tm_config.json", "config.json", "preprocessor_config.json", "config.yaml", "default_models.yaml")

ap = argparse.ArgumentParser()
ap.add_argument("pdf")
ap.add_argument("--out", default="docling_venv_out")
ap.add_argument("--no-isolate", action="store_true")
args = ap.parse_args()

pdf = os.path.abspath(args.pdf)
out = os.path.abspath(args.out)
os.makedirs(out, exist_ok=True)
real_home = os.path.realpath(os.path.expanduser("~"))
venv = os.path.realpath(sys.prefix)

# ---- isolation: must happen BEFORE importing docling -------------------------------
tmp_home = None
if not args.no_isolate:
    tmp_home = tempfile.mkdtemp(prefix="docling_iso_")
    c = os.path.join(tmp_home, ".cache")
    for k in ("HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE", "DOCLING_ARTIFACTS_PATH",
              "DOCLING_SERVE_ARTIFACTS_PATH"):
        os.environ.pop(k, None)
    os.environ.update({
        "HOME": tmp_home, "XDG_CACHE_HOME": c,
        "HF_HOME": os.path.join(c, "huggingface"), "TORCH_HOME": os.path.join(c, "torch"),
        "DOCLING_CACHE_DIR": os.path.join(c, "docling"),
        "MODELSCOPE_CACHE": os.path.join(c, "modelscope"),
    })
    # No HF_HUB_OFFLINE on purpose: libraries should TRY to go online so we can see it.
    # The network is blocked by the audit hook below, which logs host + calling code.
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HTTP_PROXY", "HTTPS_PROXY",
              "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
        os.environ.pop(k, None)

# ---- logging -----------------------------------------------------------------------
import logging
logging.basicConfig(level=logging.DEBUG, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                    handlers=[logging.FileHandler(os.path.join(out, "run.log"), mode="w")])
console = logging.StreamHandler(sys.stdout)
console.setLevel(logging.INFO)
logging.getLogger().addHandler(console)
for n in ("PIL", "urllib3", "matplotlib", "filelock", "fsspec", "httpcore", "httpx"):
    logging.getLogger(n).setLevel(logging.WARNING)
log = logging.getLogger("probe")

# ---- record model files opened (Python opens) --------------------------------------
opened, home_reads, net_attempts = {}, set(), []
LOCAL = ("localhost", "127.0.0.1", "::1", "0.0.0.0", "")

def caller():
    """First stack frame outside this script and the stdlib -> which library asked."""
    import traceback
    frames = traceback.extract_stack()[:-3]
    plumbing = ("httpx", "httpcore", "urllib3", "requests", "anyio", "h11", "h2", "certifi",
                "huggingface_hub/utils", "tenacity")
    lib = [f for f in frames if "site-packages" in f.filename
           and not any("site-packages/" + p in f.filename for p in plumbing)]
    f = lib[-1] if lib else (frames[-1] if frames else None)
    chain = [os.path.basename(x.filename) + ":" + x.name for x in lib[-6:]]
    return ("%s:%s" % (f.filename.split("site-packages/")[-1], f.lineno) if f else "?"), chain

def hook(event, a):
    if not args.no_isolate and event in ("socket.getaddrinfo", "socket.connect"):
        if event == "socket.getaddrinfo":
            host = a[0].decode() if isinstance(a[0], bytes) else str(a[0])
        else:
            addr = a[1]
            if not isinstance(addr, tuple):          # AF_UNIX sockets: allowed
                return
            host = str(addr[0])
        if host in LOCAL:
            return
        where_, chain = caller()
        net_attempts.append({"event": event, "host": host, "caller": where_, "stack": chain})
        logging.getLogger("probe.net").warning("NETWORK ATTEMPT BLOCKED -> %s  (from %s)", host, where_)
        raise OSError("network blocked by docling_venv_only.py (host %s)" % host)
    if event == "open" and a and isinstance(a[0], str):
        p = a[0]
        low = p.lower()
        if low.endswith(MODEL_EXT) or os.path.basename(low) in CFG:
            rp = os.path.realpath(p)
            opened[rp] = opened.get(rp, 0) + 1
        if tmp_home and os.path.isabs(p) and os.path.realpath(p).startswith(real_home + os.sep) \
                and not os.path.realpath(p).startswith(venv):
            home_reads.add(os.path.realpath(p))          # hard-coded path into your real home
sys.addaudithook(hook)

def mmapped():
    s = set()
    try:
        for line in open("/proc/self/maps"):
            parts = line.split(None, 5)
            if len(parts) == 6 and parts[5].strip().lower().endswith(MODEL_EXT):
                s.add(os.path.realpath(parts[5].strip()))
    except OSError:
        pass
    return s

def where(p):
    if p.startswith(venv + os.sep): return "VENV"
    if tmp_home and p.startswith(os.path.realpath(tmp_home)): return "TMP"
    if p.startswith(real_home + os.sep): return "HOME"
    return "OTHER"

# ---- run ---------------------------------------------------------------------------
log.info("python=%s  venv=%s  isolated=%s", sys.executable, venv, not args.no_isolate)
from docling.datamodel.settings import settings
settings.debug.profile_pipeline_timings = True
from docling.document_converter import DocumentConverter

status, err, result = "EXCEPTION", None, None
t0 = time.time()
try:
    result = DocumentConverter().convert(pdf)          # package defaults, nothing forced
    status = str(result.status)
except Exception as e:
    err = "%s: %s" % (type(e).__name__, e)
    log.exception("conversion failed")
secs = round(time.time() - t0, 1)

files = sorted(set(opened) | mmapped())
timings, tables = {}, []
if result is not None:
    name = os.path.splitext(os.path.basename(pdf))[0]
    result.document.save_as_json(os.path.join(out, name + ".docling.json"))
    with open(os.path.join(out, name + ".md"), "w") as fh:
        fh.write(result.document.export_to_markdown())
    for k, v in (result.timings or {}).items():
        timings[k] = {"count": v.count, "total_s": round(sum(v.times), 3)}
    tables = ["%dx%d" % (t.data.num_rows, t.data.num_cols) for t in result.document.tables]

report = {"status": status, "seconds": secs, "error": err, "isolated": not args.no_isolate,
          "stages_ran": timings, "tables": tables,
          "model_files": [{"where": where(f), "path": f} for f in files],
          "network_attempts": net_attempts,
          "reads_into_real_home": sorted(home_reads)}
json.dump(report, open(os.path.join(out, "report.json"), "w"), indent=2)

print("\n" + "=" * 70)
print("status   : %s (%ss)%s" % (status, secs, "  " + err[:200] if err else ""))
print("stages   : " + (", ".join("%s x%d" % (k, v["count"]) for k, v in timings.items() if v["count"]) or "-"))
print("tables   : %s" % (", ".join(tables) or "none"))
print("models   :")
for f in files:
    print("   [%-5s] %9.1f MB  %s" % (where(f), os.path.getsize(f) / 1e6 if os.path.exists(f) else -1, f))
if not files:
    print("   (no model files seen)")
print("network  : %d blocked attempt(s)" % len(net_attempts))
seen = set()
for n in net_attempts:
    key = (n["host"], n["caller"])
    if key not in seen:
        seen.add(key)
        print("   -> %-30s from %s" % (n["host"], n["caller"]))
        print("      call chain: %s" % " > ".join(n["stack"]))
if home_reads:
    print("WARNING  : package read files from your real home despite isolation:")
    for p in sorted(home_reads)[:20]:
        print("   " + p)
print("output   : %s" % out)
print("=" * 70)
sys.exit(0 if result is not None else 1)
