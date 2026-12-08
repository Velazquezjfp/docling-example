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
docling_offline_probe.py - run Docling on a PDF with ALL home caches hidden and the
network blocked, then prove whether the Layout (Heron) and TableFormer models
actually ran, and from which files they were loaded.

What it does
  1. Before importing docling: points HOME, XDG_CACHE_HOME, HF_HOME, TORCH_HOME and the
     docling cache to an EMPTY temp dir, sets HF_HUB_OFFLINE=1 and a dead proxy.
     -> only what is inside your venv (or paths you pass explicitly) can be used.
  2. Turns on DEBUG logging (docling, docling_ibm_models, huggingface_hub, transformers)
     and writes everything to <out>/probe.log.
  3. Hooks:
       - every file open of model weights/configs (Python audit hook)
       - memory-mapped weight files (/proc/self/maps, catches safetensors mmap)
       - huggingface_hub download calls (should be none / fail offline)
       - layout / table model constructors (logs the model folder they use)
  4. Converts the PDF with layout + TableFormer (ACCURATE), docling's own pipeline
     timings enabled, and saves:
       <out>/<name>.docling.json   DoclingDocument (lossless, reload with DoclingDocument.load_from_json)
       <out>/<name>.md             Markdown export
       <out>/layout_clusters.json  raw layout-model detections per page (label, score, bbox)
       <out>/timings.json          per-stage timings (layout, table_structure, ...)
       <out>/evidence.json         files loaded, downloads attempted, verdict
       <out>/probe.log             full DEBUG log

Usage
  python docling_offline_probe.py table.pdf
  python docling_offline_probe.py table.pdf --out probe_out --ocr
  python docling_offline_probe.py table.pdf --artifacts-path .venv/share/docling_models
  python docling_offline_probe.py table.pdf --hf-cache .venv/hf_cache/hub
  python docling_offline_probe.py --scan-only          # just look for model files in the venv

Exit code: 0 = both models ran, 1 = conversion failed, 2 = ran but a model was not confirmed.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time

WEIGHT_EXT = (".safetensors", ".pt", ".pth", ".bin", ".onnx", ".ckpt")
CFG_NAMES = ("tm_config.json", "config.json", "preprocessor_config.json")
MODEL_HINTS = ("heron", "tableformer", "docling-models", "docling-layout", "layout",
               "docling-project", "ds4sd")


# --------------------------------------------------------------------------- args
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pdf", nargs="?", help="PDF with at least one table")
    p.add_argument("--out", default="docling_probe_out", help="output folder (default: %(default)s)")
    p.add_argument("--artifacts-path", help="folder with pre-downloaded docling models "
                   "(the parent of docling-project--docling-models etc.)")
    p.add_argument("--hf-cache", help="use this folder as Hugging Face hub cache "
                   "(e.g. a models--docling-project--* cache shipped inside the venv)")
    p.add_argument("--ocr", action="store_true", help="enable OCR (off by default: OCR needs its own models)")
    p.add_argument("--fast-table", action="store_true", help="TableFormer FAST instead of ACCURATE")
    p.add_argument("--keep-tmp", action="store_true", help="keep the temp HOME for inspection")
    p.add_argument("--scan-only", action="store_true", help="only scan sys.prefix for model files and exit")
    return p.parse_args()


# ---------------------------------------------------------------- isolation (pre-import)
def isolate_environment(args):
    tmp_home = tempfile.mkdtemp(prefix="docling_isolated_home_")
    real_home = os.path.expanduser("~")
    env = {
        "HOME": tmp_home,                                   # Path.home() -> empty dir
        "XDG_CACHE_HOME": os.path.join(tmp_home, ".cache"),
        "HF_HOME": os.path.join(tmp_home, ".cache", "huggingface"),
        "HF_HUB_CACHE": args.hf_cache and os.path.abspath(args.hf_cache)
                        or os.path.join(tmp_home, ".cache", "huggingface", "hub"),
        "TORCH_HOME": os.path.join(tmp_home, ".cache", "torch"),
        "DOCLING_CACHE_DIR": os.path.join(tmp_home, ".cache", "docling"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        # dead proxy: any network attempt fails fast instead of silently downloading
        "HTTP_PROXY": "http://127.0.0.1:9", "HTTPS_PROXY": "http://127.0.0.1:9",
        "http_proxy": "http://127.0.0.1:9", "https_proxy": "http://127.0.0.1:9",
        "NO_PROXY": "", "no_proxy": "",
        "DOCLING_DEBUG_PROFILE_PIPELINE_TIMINGS": "true",
    }
    for var in ("HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE", "DOCLING_ARTIFACTS_PATH",
                "DOCLING_SERVE_ARTIFACTS_PATH"):
        os.environ.pop(var, None)
    os.environ.update(env)
    if args.artifacts_path:
        os.environ["DOCLING_ARTIFACTS_PATH"] = os.path.abspath(args.artifacts_path)
    return tmp_home, real_home


# ------------------------------------------------------------------------- logging
def setup_logging(out_dir):
    import logging
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    fh = logging.FileHandler(os.path.join(out_dir, "probe.log"), mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    root.handlers[:] = [fh, ch]
    for name in ("docling", "docling_ibm_models", "docling_core", "huggingface_hub", "transformers"):
        logging.getLogger(name).setLevel(logging.DEBUG)
    for noisy in ("PIL", "urllib3", "matplotlib", "filelock", "fsspec"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    import warnings
    logging.captureWarnings(True)
    warnings.simplefilter("default")
    return logging.getLogger("probe")


# ------------------------------------------------------------------------ evidence
class Evidence:
    def __init__(self):
        self.opened = {}          # path -> count
        self.downloads = []       # huggingface_hub calls
        self.model_inits = []     # constructor info
        self.errors = []

    def is_model_file(self, path):
        low = path.lower()
        base = os.path.basename(low)
        if base.endswith(WEIGHT_EXT):
            return True
        return base in CFG_NAMES and any(h in low for h in MODEL_HINTS)

    def audit_hook(self, event, args):
        if event == "open" and args and isinstance(args[0], (str, bytes)):
            path = args[0].decode(errors="replace") if isinstance(args[0], bytes) else args[0]
            if self.is_model_file(path):
                path = os.path.realpath(path)
                self.opened[path] = self.opened.get(path, 0) + 1

    def mmapped(self):
        found = set()
        try:
            with open("/proc/self/maps") as fh:
                for line in fh:
                    parts = line.split(None, 5)
                    if len(parts) == 6:
                        p = parts[5].strip()
                        if p.lower().endswith(WEIGHT_EXT):
                            found.add(os.path.realpath(p))
        except OSError:
            pass
        return sorted(found)


def install_hooks(ev, log):
    sys.addaudithook(ev.audit_hook)

    # 1) huggingface_hub download functions (docling imports them inside functions,
    #    so patching the module attribute is enough)
    try:
        import huggingface_hub as hfh
        for fname in ("snapshot_download", "hf_hub_download"):
            orig = getattr(hfh, fname, None)
            if orig is None:
                continue

            def make(orig, fname):
                def wrapper(*a, **kw):
                    repo = kw.get("repo_id") or (a[0] if a else None)
                    rec = {"func": fname, "repo_id": repo, "kwargs": {k: str(v) for k, v in kw.items()}}
                    log.warning("HF %s(repo_id=%s) called -> would download/look up in cache", fname, repo)
                    try:
                        res = orig(*a, **kw)
                        rec["result"] = str(res)
                        log.warning("HF %s returned %s", fname, res)
                        return res
                    except Exception as e:  # noqa
                        rec["error"] = "%s: %s" % (type(e).__name__, e)
                        log.error("HF %s FAILED: %s", fname, rec["error"])
                        raise
                    finally:
                        ev.downloads.append(rec)
                return wrapper
            setattr(hfh, fname, make(orig, fname))
    except ImportError:
        log.info("huggingface_hub not importable - skipping download hooks")

    # 2) model constructors (module paths differ between docling versions)
    candidates = [
        ("layout", "docling.models.stages.layout.layout_object_detection_model", "LayoutObjectDetectionModel"),
        ("layout", "docling.models.stages.layout.layout_model", "LayoutModel"),
        ("layout", "docling.models.layout_model", "LayoutModel"),                     # older docling
        ("table", "docling.models.stages.table_structure.table_structure_model", "TableStructureModel"),
        ("table", "docling.models.stages.table_structure.table_structure_model_v2", "TableStructureModelV2"),
        ("table", "docling.models.table_structure_model", "TableStructureModel"),     # older docling
    ]
    import importlib
    for kind, mod, cls_name in candidates:
        try:
            cls = getattr(importlib.import_module(mod), cls_name)
        except Exception:
            continue
        if "__init__" not in cls.__dict__ or getattr(cls.__init__, "_probe", False):
            continue
        orig_init = cls.__init__

        def make_init(orig_init, kind, cls_name):
            def __init__(self, *a, **kw):
                ap = kw.get("artifacts_path", None)
                if ap is None:
                    ap = next((x for x in a if x is None or hasattr(x, "joinpath")), None)
                log.info("INIT %s (%s) artifacts_path=%s", cls_name, kind, ap)
                t0 = time.time()
                orig_init(self, *a, **kw)
                info = {"kind": kind, "class": cls_name, "artifacts_path": str(ap),
                        "init_seconds": round(time.time() - t0, 2),
                        "enabled": getattr(self, "enabled", True), "paths": collect_paths(self)}
                ev.model_inits.append(info)
                log.info("INIT %s done in %.2fs, model paths: %s", cls_name, info["init_seconds"], info["paths"])
            __init__._probe = True
            return __init__
        cls.__init__ = make_init(orig_init, kind, cls_name)


def collect_paths(obj, depth=0, seen=None):
    """Find attributes that look like model folders/files (incl. nested engine objects)."""
    seen = seen if seen is not None else set()
    out = []
    if depth > 2 or id(obj) in seen:
        return out
    seen.add(id(obj))
    attrs = getattr(obj, "__dict__", {})
    for k, v in list(attrs.items()):
        if hasattr(v, "joinpath") or (isinstance(v, str) and "/" in v and len(v) < 400):
            out.append("%s=%s" % (k, v))
        elif isinstance(v, dict) and k in ("tm_config",):
            sd = v.get("model", {}).get("save_dir")
            if sd:
                out.append("tm_config.model.save_dir=%s" % sd)
        elif hasattr(v, "__dict__") and not isinstance(v, type) and depth < 2 \
                and type(v).__module__.split(".")[0] in ("docling", "docling_ibm_models"):
            out.extend(collect_paths(v, depth + 1, seen))
    return out


# ------------------------------------------------------------------------ scanning
def scan_prefix(prefix):
    hits = []
    for dp, dn, fn in os.walk(prefix):
        for f in fn:
            low = os.path.join(dp, f).lower()
            if f.lower().endswith(WEIGHT_EXT) and any(h in low for h in MODEL_HINTS):
                hits.append(os.path.join(dp, f))
            elif f in ("tm_config.json", "preprocessor_config.json"):
                hits.append(os.path.join(dp, f))
    return hits


# ---------------------------------------------------------------------------- main
def main():
    args = parse_args()

    if args.scan_only:
        print("Scanning %s for docling model files ..." % sys.prefix)
        hits = scan_prefix(sys.prefix)
        for h in hits:
            print("  %8.1f MB  %s" % (os.path.getsize(h) / 1e6, h))
        print("%d files found." % len(hits) if hits else "Nothing found inside the venv.")
        return 0

    if not args.pdf or not os.path.isfile(args.pdf):
        sys.exit("Give a PDF path (one that contains a table).")

    pdf = os.path.abspath(args.pdf)
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    tmp_home, real_home = isolate_environment(args)       # MUST happen before importing docling
    log = setup_logging(out_dir)
    log.info("Python      : %s", sys.executable)
    log.info("venv prefix : %s", sys.prefix)
    log.info("real HOME   : %s (hidden)", real_home)
    log.info("isolated HOME: %s", tmp_home)
    log.info("HF_HUB_CACHE: %s | OFFLINE=%s | DOCLING_ARTIFACTS_PATH=%s",
             os.environ["HF_HUB_CACHE"], os.environ["HF_HUB_OFFLINE"],
             os.environ.get("DOCLING_ARTIFACTS_PATH"))

    ev = Evidence()
    install_hooks(ev, log)

    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.datamodel.settings import settings
    from docling.document_converter import DocumentConverter, PdfFormatOption
    try:
        from importlib.metadata import version
        log.info("docling %s | docling-ibm-models %s | docling-core %s",
                 version("docling") if _has("docling") else version("docling-slim"),
                 _ver("docling-ibm-models"), _ver("docling-core"))
    except Exception:
        pass

    settings.debug.profile_pipeline_timings = True
    try:
        log.info("docling settings.cache_dir = %s", settings.cache_dir)
    except Exception:
        pass

    opts = PdfPipelineOptions()
    opts.do_ocr = args.ocr
    opts.do_table_structure = True
    if args.artifacts_path:
        opts.artifacts_path = os.path.abspath(args.artifacts_path)
    try:
        from docling.datamodel.pipeline_options import TableFormerMode
        opts.table_structure_options.mode = TableFormerMode.FAST if args.fast_table else TableFormerMode.ACCURATE
        opts.table_structure_options.do_cell_matching = True
    except Exception as e:
        log.debug("could not set TableFormer mode: %s", e)
    log.info("Pipeline options: do_ocr=%s do_table_structure=%s artifacts_path=%s",
             opts.do_ocr, opts.do_table_structure, opts.artifacts_path)

    converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})

    result, status = None, "NOT_RUN"
    t0 = time.time()
    try:
        log.info("Converting %s ...", pdf)
        result = converter.convert(pdf)
        status = str(getattr(result, "status", "unknown"))
        log.info("Conversion status: %s (%.1fs)", status, time.time() - t0)
        for err in getattr(result, "errors", []) or []:
            log.error("pipeline error: %s", err)
            ev.errors.append(str(err))
    except Exception as e:
        status = "EXCEPTION"
        ev.errors.append("%s: %s" % (type(e).__name__, e))
        log.exception("Conversion FAILED - most likely the models are not available offline")

    mmapped = ev.mmapped()
    name = os.path.splitext(os.path.basename(pdf))[0]

    # ------------------------------------------------------------ outputs
    timings, layout_pages, n_clusters, n_tables, table_shapes = {}, [], 0, 0, []
    if result is not None:
        doc = result.document
        doc.save_as_json(os.path.join(out_dir, name + ".docling.json"))
        try:
            doc.save_as_markdown(os.path.join(out_dir, name + ".md"))
        except Exception:
            with open(os.path.join(out_dir, name + ".md"), "w") as fh:
                fh.write(doc.export_to_markdown())
        n_tables = len(doc.tables)
        for t in doc.tables:
            d = t.data
            table_shapes.append({"rows": d.num_rows, "cols": d.num_cols, "cells": len(d.table_cells)})

        for k, item in (getattr(result, "timings", {}) or {}).items():
            times = list(getattr(item, "times", []) or [])
            timings[k] = {"count": getattr(item, "count", len(times)), "total_s": round(sum(times), 3)}
        with open(os.path.join(out_dir, "timings.json"), "w") as fh:
            json.dump(timings, fh, indent=2)

        for page in getattr(result, "pages", []) or []:
            lp = getattr(getattr(page, "predictions", None), "layout", None)
            clusters = getattr(lp, "clusters", None) or []
            n_clusters += len(clusters)
            layout_pages.append({"page_no": page.page_no, "clusters": [
                {"label": str(getattr(c.label, "value", c.label)), "confidence": round(float(c.confidence), 4),
                 "bbox": [round(v, 1) for v in c.bbox.as_tuple()]} for c in clusters]})
        with open(os.path.join(out_dir, "layout_clusters.json"), "w") as fh:
            json.dump(layout_pages, fh, indent=2)

    files = sorted(set(ev.opened) | set(mmapped))
    in_venv = [f for f in files if f.startswith(os.path.realpath(sys.prefix))]
    layout_files = [f for f in files if "layout" in f.lower() or "heron" in f.lower()]
    table_files = [f for f in files if "tableformer" in f.lower()]

    layout_ran = timings.get("layout", {}).get("count", 0) > 0 or n_clusters > 0
    table_ran = timings.get("table_structure", {}).get("count", 0) > 0
    successful_downloads = [d for d in ev.downloads if "result" in d]

    verdict = {
        "status": status,
        "layout_model_ran": layout_ran,
        "layout_detections": n_clusters,
        "tableformer_ran": table_ran,
        "tables_in_document": n_tables,
        "table_shapes": table_shapes,
        "layout_weight_files": layout_files,
        "tableformer_weight_files": table_files,
        "model_files_inside_venv": in_venv,
        "hf_download_calls": ev.downloads,
        "model_constructors": ev.model_inits,
        "errors": ev.errors,
        "pipeline_timings": timings,
        "all_model_files_touched": files,
        "env": {k: os.environ.get(k) for k in ("HOME", "HF_HUB_CACHE", "HF_HUB_OFFLINE", "DOCLING_ARTIFACTS_PATH")},
    }
    with open(os.path.join(out_dir, "evidence.json"), "w") as fh:
        json.dump(verdict, fh, indent=2, default=str)

    # ------------------------------------------------------------ summary
    print("\n" + "=" * 78)
    print("SUMMARY  (full log: %s)" % os.path.join(out_dir, "probe.log"))
    print("=" * 78)
    print("Conversion status   :", status)
    print("Layout model ran    :", "YES" if layout_ran else "NO",
          "| detections=%d | timing=%s" % (n_clusters, timings.get("layout")))
    print("TableFormer ran     :", "YES" if table_ran else "NO",
          "| tables in doc=%d | timing=%s" % (n_tables, timings.get("table_structure")))
    for s in table_shapes:
        print("    table %dx%d (%d cells)" % (s["rows"], s["cols"], s["cells"]))
    print("Model files loaded  :")
    for f in files:
        size = os.path.getsize(f) / 1e6 if os.path.exists(f) else -1
        flag = "VENV" if f in in_venv else ("TMP " if f.startswith(tmp_home) else "EXT ")
        print("   [%s] %8.1f MB  %s" % (flag, size, f))
    if not files:
        print("   (none)")
    print("HF hub calls        : %d (%d succeeded)" % (len(ev.downloads), len(successful_downloads)))
    for d in ev.downloads:
        print("   %s %s -> %s" % (d["func"], d["repo_id"], d.get("result") or d.get("error")))
    if ev.errors:
        print("Errors              :")
        for e in ev.errors:
            print("  ", e[:300])
    print("Outputs in          :", out_dir)
    print("=" * 78)

    if not args.keep_tmp:
        shutil.rmtree(tmp_home, ignore_errors=True)

    if result is None:
        print("\n-> Models were NOT available from the venv alone (home caches hidden, network blocked).")
        print("   Try:  python %s --scan-only   to see if weights exist somewhere in the venv," % sys.argv[0])
        print("   then pass that folder with --artifacts-path or --hf-cache.")
        return 1
    return 0 if (layout_ran and table_ran) else 2


def _has(dist):
    try:
        from importlib.metadata import version
        version(dist)
        return True
    except Exception:
        return False


def _ver(dist):
    try:
        from importlib.metadata import version
        return version(dist)
    except Exception:
        return "n/a"


if __name__ == "__main__":
    sys.exit(main())
