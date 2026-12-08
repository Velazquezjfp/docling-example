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
