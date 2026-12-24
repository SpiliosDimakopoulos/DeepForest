"""Do published DeepForest CropModel checkpoints give the same logits in transformers' ResNet?"""
import glob, json, os, re, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
import pandas as pd, torch, torchvision, transformers, deepforest
from PIL import Image
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import ResNetConfig, ResNetForImageClassification
from deepforest.model import CropModel, create_crop_backbone

REPOS = ["cropmodel-deadtrees", "cropmodel-tree-species", "cropmodel-tree-genus",
         "cropmodel-neon-resnet18-species", "cropmodel-neon-resnet18-genus",
         "everglades-bird-species-detector"]
WHAT = sys.argv[1] if len(sys.argv) > 1 else "all"  # one repo name, "base" or "all"
if WHAT != "all":
    REPOS = [r for r in REPOS if r == WHAT]
CFG = {"resnet18": dict(layer_type="basic", depths=[2, 2, 2, 2], hidden_sizes=[64, 128, 256, 512]),
       "resnet50": dict(layer_type="bottleneck", depths=[3, 4, 6, 3], hidden_sizes=[256, 512, 1024, 2048])}

def rename(k):
    k = re.sub(r"^conv1\.", "resnet.embedder.embedder.convolution.", k)
    k = re.sub(r"^bn1\.", "resnet.embedder.embedder.normalization.", k)
    k = re.sub(r"^fc\.", "classifier.1.", k)
    m = re.match(r"layer(\d)\.(\d+)\.(.*)", k)
    if m:
        s, b, r = int(m[1]) - 1, m[2], m[3]
        r = re.sub(r"^conv(\d)\.", lambda x: f"layer.{int(x[1])-1}.convolution.", r)
        r = re.sub(r"^bn(\d)\.", lambda x: f"layer.{int(x[1])-1}.normalization.", r)
        r = r.replace("downsample.0.", "shortcut.convolution.").replace("downsample.1.", "shortcut.normalization.")
        k = f"resnet.encoder.stages.{s}.layers.{b}.{r}"
    return k

def hf_model(arch, sd):
    n = sd["fc.weight"].shape[0]
    m = ResNetForImageClassification(ResNetConfig(embedding_size=64, num_labels=n, **CFG[arch]))
    m.load_state_dict({rename(k): v for k, v in sd.items()}, strict=True)
    return m.eval()

def crops(limit=256):
    d = os.path.join(os.path.dirname(deepforest.__file__), "data"); out = []
    for c in sorted(glob.glob(d + "/*.csv")):
        try: df = pd.read_csv(c)
        except Exception: continue
        if not {"image_path", "xmin", "ymin", "xmax", "ymax"} <= set(df.columns): continue
        for p, g in df.groupby("image_path"):
            f = os.path.join(d, os.path.basename(str(p)))
            if not os.path.exists(f): continue
            try: im = Image.open(f).convert("RGB")
            except Exception: continue
            for r in g.dropna(subset=["xmin"]).head(40).itertuples():
                if r.xmax - r.xmin >= 4 and r.ymax - r.ymin >= 4:
                    out.append((os.path.basename(f), im.crop((r.xmin, r.ymin, r.xmax, r.ymax))))
    step = max(1, len(out) // limit)
    return out[::step][:limit]

@torch.inference_mode()
def logits(m, x):
    o = torch.cat([getattr(y, "logits", y) for y in (m(b) for b in x.split(32))])
    return o

print("deepforest", deepforest.__version__, "torch", torch.__version__, "torchvision", torchvision.__version__, "transformers", transformers.__version__)
cs = crops(128); print("crops", len(cs), "from", len({a for a, _ in cs}), "images")
with ThreadPoolExecutor(max(1, len(REPOS))) as ex:
    dirs = dict(zip(REPOS, ex.map(lambda r: snapshot_download("weecology/" + r, allow_patterns=["*.json", "*.safetensors"]), REPOS)))
for repo, d in dirs.items():
    try:
        sd = load_file(d + "/model.safetensors")
        try:
            cm = CropModel.from_pretrained("weecology/" + repo); how = "from_pretrained"
        except Exception as e:
            print(repo, "from_pretrained failed:", type(e).__name__, str(e)[:200]); cm = CropModel(); how = "manual"
        core = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
        arch = "resnet50" if "layer1.0.conv3.weight" in core else "resnet18"
        tv = create_crop_backbone(arch, core["fc.weight"].shape[0], pretrained=False); tv.load_state_dict(core, strict=True); tv.eval()
        hf = hf_model(arch, core)
        with tempfile.TemporaryDirectory() as t:
            hf.save_pretrained(t); hf2 = ResNetForImageClassification.from_pretrained(t).eval()
        tf = cm.get_transform(augmentations=None); x = torch.stack([tf(c) for _, c in cs])
        a, b, c = logits(tv, x), logits(hf, x), logits(hf2, x)
        bad = dict(core)  # control: swap two same-shaped convs, must be detected
        k1, k2 = "layer2.1.conv1.weight", "layer2.1.conv2.weight"
        if arch == "resnet50": k1, k2 = "layer2.1.conv2.weight", "layer2.2.conv2.weight"
        bad[k1], bad[k2] = core[k2], core[k1]
        z = logits(hf_model(arch, bad), x)
        print(json.dumps(dict(repo=repo, load=how, arch=arch, classes=a.shape[1], tensors=len(core), logit_absmax=round(a.abs().max().item(), 3),
              max_diff=(a - b).abs().max().item(), reload_max_diff=(a - c).abs().max().item(),
              same_label=(a.argmax(1) == b.argmax(1)).float().mean().item(), distinct_labels=len(a.argmax(1).unique()),
              control_max_diff=(a - z).abs().max().item(), control_same_label=(a.argmax(1) == z.argmax(1)).float().mean().item())), flush=True)
    except Exception as e:
        print("FAIL", repo, type(e).__name__, str(e)[:400], flush=True)
# starting weights used for new training: are they the same in both libraries?
for arch, ref in (("resnet18", "microsoft/resnet-18"), ("resnet50", "microsoft/resnet-50")) if WHAT in ("all", "base") else ():
    f, w = {"resnet18": (torchvision.models.resnet18, torchvision.models.ResNet18_Weights.DEFAULT), "resnet50": (torchvision.models.resnet50, torchvision.models.ResNet50_Weights.DEFAULT)}[arch]
    tvsd = {rename(k): v for k, v in f(weights=w).state_dict().items()}
    hsd = ResNetForImageClassification.from_pretrained(ref).state_dict()
    ks = [k for k in tvsd if k.endswith("weight")]
    print(json.dumps(dict(ref=ref, torchvision=str(w), missing=len(set(tvsd) ^ set(hsd)), equal_weights=sum(torch.equal(tvsd[k], hsd[k]) for k in ks if k in hsd), of=len(ks), max_diff=max((tvsd[k] - hsd[k]).abs().max().item() for k in ks if k in hsd))))
