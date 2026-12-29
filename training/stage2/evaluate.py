"""Frozen quality-v2 checkpoint evaluation. Never invokes a training entry point."""

import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from config import get_config
from cv_protocol import arguments
from cv_evaluate import corruption_seed, transform
from data_loader import seed_operations
from model.context_net import MultiStreamWaveletNetContext

ARMS = ["proposed", "reference_only", "ablation_no_consistency"]
SETS = ["alexandria", "orchid"]
RUNS = Path(os.getenv("QUALITY_RUNS", ROOT / "results_quality_v2")).resolve()
OUT = Path(os.getenv("STAGE2_OUT", ROOT / "results_stage2_v1")).resolve()
DATA = dict(
    alexandria=Path(os.getenv("ALEX_ROOT", ROOT / "data/alexandria")),
    orchid=Path(os.getenv("ORCHID_ROOT", ROOT / "data/processed_train")),
)
LOCK = json.loads((HERE / "inputs.json").read_bytes())
REPLAY = dict(
    ref="reference_r0",
    main_ref="low_r0",
    **{f"both{i}": f"low_light_r{i}" for i in range(3)},
)
BASE = ["ref", "standard", "two_stage", "prefilter", "bar", "left", "top"]
LIGHT = ["both", "brightness", "contrast", "centered"]
VIEWS = (
    BASE + ["main_" + v for v in BASE] + [v + str(i) for v in LIGHT for i in range(3)]
)
cv2.setNumThreads(1)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def require(test, msg):
    if not test:
        raise ValueError(msg)


def checked(p, expected):
    b = p.read_bytes()
    require(sha(b) == expected, f"SHA-256 mismatch: {p}")
    return b


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
    os.replace(f.name, path)


def task(i):
    require(1 <= i <= 54, "Task must be 1..54")
    j = i - 1
    return ARMS[j // 18], SETS[(j // 9) % 2], j % 9 // 3 + 1, j % 3 + 1


def model_key(i):
    a, d, f, s = task(i)
    sub = "context" if a == "proposed" else "extension/" + a
    return f"{sub}/{d}/f{f}/s{s}/best_model.pth"


def manifest(d, f):
    p = f"cv_manifests_v1/{d}/fold{f}.json"
    return json.loads(checked(ROOT / p, LOCK[p]))


def identity(i):
    files = [
        HERE / "evaluate.py",
        HERE / "inputs.json",
        ROOT / "cv_evaluate.py",
        ROOT / "data_loader.py",
        ROOT / "cv_protocol.py",
        ROOT / "config.py",
        ROOT / "model/context_net.py",
        ROOT / "model/MBC.py",
    ]
    return dict(
        task=i,
        key=model_key(i),
        checkpoint=LOCK[model_key(i)]["checkpoint"],
        source=[sha(p.read_bytes()) for p in files],
        torch=str(torch.__version__),
        opencv=cv2.__version__,
        albumentations=A.__version__,
        numpy=np.__version__,
    )


def inputs(i, load=True):
    a, d, f, s = task(i)
    m = manifest(d, f)
    keys = m["test"]
    rel = model_key(i)
    pinned = LOCK[rel]
    path = RUNS / rel
    if load:
        checked(path, pinned["checkpoint"])
    folder = path.parent / "assessment"
    rec = json.loads((folder / "evaluation.json").read_bytes())
    require(
        rec["complete"]
        and rec["identity"]["checkpoint_sha256"] == pinned["checkpoint"],
        rel,
    )
    df = pd.DataFrame(
        dict(
            file=keys,
            y=[int(m["inventory"][k]["label"] == "OSCC") for k in keys],
            group=[m["group_ids"][k] for k in keys],
        )
    )
    original = {}
    for col, name in REPLAY.items():
        e = rec["entries"][name]
        require(e["sha256"] == pinned["predictions"][name], name)
        from io import BytesIO

        old = pd.read_csv(BytesIO(checked(folder / e["file"], e["sha256"])))
        require(
            list(old.file) == keys
            and np.array_equal(old.y_true, df.y)
            and list(old.group) == list(df.group)
            and old.y_prob.between(0, 1).all(),
            name,
        )
        original[col] = old.y_prob.values
    net = None
    if load:
        net = MultiStreamWaveletNetContext()
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            ck = torch.load(path, map_location="cpu", weights_only=True)
        net.load_state_dict(ck["model_state_dict"], strict=True)
        net.eval()
    return net, m, df, original


def check_images():
    for d, n in zip(SETS, [1774, 8055]):
        seen = set()
        for f in (1, 2, 3):
            m = manifest(d, f)
            for k in m["test"]:
                require(k not in seen, k)
                seen.add(k)
                checked(DATA[d] / k, m["inventory"][k]["sha256"])
        require(len(seen) == n, d)
        print(d, len(seen), "held-out source hashes verified")


def preflight():
    require(A.__version__ == "2.0.8", "Expected Albumentations 2.0.8")
    for i in range(1, 55):
        inputs(i)
        print("verified", i, model_key(i))
    check_images()
    import report  # fail before any GPU runs if analysis dependencies are missing

    print("PASS 54 checkpoints, 270 prediction files, 9829 fields")


def scale_mark(raw):
    gray = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
    mask = cv2.morphologyEx(
        (gray < 65).astype("uint8"), cv2.MORPH_OPEN, np.ones((1, 160), "uint8")
    )
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    return int(
        any(x >= 1325 and y >= 1107 and w < 276 and h <= 9 for x, y, w, h, _ in stats)
    )


def norm(x):
    return torch.from_numpy(x.copy()).permute(2, 0, 1).float().sub_(127.5).div_(127.5)


class Fields(torch.utils.data.Dataset):
    def __init__(self, d, f, s, m):
        self.d, self.m = d, m
        self.cfg = get_config(arguments(d, f, "mixed", s))
        self.main = transform(self.cfg, "low")
        self.light = transform(self.cfg, "low_light")

    def __len__(self):
        return len(self.m["test"])

    def seed(self, op, key, name, r):
        seed_operations(
            op, "eval", *op.quality_namespace, corruption_seed(self.cfg, name, r), key
        )

    def __getitem__(self, i):
        k = self.m["test"][i]
        meta = self.m["inventory"][k]
        raw = np.frombuffer(checked(DATA[self.d] / k, meta["sha256"]), np.uint8)
        im = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        h, w = im.shape[:2]
        mark = scale_mark(raw) if self.d == "alexandria" else -1

        def resize(src, size=(256, 256)):
            return cv2.resize(src, size, interpolation=cv2.INTER_AREA)

        x = resize(im)[:, :, ::-1].copy()
        variants = {"ref": x}
        for key, size in zip(BASE[1:4], [(1280, 960), (512, 512), (384, 288)]):
            variants[key] = resize(resize(im, size))[:, :, ::-1].copy()
        for key, y, u in [("bar", 236, 212), ("left", 236, 0), ("top", 0, 212)]:
            v = x.copy()
            patch = v[y : y + 20, u : u + 44]
            patch[:] = np.rint(patch.mean((0, 1))).astype("uint8")
            variants[key] = v
        result = {}
        for key, v in variants.items():
            result[key] = norm(v)
            self.seed(self.main, k, "low", 0)
            result["main_" + key] = self.main(image=v)["image"]
        mu = x.mean((0, 1), keepdims=True)
        op = self.light.transforms[1]
        for r in range(3):
            self.seed(self.light, k, "low_light", r)
            result[f"both{r}"] = self.light(image=x)["image"]
            alpha, beta = op.params["alpha"], op.params["beta"]
            result[f"brightness{r}"] = norm(op.apply(x, alpha=1.0, beta=beta))
            result[f"contrast{r}"] = norm(op.apply(x, alpha=alpha, beta=0.0))
            result[f"centered{r}"] = norm(
                np.rint(alpha * x + (1 - alpha) * mu).astype("uint8")
            )
        return torch.stack([result[v] for v in VIEWS]), torch.tensor(
            [w, h, meta.get("magnification", w), mark]
        )


def replay(df, old):
    stats = {}
    for k, q in old.items():
        p = df[k].values
        delta = abs(p - q)
        stats[k] = dict(
            mae=float(delta.mean()),
            maximum=float(delta.max()),
            flips=int(((p >= 0.5) != (q >= 0.5)).sum()),
        )
        require(
            delta.mean() < 0.001
            and delta.max() < 0.025
            and stats[k]["flips"] <= max(1, len(p) * 0.005),
            f"Replay failed {k}: {stats[k]}",
        )
    return stats


def paths(i):
    folder = OUT / f"task_{i:02d}"
    return folder / "predictions.csv", folder / "complete.json"


def verified(i):
    p, done = paths(i)
    rec = json.loads(done.read_bytes())
    require(rec["identity"] == identity(i), f"Stale task {i}. Select a new STAGE2_OUT.")
    from io import BytesIO

    df = pd.read_csv(BytesIO(checked(p, rec["sha256"])))
    checked(RUNS / model_key(i), LOCK[model_key(i)]["checkpoint"])
    _, _, expected, old = inputs(i, load=False)
    require(
        df[["file", "y", "group"]].equals(expected)
        and df[VIEWS].ge(0).all().all()
        and df[VIEWS].le(1).all().all(),
        f"Bad rows for task {i}",
    )
    return df, replay(df, old)


@torch.inference_mode()
def predict(net, fields, device, workers=2):
    loader = torch.utils.data.DataLoader(
        fields, batch_size=2, num_workers=workers, shuffle=False
    )
    outputs, meta = [], []
    for j, (views, info) in enumerate(loader):
        batch = views.flatten(0, 1)
        probs = [
            net(x.to(device)).float().softmax(1)[:, 1].cpu() for x in batch.split(26)
        ]
        outputs.append(torch.cat(probs).reshape(len(info), len(VIEWS)).numpy())
        meta.append(info.numpy())
        if j % 100 == 0:
            print(j * 2, "/", len(fields), flush=True)
    return np.concatenate(outputs), np.concatenate(meta)


def run(i):
    path, done = paths(i)
    path.parent.mkdir(parents=True, exist_ok=True)
    import fcntl

    with (path.parent / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if done.exists():
            verified(i)
            print("Reused verified task", i)
            return
        require(torch.cuda.is_available(), "GPU required")
        net, m, df, old = inputs(i)
        _, d, f, s = task(i)
        probs, meta = predict(net.cuda(), Fields(d, f, s, m), "cuda")
        df[["width", "height", "stratum", "marked"]] = meta
        df[VIEWS] = probs
        require(np.isfinite(probs).all(), "Non-finite predictions")
        stats = replay(df, old)
        raw = df.to_csv(index=False, float_format="%.12g").encode()
        atomic(path, raw)
        atomic(
            done,
            json.dumps(
                dict(identity=identity(i), sha256=sha(raw), replay=stats)
            ).encode(),
        )
        print("PASS", i, len(df), stats)


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "check":
        preflight()
    elif sys.argv[1] == "run":
        run(int(sys.argv[2]))
    else:
        raise SystemExit("Use check or run ID")
