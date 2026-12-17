"""Validate and mount the frozen portable experiment inputs."""
from contextlib import contextmanager
import fcntl
import hashlib
import io
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

CAMERAS = tuple(f"C{i}" for i in range(1, 6))
TRAIN = "train_ok"
VALIDATION = "training_validation_ok"
CALIBRATION = ("calibration_original_ok", "calibration_original_ng")
TESTS = ("original_test", "synthetic_final", *(f"golden_V{i}" for i in range(1, 5)))
DIAGNOSTICS = ("normal_reserve_diagnostic", "calibration_synthetic_ng")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, payload):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def safe_path(root, relative):
    rel = Path(relative)
    path = (root / rel).resolve()
    if rel.is_absolute() or ".." in rel.parts or not path.is_relative_to(root.resolve()):
        raise ValueError(f"Path is outside the configured root: {relative}")
    return path


@contextmanager
def run_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Run is already in use: {root}") from error
        yield


class Assets:
    def __init__(self, folder):
        self.folder = folder.resolve()
        self.index = read_json(self.folder / "index.json")
        if self.index["schema"] != "dinomaly392-assets-v1":
            raise ValueError("Unsupported team asset index")
        self.identity = sha256(self.folder / "index.json")
        self.model = self.index["model"]
        self.settings = self.index["experiment"]
        if self.model["input_resolution"] != [392, 392] or self.model["view_mode"] != "joint_context":
            raise ValueError("Expected the frozen 392 × 392 joint-context bundle")

    def checked(self, name):
        path = safe_path(self.folder, name)
        spec = self.index["files"][name]
        if path.stat().st_size != spec["size"] or sha256(path) != spec["sha256"]:
            raise ValueError(f"Asset hash/size mismatch: {name}")
        return path

    def rows(self, role):
        spec = self.index["roles"][role]
        path = self.checked(spec["file"])
        with path.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        if (len(rows) != spec["products"] or len({row["product"] for row in rows}) != len(rows)
                or sum(row["label"] == "OK" for row in rows) != spec["normal"]
                or sum(row["label"] == "NG" for row in rows) != spec["defect"]):
            raise ValueError(f"Invalid frozen membership: {role}")
        for row in rows:
            if set(row["views"]) != set(CAMERAS):
                raise ValueError(f"Incomplete five-view product: {row['product']}")
            if any(v["label"] not in ("OK", "NG") for v in row["views"].values()):
                raise ValueError(f"Invalid camera labels: {row['product']}")
            if role in (TRAIN, VALIDATION) and (row["label"] != "OK" or any(
                    view["storage"] != "real" or view["label"] != "OK" or "approved_crop_xyxy" not in view
                    for view in row["views"].values())):
                raise ValueError(f"Normal-only role contains an ineligible product: {row['product']}")
        return rows

    def prepare_runtime(self):
        bundle, vendor_zip = (self.checked(name) for name in ("dinomaly-upstream.bundle", "dinomaly-vendor.zip"))
        root = self.folder / ".runtime"
        if not root.exists():
            with TemporaryDirectory(dir=self.folder, prefix=".runtime-") as temp:
                candidate = Path(temp) / "runtime"
                vendor = candidate / "vendor"
                vendor.mkdir(parents=True)
                with ZipFile(vendor_zip) as archive:
                    for item in archive.infolist():
                        safe_path(vendor, item.filename)
                    archive.extractall(vendor)
                subprocess.run(["git", "clone", "--quiet", str(bundle), str(candidate / "upstream")], check=True)
                candidate.replace(root)
        vendor, upstream = root / "vendor", root / "upstream"
        with ZipFile(vendor_zip) as archive:
            for item in archive.infolist():
                if item.is_dir():
                    continue
                path = safe_path(vendor, item.filename)
                if hashlib.sha256(archive.read(item)).hexdigest() != sha256(path):
                    raise ValueError(f"Vendor source changed: {item.filename}")
        revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
        if revision != self.model["official_commit"]:
            raise ValueError("Unexpected upstream commit")
        subprocess.run(["git", "-C", str(upstream), "diff", "--exit-code", "HEAD"], check=True, capture_output=True)
        return vendor, upstream


def image_bytes(roots, view):
    path = safe_path(roots[view["storage"]], view["relative_path"])
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != view["sha256"]:
        raise ValueError(f"Image bytes differ from frozen manifest: {path}")
    return io.BytesIO(payload)


def product_key(row):
    packed = (row["category"], *(row["views"][cam]["sha256"] for cam in CAMERAS))
    return hashlib.sha256(json.dumps(packed).encode()).hexdigest()
