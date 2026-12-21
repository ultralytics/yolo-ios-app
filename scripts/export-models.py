# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Export official YOLO26 Core ML, and optionally Core AI, assets for the iOS app release.

Usage from the repository root:

    uv venv --python 3.13 .venv
    uv pip install "ultralytics[export-coreml]>=8.4.142"
    uv run python scripts/export-models.py

The script exports the official YOLO26 task x size matrix to int8 Core ML
`.mlpackage` directories, zips each package as `<model>.mlpackage.zip`, and
optionally uploads the archives to the release used by RemoteModels.swift.

Add `--formats coreai` (or `--formats coreml coreai`) to export the opt-in INT8
Core AI `.aimodel` assets. That needs macOS 26+ on Apple silicon,
`ultralytics>=8.4.252` and `uv pip install "coreai-torch>=0.4.2" "coreai-opt>=0.5.0"`.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import coremltools as ct
from ultralytics import YOLO, __version__
from ultralytics.cfg import TASK2CALIBRATIONDATA
from ultralytics.utils.checks import check_version

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "exports" / "coreml"
APP_MODELS_DIR = ROOT / "YOLOiOSApp" / "Models"
DEFAULT_REPO = "ultralytics/yolo-ios-app"
DEFAULT_TAG = "v8.3.0"
SIZES = ("n", "s", "m", "l", "x")
# Export arguments and the file that marks a complete export, per format. Core ML uses the NMS-free head. Core AI keeps
# the default raw head, which measured about 2x faster in inference on device, and is INT8 like Core ML: half the
# download of FP16 and the fastest precision on iPhone and Mac, level with W8A16 for classification. Its activations
# are calibrated on the task dataset.
FORMATS = {
    "coreml": ({"quantize": 8, "nms": False}, ".mlpackage", "Manifest.json"),
    "coreai": ({"quantize": 8}, ".aimodel", "metadata.json"),
}


@dataclass(frozen=True)
class TaskSpec:
    """Export settings for one prediction task."""

    suffix: str
    model_dir: str
    imgsz: int


TASKS: dict[str, TaskSpec] = {
    "detect": TaskSpec("", "Detect", 640),
    "segment": TaskSpec("-seg", "Segment", 640),
    "semantic": TaskSpec("-sem", "Semantic", 640),
    "depth": TaskSpec("-depth", "Depth", 640),
    "classify": TaskSpec("-cls", "Classify", 224),
    "pose": TaskSpec("-pose", "Pose", 640),
    "obb": TaskSpec("-obb", "OBB", 640),
}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the export script."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--tag", default=DEFAULT_TAG)
    parser.add_argument("--sizes", nargs="+", choices=SIZES, default=list(SIZES))
    parser.add_argument("--tasks", nargs="+", choices=TASKS.keys(), default=list(TASKS))
    parser.add_argument("--formats", nargs="+", choices=FORMATS.keys(), default=["coreml"])
    parser.add_argument(
        "--copy-to-app",
        action="store_true",
        help="Also copy exported .mlpackage directories into YOLOiOSApp/Models/<Task>/ for local testing.",
    )
    parser.add_argument(
        "--upload",
        action="store_true",
        help="Upload generated .mlpackage.zip files to the GitHub release with gh release upload --clobber.",
    )
    return parser.parse_args()


def zip_model(package: Path) -> Path:
    """Create a zip archive for a Core ML or Core AI model directory."""
    zip_path = package.with_name(f"{package.name}.zip")
    if zip_path.exists():
        zip_path.unlink()
    with ZipFile(zip_path, "w", ZIP_DEFLATED) as archive:
        for path in package.rglob("*"):
            archive.write(path, Path(package.name) / path.relative_to(package))
    return zip_path


def verify_aimodel(package: Path, task_name: str, imgsz: int) -> None:
    """Verify that a Core AI asset has the required mobile export contract: INT8 with the raw head."""
    metadata = json.loads((package / "metadata.json").read_text())["creatorDefinedMetadata"]
    if ast.literal_eval(metadata.get("imgsz", "[]")) != [imgsz, imgsz]:
        raise ValueError(f"{package.name} input is {metadata.get('imgsz')}; expected {imgsz}x{imgsz}")
    if metadata.get("task") != task_name:
        raise ValueError(f"{package.name} metadata task is {metadata.get('task')}; expected {task_name}")
    if ast.literal_eval(metadata.get("args", "{}")).get("quantize") != 8 or metadata.get("end2end") != "False":
        raise ValueError(f"{package.name} metadata does not record quantize=8 and end2end=False")


def verify_mlpackage(package: Path, task_name: str, imgsz: int) -> None:
    """Verify that a Core ML package has the required mobile export contract."""
    spec = ct.utils.load_spec(str(package))
    image_inputs = [feature.type.imageType for feature in spec.description.input if feature.type.HasField("imageType")]
    if len(image_inputs) != 1:
        raise ValueError(f"{package.name} has {len(image_inputs)} image inputs; expected 1")
    image_input = image_inputs[0]
    if (image_input.height, image_input.width) != (imgsz, imgsz):
        raise ValueError(f"{package.name} input is {image_input.height}x{image_input.width}; expected {imgsz}x{imgsz}")
    metadata = dict(spec.description.metadata.userDefined)
    args = ast.literal_eval(metadata.get("args", "{}"))
    expected_end2end = task_name in {"detect", "segment", "pose", "obb"}
    if metadata.get("task") != task_name:
        raise ValueError(f"{package.name} metadata task is {metadata.get('task')}; expected {task_name}")
    if args.get("quantize") != 8 or args.get("nms") is not False:
        raise ValueError(f"{package.name} metadata does not record quantize=8 and nms=False")
    if metadata.get("end2end") != str(expected_end2end):
        raise ValueError(f"{package.name} end2end metadata is {metadata.get('end2end')}; expected {expected_end2end}")


def display_path(path: Path) -> str:
    """Return a repository-relative path when possible."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def copy_to_app(package: Path, task: TaskSpec) -> None:
    """Copy an exported model directory into the app model bundle."""
    destination = APP_MODELS_DIR / task.model_dir / package.name
    if destination.exists():
        shutil.rmtree(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(package, destination)
    print(f"copied {package.name} -> {destination.relative_to(ROOT)}")


def upload_assets(repo: str, tag: str, assets: list[Path]) -> None:
    """Upload exported assets to a GitHub release."""
    if not assets:
        return
    command = [
        "gh",
        "release",
        "upload",
        tag,
        "--repo",
        repo,
        "--clobber",
        *(str(path) for path in assets),
    ]
    subprocess.run(command, check=True)


def main() -> None:
    """Export, package, and optionally upload the selected formats' assets."""
    args = parse_args()
    required = ">=8.4.252" if "coreai" in args.formats else ">=8.4.142"
    check_version(__version__, required, name="ultralytics", hard=True)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(output_dir)

    assets: list[Path] = []
    for task_name in args.tasks:
        task = TASKS[task_name]
        for size in args.sizes:
            model_id = f"yolo26{size}{task.suffix}"
            checkpoint = output_dir / f"{model_id}.pt"
            for fmt in args.formats:
                export_args, suffix, marker = FORMATS[fmt]
                package = output_dir / f"{model_id}{suffix}"
                if package.exists():
                    shutil.rmtree(package)
                print(f"\nExporting {model_id} ({task_name}, {fmt}, imgsz={task.imgsz})")
                model = YOLO(checkpoint)
                if fmt == "coreai":
                    export_args = {**export_args, "data": TASK2CALIBRATIONDATA[task_name]}
                package = Path(model.export(format=fmt, imgsz=task.imgsz, **export_args)).resolve()
                if not (package / marker).exists():
                    raise FileNotFoundError(f"Export did not create a valid {suffix}: {package}")
                (verify_aimodel if fmt == "coreai" else verify_mlpackage)(package, task_name, task.imgsz)
                if args.copy_to_app:
                    copy_to_app(package, task)
                asset = zip_model(package)
                assets.append(asset)
                print(f"asset {display_path(asset)} input={task.imgsz}x{task.imgsz}")

    if args.upload:
        upload_assets(args.repo, args.tag, assets)

    print(f"\nPrepared {len(assets)} release assets in {output_dir}")


if __name__ == "__main__":
    main()
