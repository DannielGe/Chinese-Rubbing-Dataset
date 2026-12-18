import os

import argparse
import gc
import csv
from time import perf_counter
from PIL import Image
from transformers import AutoImageProcessor, AutoModel
from pathlib import Path

import torch
from diffusers import DDIMScheduler
from torchvision.utils import save_image

import utils
from pipeline import StyleGallery
from inference_metrics import Benchmark


PROJECT_DIR = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

# =========================
# USER CONFIG
# =========================
# Edit these paths, then run this file directly in PyCharm.
CONTENT_DIR = PROJECT_DIR / "data/query"
STYLE_DIR = PROJECT_DIR / "data/gallery"
# Optional gallery photos must share stems with their corresponding rubbings.
REFERENCE_PHOTO_DIR = None
OUTPUT_DIR = PROJECT_DIR / "outputs"
CACHE_DIR = OUTPUT_DIR / "_processed_data"
VISUALIZATION_DIR = OUTPUT_DIR / "_debug_visuals"

# SD1.5 is not present in this project's pretrained_models folder yet.
# Change this to the real offline runwayml_stable-diffusion-v1-5 folder on your machine.
SD_MODEL_PATH = PROJECT_DIR / "pretrained_models/sd15"

# Existing offline model paths in this project's pretrained_models folder.
DINOV2_MODEL_PATH = PROJECT_DIR / "pretrained_models" / "dinov2"
DEPTH_MODEL_PATH = PROJECT_DIR / "pretrained_models" / "depth_anything_vitl14"
DEPTH_CHECKPOINT_PATH = DEPTH_MODEL_PATH / "pytorch_model.bin"
DEPTH_CODE_PATH = PROJECT_DIR / "pretrained_models" / "dpv2" / "depth_anything_v2" / "dpt.py"
SAM_CHECKPOINT_H_PATH = PROJECT_DIR / "pretrained_models" / "sam" / "sam_vit_h_4b8939.pth"
SAM_CHECKPOINT_L_PATH = PROJECT_DIR / "pretrained_models" / "sam" / "sam_vit_l_0b3195.pth"
SAM_CHECKPOINT_B_PATH = PROJECT_DIR / "pretrained_models" / "sam" / "sam_vit_b_01ec64.pth"

# Inference options.
USE_DEPTH = True
USE_SAM = False
SEED = 2026
NOISE_STEPS = 15
NUM_OPTIMIZE_STEPS = 150
ITERS = 1
LR = 0.05
C_RATIO = 0.26
OVERWRITE = False


def list_images(folder):
    folder_path = Path(folder)
    return sorted(
        p for p in folder_path.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def validate_path(path, label, must_be_dir=False):
    p = Path(path)
    if must_be_dir and not p.is_dir():
        raise FileNotFoundError(f"{label} does not exist or is not a directory: {path}")
    if not must_be_dir and not p.exists():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    return str(p)


def validate_args(args):
    validate_path(args.content_dir, "content image folder", must_be_dir=True)
    validate_path(args.style_dir, "style image folder", must_be_dir=True)
    validate_path(args.sd_model_path, "SD1.5 model folder", must_be_dir=True)
    validate_path(args.dinov2_model_path, "DINOv2 model folder", must_be_dir=True)
    if args.use_depth:
        validate_path(args.depth_code_path, "DepthAnythingV2 code file")
        validate_path(args.depth_model_path, "DepthAnythingV2 model folder", must_be_dir=True)
        validate_path(args.depth_checkpoint_path, "DepthAnythingV2 checkpoint")
    if args.use_sam:
        if not any(
            Path(p).exists()
            for p in (
                args.sam_checkpoint_h_path,
                args.sam_checkpoint_l_path,
                args.sam_checkpoint_b_path,
            )
        ):
            raise FileNotFoundError("No SAM checkpoint found. Check sam_checkpoint_*_path settings.")

    content_images = list_images(args.content_dir)
    style_images = list_images(args.style_dir)
    if not content_images:
        raise FileNotFoundError(f"No images found in content folder: {args.content_dir}")
    if not style_images:
        raise FileNotFoundError(f"No images found in style folder: {args.style_dir}")
    return content_images, style_images


def build_pipe(args, device):
    scheduler = DDIMScheduler.from_pretrained(args.sd_model_path, subfolder="scheduler")
    pipe_kwargs = {
        "scheduler": scheduler,
        "safety_checker": None,
    }
    if args.fp16 and device.type == "cuda":
        pipe_kwargs["torch_dtype"] = torch.float16

    pipe = StyleGallery.from_pretrained(args.sd_model_path, **pipe_kwargs).to(device)
    pipe.extractor = pipe.unet
    pipe.processed_data_root = args.cache_dir
    pipe.visualization_output_root = args.visualization_dir
    pipe.dinov2_model_path = args.dinov2_model_path
    pipe.depth_model_path = args.depth_model_path
    pipe.depth_checkpoint_path = args.depth_checkpoint_path
    pipe.sam_checkpoint_h_path = args.sam_checkpoint_h_path
    pipe.sam_checkpoint_l_path = args.sam_checkpoint_l_path
    pipe.sam_checkpoint_b_path = args.sam_checkpoint_b_path
    return pipe


def infer_one(pipe, args, content_path, style_path, output_path):
    controller = utils.Controller(self_layers=(args.start_layer, args.end_layer))
    content_mask = None
    if args.content_mask_dir:
        mask_path = Path(args.content_mask_dir) / f"{content_path.stem}.png"
        if mask_path.exists():
            content_mask = utils.convert_mask_to_array(str(mask_path))

    cluster_matches, content_dict, style_dict = pipe.cluster_match(
        str(content_path),
        [str(style_path)],
        steps=args.noise_steps,
        content_original_mask=content_mask,
        use_sam=args.use_sam,
        use_depth=args.use_depth,
    )

    output_image = pipe.style_transfer(
        content_dict=content_dict,
        style_dict=style_dict,
        controller=controller,
        cluster_matches=cluster_matches,
        mixed_precision=args.mixed_precision,
        num_optimize_steps=args.num_optimize_steps,
        enable_gradient_checkpoint=args.enable_gradient_checkpoint,
        lr=args.lr,
        iters=args.iters,
        c_ratio=args.c_ratio,
    )
    if hasattr(pipe, "benchmark"):
        pipe.benchmark.stop(output_path.name)
    save_image(output_image, str(output_path))


def main(args):
    content_images, style_images = validate_args(args)
    output_dir = Path(args.output_dir)
    if not args.overwrite and output_dir.exists() and (
        list_images(output_dir) or (output_dir / "retrieval_pairs.csv").exists()
    ):
        from tempfile import mkdtemp
        output_dir = Path(mkdtemp(prefix="run_", dir=output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    print(f"Loading SD1.5 from: {args.sd_model_path}")
    print(f"Using DINOv2 from: {args.dinov2_model_path}")
    if args.use_depth:
        print(f"Using DepthAnythingV2 checkpoint from: {args.depth_checkpoint_path}")
        print(f"Using DepthAnythingV2 model config from: {args.depth_model_path}")
    else:
        print("DepthAnythingV2 disabled.")

    for paths in (content_images, style_images):
        if len({p.stem.casefold() for p in paths}) != len(paths):
            raise ValueError(f"Duplicate image stems in {paths[0].parent}")
    gallery = style_images
    if args.reference_photo_dir:
        photos = list_images(args.reference_photo_dir)
        lookup = {p.stem: p for p in photos}
        if len(lookup) != len(photos) or any(p.stem not in lookup for p in style_images):
            raise ValueError("Each rubbing needs one unique same-stem gallery photo.")
        gallery = [lookup[p.stem] for p in style_images]

    pipe = build_pipe(args, device)
    pipe.experiment_seed = args.seed
    pipe.benchmark = Benchmark(pipe, device, output_dir)
    processor = AutoImageProcessor.from_pretrained(args.dinov2_model_path, local_files_only=True)
    model = AutoModel.from_pretrained(args.dinov2_model_path, local_files_only=True).to(device).eval()
    pipe.retrieval_dino = (model, processor)
    pipe.benchmark.count("dinov2", model)

    @torch.inference_mode()
    def describe(path):
        with Image.open(path) as im:
            aspect = im.width / im.height
            inputs = processor(images=im.convert("RGB"), return_tensors="pt")
        features = model(**{k: v.to(device) for k, v in inputs.items()}).last_hidden_state
        return torch.nn.functional.normalize(features[0, 0].float(), dim=0), aspect

    # Build the gallery once, outside per-query timing.
    vectors, aspects = zip(*(describe(path) for path in gallery))
    index = torch.stack(vectors)
    ratios = torch.tensor(aspects, device=device)
    del vectors
    with (output_dir / "retrieval_pairs.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["content", "candidate", "reference", "score", "retrieval_ms", "output", "status"])
        for number, content_path in enumerate(content_images, 1):
            pipe.benchmark.start()
            query, aspect = describe(content_path)
            scores = 0.8 * (index @ query) + 0.2 * torch.exp(-torch.abs(torch.log(ratios / aspect)))
            best = scores.argmax().item()
            style_path = style_images[best]
            score = scores[best].item()
            retrieval_ms = (perf_counter() - pipe.benchmark.started) * 1000
            output_path = output_dir / f"{content_path.stem}_stylized_{style_path.stem}.png"
            skip = output_path.exists() and not args.overwrite
            if not skip:
                infer_one(pipe, args, content_path, style_path, output_path)
            status = "skipped" if skip else "generated"
            writer.writerow([content_path.name, gallery[best].name, style_path.name, score,
                             retrieval_ms, output_path.name, status])
            stream.flush()
            print(f"[{number}/{len(content_images)}] {status} {output_path.name}, retrieval {retrieval_ms:.3f} ms")
            pipe.extractor = pipe.unet
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    pipe.benchmark.report()
    print(f"Done. Results saved to: {output_dir}")


def config_args():
    return argparse.Namespace(
        reference_photo_dir=REFERENCE_PHOTO_DIR,
        content_dir=str(CONTENT_DIR),
        style_dir=str(STYLE_DIR),
        output_dir=str(OUTPUT_DIR),
        cache_dir=str(CACHE_DIR),
        visualization_dir=str(VISUALIZATION_DIR),
        sd_model_path=str(SD_MODEL_PATH),
        dinov2_model_path=str(DINOV2_MODEL_PATH),
        depth_checkpoint_path=str(DEPTH_CHECKPOINT_PATH),
        depth_code_path=str(DEPTH_CODE_PATH),
        depth_model_path=str(DEPTH_MODEL_PATH),
        sam_checkpoint_h_path=str(SAM_CHECKPOINT_H_PATH),
        sam_checkpoint_l_path=str(SAM_CHECKPOINT_L_PATH),
        sam_checkpoint_b_path=str(SAM_CHECKPOINT_B_PATH),
        content_mask_dir=None,
        seed=SEED,
        use_sam=USE_SAM,
        use_depth=USE_DEPTH,
        fp16=True,
        mixed_precision="fp16",
        enable_gradient_checkpoint=False,
        start_layer=10,
        end_layer=16,
        noise_steps=NOISE_STEPS,
        num_optimize_steps=NUM_OPTIMIZE_STEPS,
        iters=ITERS,
        lr=LR,
        c_ratio=C_RATIO,
        overwrite=OVERWRITE,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch inference for StyleGallery.")
    parser.add_argument("--content_dir", type=str, default=None, help="Folder of content images.")
    parser.add_argument("--style_dir", type=str, default=None, help="Folder of style images.")
    parser.add_argument("--output_dir", type=str, default=None, help="Folder for stylized results.")
    parser.add_argument("--cache_dir", type=str, default=str(CACHE_DIR), help="Folder for intermediate processed .pt files.")
    parser.add_argument("--visualization_dir", type=str, default=str(VISUALIZATION_DIR), help="Folder for debug cluster visualizations.")

    parser.add_argument("--sd_model_path", type=str, default=None, help="Offline SD1.5 model folder.")
    parser.add_argument("--dinov2_model_path", type=str, default=None, help="Offline DINOv2 model folder.")
    parser.add_argument(
        "--depth_checkpoint_path",
        type=str,
        default=str(DEPTH_CHECKPOINT_PATH),
        help="Offline DepthAnythingV2 checkpoint path.",
    )
    parser.add_argument("--depth_model_path", type=str, default=str(DEPTH_MODEL_PATH), help="Offline DepthAnythingV2 model folder.")
    parser.add_argument("--depth_code_path", type=str, default=str(DEPTH_CODE_PATH), help="DepthAnythingV2 dpt.py path.")
    parser.add_argument("--sam_checkpoint_h_path", type=str, default=str(SAM_CHECKPOINT_H_PATH), help="Offline SAM ViT-H checkpoint path.")
    parser.add_argument("--sam_checkpoint_l_path", type=str, default=str(SAM_CHECKPOINT_L_PATH), help="Offline SAM ViT-L checkpoint path.")
    parser.add_argument("--sam_checkpoint_b_path", type=str, default=str(SAM_CHECKPOINT_B_PATH), help="Offline SAM ViT-B checkpoint path.")

    parser.add_argument("--content_mask_dir", type=str, default=None, help="Optional folder of content masks named content_stem.png.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--use_sam", action="store_true", default=False)
    parser.add_argument("--use_depth", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--mixed_precision", type=str, choices=["no", "fp16", "bf16"], default="fp16")
    parser.add_argument("--enable_gradient_checkpoint", action="store_true", default=False)

    parser.add_argument("--start_layer", type=int, default=10)
    parser.add_argument("--end_layer", type=int, default=16)
    parser.add_argument("--noise_steps", type=int, default=15)
    parser.add_argument("--num_optimize_steps", type=int, default=150)
    parser.add_argument("--iters", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--c_ratio", type=float, default=0.26)
    parser.add_argument("--overwrite", action="store_true", default=False)

    parser.add_argument("--reference_photo_dir", default=REFERENCE_PHOTO_DIR)
    cli_args = parser.parse_args()
    if all(
        value is None
        for value in (
            cli_args.content_dir,
            cli_args.style_dir,
            cli_args.output_dir,
            cli_args.sd_model_path,
            cli_args.dinov2_model_path,
        )
    ):
        args = config_args()
        args.reference_photo_dir = cli_args.reference_photo_dir
        args.overwrite = args.overwrite or cli_args.overwrite
        main(args)
    else:
        missing = [
            name for name in (
                "content_dir",
                "style_dir",
                "output_dir",
                "sd_model_path",
                "dinov2_model_path",
            )
            if getattr(cli_args, name) is None
        ]
        if missing:
            parser.error(f"Missing required arguments when using CLI mode: {', '.join(missing)}")
        main(cli_args)

