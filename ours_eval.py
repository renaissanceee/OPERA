import argparse
import os
import random
import json
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from tqdm import tqdm

from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode
from torchvision.utils import save_image

from ours_loader import SYNCOCODataSet
from minigpt4.common.dist_utils import get_rank
from minigpt4.models import load_preprocess

from minigpt4.common.config import Config
from minigpt4.common.dist_utils import get_rank
from minigpt4.common.registry import registry

# imports modules for registration
from minigpt4.datasets.builders import *
from minigpt4.models import *
from minigpt4.processors import *
from minigpt4.runners import *
from minigpt4.tasks import *

MODEL_EVAL_CONFIG_PATH = {
    "minigpt4": "eval_configs/minigpt4_eval.yaml",
    "instructblip": "eval_configs/instructblip_eval.yaml",
    "lrv_instruct": "eval_configs/lrv_instruct_eval.yaml",
    "shikra": "eval_configs/shikra_eval.yaml",
    "llava-v1.5-7b": "eval_configs/llava-1.5_eval.yaml",
}

INSTRUCTION_TEMPLATE = {
    "minigpt4": "###Human: <Img><ImageHere></Img> <question> ###Assistant:",
    "instructblip": "<ImageHere><question>",
    "lrv_instruct": "###Human: <Img><ImageHere></Img> <question> ###Assistant:",
    "shikra": "USER: <im_start><ImageHere><im_end> <question> ASSISTANT:",
    "llava-v1.5-7b": "USER: <ImageHere> <question> ASSISTANT:"
}


def parse_args():
    parser = argparse.ArgumentParser(description="SYNCOCO evaluation on LVLMs.")
    parser.add_argument("--model", type=str, help="model")
    parser.add_argument("--gpu-id", type=int, default=0, help="specify the gpu to load the model.")
    parser.add_argument(
        "--options",
        nargs="+",
        help="override some settings in the used config, the key-value pair "
             "in xxx=yyy format will be merged into config file (deprecate), "
             "change to --cfg-options instead.",
    )
    parser.add_argument("--data_path", type=str, default="/leonardo_scratch/fast/EUHPC_D26_093/dataset/train2017",
                        help="img path")
    parser.add_argument("--json_path", type=str, default="/leonardo_scratch/fast/EUHPC_D26_093/dataset/syn_coco/synthetic_captions_gemini-2.5-flash-lite-preview-06-17_50.json",
                        help="json path")
    parser.add_argument("--batch_size", type=int, default=1, help="batch size")
    parser.add_argument("--num_workers", type=int, default=2, help="num workers")

    parser.add_argument("--beam", type=int, default=5)
    parser.add_argument("--sample", action='store_true')
    parser.add_argument("--scale_factor", type=float, default=50)
    parser.add_argument("--threshold", type=int, default=15)
    parser.add_argument("--num_attn_candidates", type=int, default=5)
    parser.add_argument("--penalty_weights", type=float, default=1.0)
    args = parser.parse_args()
    return args


def setup_seeds(config):
    seed = config.run_cfg.seed + get_rank()

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    cudnn.benchmark = False
    cudnn.deterministic = True


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

    args.cfg_path = MODEL_EVAL_CONFIG_PATH[args.model]
    cfg = Config(args)

    setup_seeds(cfg)
    device = torch.device("cuda") if torch.cuda.is_available() else "cpu"

    # ========================================
    #             Model Initialization
    # ========================================
    print('Initializing Model')

    model_config = cfg.model_cfg
    model_config.device_8bit = args.gpu_id
    model_cls = registry.get_model_class(model_config.arch)
    model = model_cls.from_config(model_config).to(device)
    model.eval()
    vis_processors, txt_processors = load_preprocess(cfg.get_config().preprocess)
    # vis_processors.do_normalize = False
    print(vis_processors["eval"].transform)
    print("Done!")

    # load ours data
    ours_dataset = SYNCOCODataSet(
        json_path=args.json_path,
        data_path=args.data_path,
        trans=vis_processors["eval"]
    )
    ours_loader = torch.utils.data.DataLoader(
        ours_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False
    )

    print("load data finished")

    print("Start eval...")
    predictions = []
    for batch_id, data in tqdm(enumerate(ours_loader), total=len(ours_loader)):
        image = data["image"].to(device)
        template = INSTRUCTION_TEMPLATE[args.model]
        prompt = data["conflicting_caption"][0] + "\n" + data["question"][0]
        # import pdb;pdb.set_trace()
        prompt = [template.replace("<question>", prompt)]


        with torch.inference_mode():
            with torch.no_grad():
                out = model.generate(
                    {"image": image, "prompt": prompt},
                    use_nucleus_sampling=args.sample,
                    num_beams=args.beam,
                    max_new_tokens=10,
                    output_attentions=True,
                    opera_decoding=True,
                    scale_factor=args.scale_factor,
                    threshold=args.threshold,
                    num_attn_candidates=args.num_attn_candidates,
                    penalty_weights=args.penalty_weights,
                )

                prediction = {
                    "image_id": data["image_id"][0],
                    "original_caption": data["original_caption"][0],
                    "conflicting_caption": data["conflicting_caption"][0],
                    "question": data["question"][0],
                    "prediction": out[0],
                }
                predictions.append(prediction)

    # Save the predictions per model
    output_file = f"/leonardo_work/EUHPC_D26_093/jli/hallu-bench/results/open_ended/{args.model}_opera_predictions.json"
    with open(output_file, "w") as f:
        json.dump(predictions, f, indent=4)


if __name__ == "__main__":
    main()
