import argparse
import torch
import os
import json
import time
import numpy as np
from tqdm import tqdm
import fasteners
import re
from transformers import AutoConfig
from PIL import Image

import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from ross3d.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN, IGNORE_INDEX
from ross3d.conversation import conv_templates, SeparatorStyle
from ross3d.model.builder import load_pretrained_model
from ross3d.utils import disable_torch_init
from ross3d.mm_utils import get_model_name_from_path, KeywordsStoppingCriteria
from ross3d.video_utils import VideoProcessor, merge_video_dict


torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False


def preprocess_qwen(sources, tokenizer, has_image=False, max_len=2048, system_message="You are a helpful assistant."):
    roles = {"human": "<|im_start|>user", "gpt": "<|im_start|>assistant"}
    im_start, im_end = tokenizer.additional_special_tokens_ids
    nl_tokens = tokenizer("\n").input_ids

    input_ids, targets = [], []
    source = sources
    if roles[source[0]["from"]] != roles["human"]:
        source = source[1:]

    input_id, target = [], []
    system = [im_start] + tokenizer("system").input_ids + nl_tokens + tokenizer(system_message).input_ids + [im_end] + nl_tokens
    input_id += system
    target += [im_start] + [IGNORE_INDEX] * (len(system) - 3) + [im_end] + nl_tokens

    for sentence in source:
        role = roles[sentence["from"]]
        if has_image and sentence["value"] and "<image>" in sentence["value"]:
            num_image = len(re.findall(DEFAULT_IMAGE_TOKEN, sentence["value"]))
            texts = sentence["value"].split("<image>")
            _input_id = tokenizer(role).input_ids + nl_tokens
            for i, text in enumerate(texts):
                _input_id += tokenizer(text).input_ids
                if i < len(texts) - 1:
                    _input_id += [IMAGE_TOKEN_INDEX] + nl_tokens
            _input_id += [im_end] + nl_tokens
        else:
            _input_id = tokenizer(role).input_ids + nl_tokens + tokenizer(sentence["value"]).input_ids + [im_end] + nl_tokens

        input_id += _input_id

    input_ids.append(input_id)
    return torch.tensor(input_ids, dtype=torch.long)


def eval_model(questions, args):
    disable_torch_init()
    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)

    config = {}
    if args.lora_path is not None:
        config = AutoConfig.from_pretrained(args.lora_path).to_dict()
    elif args.overwrite_cfg:
        config.update(
            {
                "tie_word_embeddings": False,
                "use_cache": True,
                "vocab_size": 151649,
                "view_mask_ratio": 0.0,
                "vision_tower": "google/siglip-so400m-patch14-384",
                "mm_vision_tower": "google/siglip-so400m-patch14-384",
            }
        )

    tokenizer, model, image_processor, _ = load_pretrained_model(model_path, args.model_base, model_name, overwrite_config=config)

    answer_file = os.path.expanduser(args.answer_file)
    os.makedirs(os.path.dirname(answer_file), exist_ok=True)
    lock_path = answer_file + ".lock"
    file_lock = fasteners.InterProcessLock(lock_path)

    video_processor = VideoProcessor(
        video_folder=args.video_folder,
        annotation_dir=args.embodiedscan_folder,
        frame_sampling_strategy=args.frame_sampling_strategy,
    )

    processed_count = 0
    for i, line in enumerate(tqdm(questions)):
        if i % 10 == 0:
            print(f"[{i}/{len(questions)}] {line['id']}", flush=True)

        video_id = line["video"]
        gt = line.get("annotations", [line["conversations"][1]["value"]])
        qs = line["conversations"][0]["value"]
        cur_prompt = args.extra_prompt + qs

        # handle optional box input
        box_input = line.get("box_input", None)

        if model.config.mm_use_im_start_end:
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + "\n" + qs
        else:
            qs = DEFAULT_IMAGE_TOKEN + "\n" + qs

        conv = conv_templates["qwen_1_5"].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        input_ids = preprocess_qwen([line["conversations"][0], {"from": "gpt", "value": None}], tokenizer, has_image=True).to(model.device)

        video_dict = video_processor.process_3d_video(
            video_id,
            image_processor,
            force_sample=args.force_sample,
            frames_upbound=args.max_frame_num,
        )

        if video_dict is None:
            continue

        if box_input is not None:
            video_dict["box_input"] = box_input

        video_dict = merge_video_dict([video_dict])
        processed_count += 1

        image_tensors = video_dict.pop("images").half().to(model.device)
        for k in video_dict:
            video_dict[k] = video_dict[k].half().to(model.device)

        stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
        stopping_criteria = KeywordsStoppingCriteria([stop_str], tokenizer, input_ids)

        with torch.inference_mode():
            output_ids = model.generate(
                input_ids,
                images=image_tensors,
                modalities=["video"],
                do_sample=False,
                top_p=0.9,
                top_k=40,
                num_beams=1,
                max_new_tokens=512,
                use_cache=True,
                video_dict=video_dict,
            )

        outputs = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
        if outputs.endswith(stop_str):
            outputs = outputs[: -len(stop_str)]
        outputs = outputs.strip()

        with file_lock:
            with open(answer_file, "a") as ans_file:
                ans_file.write(
                    json.dumps(
                        {
                            "dataset": line["metadata"]["dataset"],
                            "video": video_id,
                            "sample_id": line["id"],
                            "prompt": cur_prompt,
                            "pred_response": outputs,
                            "gt_response": gt,
                            "model_id": model_name,
                            "question_type": line["metadata"]["question_type"],
                        }
                    )
                    + "\n"
                )

    print(f"[INFO] Processed {processed_count}/{len(questions)} valid samples.")
    if processed_count == 0:
        print("[WARNING] No valid scenes were processed — check dataset paths.")
    else:
        print(f"[SUCCESS] Evaluation finished. Results saved to {answer_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="facebook/opt-350m")
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--video-folder", type=str, default="data")
    parser.add_argument("--embodiedscan-folder", type=str, default="data/embodiedscan")
    parser.add_argument("--extra-prompt", type=str,
    default="The video captures a 3D scene. Please describe the scene in detail considering spatial relations, colors, and objects.\n")
    parser.add_argument("--question-file", type=str, default="tables/question.jsonl")
    parser.add_argument("--answer-file", type=str, default="answer.jsonl")
    parser.add_argument("--conv-mode", type=str, default="llava_v1")
    parser.add_argument("--n_gpu", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=0.0)
    parser.add_argument("--top_k", type=int, default=1)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--test_size", type=int, default=10000000)
    parser.add_argument("--frame_sampling_strategy", type=str, default="uniform")
    parser.add_argument("--max_frame_num", type=int, default=32)
    parser.add_argument("--force_sample", type=bool, default=True)
    parser.add_argument("--overwrite_cfg", type=bool, default=False)
    parser.add_argument("--lora-path", type=str, default=None)
    args = parser.parse_args()

    with open(os.path.expanduser(args.question_file)) as f:
        questions = json.load(f)

    scannet_posed_dir = "/cluster/project/cvg/data/scannet/posed_images"
    available_scenes = set(os.listdir(scannet_posed_dir))
    print(f"[INFO] Scene disponibili su disco: {len(available_scenes)}")
    questions = [q for q in questions if q["video"].split("/")[-1] in available_scenes]
    print(f"[INFO] Filtrate {len(questions)} domande su scene effettivamente presenti.")

    if os.path.exists(args.answer_file):
        print(f"The {args.answer_file} already exists!!!")
        exit()

    eval_model(questions, args)
