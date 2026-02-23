import torch
from torch.utils.data import Dataset
import torch.nn.functional as F
import math
from safetensors.torch import save_file
import datasets

import os
import json
from torch.utils.data import Dataset
from PIL import Image

from tqdm import tqdm
from bitsandbytes.optim import AdamW
import wandb

from ..torch.weights import load_weights_into_model
from ..torch.moondream import MoondreamModel, MoondreamConfig, text_encoder
from ..torch.text import _produce_hidden
from ..torch.region import (
    decode_coordinate,
    decode_size,
    encode_coordinate,
    encode_size,
)


# This is a intended to be a basic starting point. Your optimal hyperparams and data may be different.
MODEL_PATH = "/export/home/0teegen/moondream/models/moondream_base.safetensors"
LR = 3e-5
EPOCHS = 50
GRAD_ACCUM_STEPS = 64


def lr_schedule(step, max_steps):
    x = step / max_steps
    if x < 0.1:
        return 0.1 * LR + 0.9 * LR * x / 0.1
    else:
        return 0.1 * LR + 0.9 * LR * (1 + math.cos(math.pi * (x - 0.1))) / 2


def region_loss(
    hidden_states: torch.Tensor,
    w,
    labels: torch.Tensor,
    c_idx: torch.Tensor,
    s_idx: torch.Tensor,
):
    l_idx = torch.arange(len(labels))

    c_idx = c_idx - 1
    c_hidden = hidden_states[:, c_idx, :]
    c_logits = decode_coordinate(c_hidden, w)
    c_labels = labels[(l_idx % 4) < 2]

    c_loss = F.cross_entropy(
        c_logits.view(-1, c_logits.size(-1)),
        c_labels,
    )

    s_idx = s_idx - 1
    s_hidden = hidden_states[:, s_idx, :]
    s_logits = decode_size(s_hidden, w).view(-1, 1024)
    s_labels = labels[(l_idx % 4) >= 2]

    s_loss = F.cross_entropy(s_logits, s_labels)

    return c_loss + s_loss


class WasteDetection(Dataset):
    def __init__(self, split: str = "train"):
        self.dataset: datasets.Dataset = datasets.load_dataset(
            "moondream/waste_detection", split=split
        )
        self.dataset = self.dataset.shuffle(seed=111)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        row = self.dataset[idx]
        image = row["image"]
        boxes = row["boxes"]
        labels = row["labels"]

        objects = {}
        for box, label in zip(boxes, labels):
            objects.setdefault(label, []).append(box)

        flat_boxes = []
        class_names = []
        for label, box_list in objects.items():
            for b in box_list:
                flat_boxes.append(b)
                class_names.append(label)

        flat_boxes = torch.as_tensor(flat_boxes, dtype=torch.float16)
        image_id = torch.tensor([idx], dtype=torch.int64)

        return {
            "image": image,
            "boxes": flat_boxes,
            "class_names": class_names,
            "image_id": image_id,
        }

class IdentifierDetection(Dataset):
    def __init__(self, root_dir="data", split="train"):
        self.root_dir = os.path.join(root_dir, split)
        self.files = [
            f for f in os.listdir(self.root_dir)
            if f.endswith(".json")
        ]
        self.files.sort()

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        json_file = self.files[idx]
        json_path = os.path.join(self.root_dir, json_file)

        with open(json_path, "r") as f:
            data = json.load(f)

        image_path = os.path.join(self.root_dir, data["imagePath"])
        image = Image.open(image_path).convert("RGB")
        W, H = image.size

        boxes = []
        class_names = []

        for shape in data["shapes"]:
            pts = shape["points"]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]

            xmin = min(xs); ymin = min(ys)
            xmax = max(xs); ymax = max(ys)

            # optional: kleines padding schon hier (nur wenn du willst)
            pad = 0.05
            bw = xmax - xmin
            bh = ymax - ymin
            xmin -= bw * pad; xmax += bw * pad
            ymin -= bh * pad; ymax += bh * pad

            # clamp to image bounds
            xmin = max(0.0, min(float(xmin), W - 1.0))
            ymin = max(0.0, min(float(ymin), H - 1.0))
            xmax = max(0.0, min(float(xmax), W - 1.0))
            ymax = max(0.0, min(float(ymax), H - 1.0))

            # convert to (x, y, w, h) normalized
            x = xmin / W
            y = ymin / H
            w = max((xmax - xmin) / W, 1.0 / 1024.0)
            h = max((ymax - ymin) / H, 1.0 / 1024.0)

            boxes.append([x, y, w, h])
            class_names.append("trailer_id")  # oder dein fixierter Klassenstring

        boxes = torch.as_tensor(boxes, dtype=torch.float16)
        image_id = torch.tensor([idx], dtype=torch.int64)

        return {"image": image, "boxes": boxes, "class_names": class_names, "image_id": image_id}


def main():
    if torch.cuda.is_available():
        torch.set_default_device("cuda")
    elif torch.backends.mps.is_available():
        torch.set_default_device("mps")

    wandb.init(
        project="Moondream",
        entity="jana-teegen-university-of-hamburg",
        config={
            "EPOCHS": EPOCHS,
            "GRAD_ACCUM_STEPS": GRAD_ACCUM_STEPS,
            "LR": LR,
        },
    )

    config = MoondreamConfig()
    model = MoondreamModel(config)
    load_weights_into_model(MODEL_PATH, model)

    # If you are struggling with GPU memory, try AdamW8Bit
    optimizer = AdamW(
        [{"params": model.region.parameters()}],
        lr=LR,
        betas=(0.9, 0.95),
        eps=1e-6,
    )

    #dataset = WasteDetection()
    dataset = IdentifierDetection(root_dir="data", split="train")
    eval_dataset = IdentifierDetection(root_dir="data", split="eval")

    total_steps = EPOCHS * len(dataset) // GRAD_ACCUM_STEPS
    pbar = tqdm(total=total_steps)

    i = 0
    for epoch in range(EPOCHS):
        for sample in dataset:
            i += 1

            with torch.no_grad():
                img_emb = model._run_vision_encoder(sample["image"])
                bos_emb = text_encoder(
                    torch.tensor(
                        [[model.config.tokenizer.bos_id]], device=model.device
                    ),
                    model.text,
                )
                eos_emb = text_encoder(
                    torch.tensor(
                        [[model.config.tokenizer.eos_id]], device=model.device
                    ),
                    model.text,
                )

            boxes_by_class = {}
            for box, cls in zip(sample["boxes"], sample["class_names"]):
                boxes_by_class.setdefault(cls, []).append(box)

            total_loss = 0.0
            for class_name, boxes_list in boxes_by_class.items():
                with torch.no_grad():
                    instruction = f"\n\nDetect: {class_name}\n\n"
                    instruction_tokens = model.tokenizer.encode(instruction).ids
                    instruction_emb = text_encoder(
                        torch.tensor([[instruction_tokens]], device=model.device),
                        model.text,
                    ).squeeze(0)

                cs_emb = []
                cs_labels = []
                c_idx = []
                s_idx = []
                for bb in boxes_list:
                    l_cs = len(cs_emb)
                    cs_emb.extend(
                        [
                            encode_coordinate(bb[0].unsqueeze(0), model.region),
                            encode_coordinate(bb[1].unsqueeze(0), model.region),
                            encode_size(bb[2:4], model.region),
                        ]
                    )
                    c_idx.extend([l_cs, l_cs + 1])
                    s_idx.append(l_cs + 2)

                    # Create coordinate bin labels - unchanged
                    # coord_labels = [
                    #     min(max(torch.round(p * 1023), 0), 1023) for p in bb[:2]
                    # ]

                    coord_labels = [
                        int(torch.clamp(torch.round(p * 1023), 0, 1023).item())
                        for p in bb[:2]
]

                    # Create size bin labels using log-scale mapping
                    s_log2_bins = []
                    # for s_val in bb[2:4]:
                    #     s_val = float(s_val)
                    #     s_clamped = max(s_val, 1 / 1024)
                    #     s_log2 = math.log2(s_clamped)
                    #     mapped = (s_log2 + 10.0) / 10.0 * 1023.0
                    #     s_bin = int(round(mapped))
                    #     s_bin = max(min(s_bin, 1023), 0)
                    #     s_log2_bins.append(s_bin)
                    for s_val in bb[2:4]:
                        s_val = float(s_val)  # -> Python float
                        s_clamped = max(s_val, 1 / 1024)
                        s_log2 = math.log2(s_clamped)
                        mapped = (s_log2 + 10.0) / 10.0 * 1023.0
                        s_bin = int(round(mapped))
                        s_bin = max(min(s_bin, 1023), 0)
                        s_log2_bins.append(s_bin)

                    # Combine coordinate and size bin labels
                    cs_labels.extend(coord_labels + s_log2_bins)
                    #fix as in github
                    # cs_labels.extend(
                    #     [
                    #         int(torch.clamp(torch.round(p * 1023), 0, 1023).item())
                    #         for p in bb
                    #     ]
                    # )

                if len(cs_emb) == 0:
                    continue
                cs_emb = torch.stack(cs_emb)

                inputs_embeds = torch.cat(
                    [bos_emb, img_emb[None], instruction_emb, cs_emb[None], eos_emb],
                    dim=1,
                )
                prefix = inputs_embeds.size(1) - cs_emb.size(0)
                c_idx = torch.tensor(c_idx) + prefix
                s_idx = torch.tensor(s_idx) + prefix

                hidden = _produce_hidden(
                    inputs_embeds=inputs_embeds, w=model.text, config=config.text
                )
                
                assert all(isinstance(x, int) for x in cs_labels), (type(cs_labels[0]), cs_labels[:10])
                loss = region_loss(
                    hidden_states=hidden,
                    w=model.region,
                    labels=torch.tensor(cs_labels, dtype=torch.int64),
                    c_idx=c_idx,
                    s_idx=s_idx,
                )
                total_loss += loss

            total_loss.backward()

            if i % GRAD_ACCUM_STEPS == 0:
                optimizer.step()
                if (i % (GRAD_ACCUM_STEPS * 200) == 0):
                    model.eval()
                    with torch.no_grad():
                        losses = []
                        for j in range(min(20, len(eval_dataset))):
                            sample = eval_dataset[j]
                            # ... gleiche loss-berechnung wie train, aber ohne backward
                            losses.append(total_loss_eval.item())
                    wandb.log({"loss/eval": sum(losses)/len(losses)})
                    model.train()
                optimizer.zero_grad()

                lr_val = lr_schedule(i / GRAD_ACCUM_STEPS, total_steps)
                for param_group in optimizer.param_groups:
                    param_group["lr"] = lr_val
                pbar.set_postfix(
                    {"step": i // GRAD_ACCUM_STEPS, "loss": total_loss.item()}
                )
                pbar.update(1)
                wandb.log(
                    {
                        "loss/train": total_loss.item(),
                        "lr": optimizer.param_groups[0]["lr"],
                    }
                )
        save_file(
            model.state_dict(),
            f"data/moondream_region_epoch_{epoch+1:03d}.safetensors",
        )
    wandb.finish()

    # Replace with your desired output location.
    save_file(
        model.state_dict(),
        "data/moondream_finetune.safetensors",
    )


if __name__ == "__main__":
    """
    Replace paths with your appropriate paths.
    To run: python -m moondream.finetune.finetune_region

    1 epoch of fine-tuning on the example 'Waste Detection' dataset results in an
    increase in mAP from 61.82 to 69.82.
    """
    main()





"""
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

export WANDB_API_KEY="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"
export WANDB_ENTITY="jana-teegen"
export WANDB_PROJECT="trailer_id_detection"
"""