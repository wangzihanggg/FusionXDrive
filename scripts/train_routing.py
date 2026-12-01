"""Stage 2 — Routing Learning (paper Section 3.5).

Trains *only* the MoRo-Former router:

  * every other parameter (encoders, captioning branch, LLM) is frozen;
  * LiDAR and 4D radar inputs are independently dropped with probability
    ``--sensor_dropout`` (0.5 in the paper) to make the router robust to a missing
    or degraded sensor;
  * the supervision signal is a **pseudo label** per adaptive-routing query: the
    expert that attains the lowest captioning loss for that subtask;
  * the router is optimised with cross entropy against those pseudo labels, so no
    gradient passes through the discrete selection — no straight-through estimator
    and no load-balancing auxiliary loss is used.

Usage:
    python scripts/train_routing.py \
        --data_root ./UNISCP \
        --vqa_checkpoint save/stage1_captioning/final_model \
        --output_dir save/stage2_routing
"""

import argparse
import json
import logging
import os
import random
import sys

import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoTokenizer

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from fusionxdrive.dataset import UniscpDataCollator, UniscpDataset
from fusionxdrive.moro_former import ADAPTIVE_TASKS, EXPERT_NAMES, NUM_EXPERTS
from fusionxdrive.model_vqa import MultiModalVLM, MultiModalVLMConfig

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

IGNORE_INDEX = -100


def parse_args():
    p = argparse.ArgumentParser(description="Stage 2: MoRo-Former routing learning")
    p.add_argument("--data_root", required=True)
    p.add_argument("--vqa_checkpoint", required=True, help="stage-1 output directory")
    p.add_argument("--output_dir", default="save/stage2_routing")
    p.add_argument("--llm_model_path", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--vision_model_path", default="facebook/dinov3-base")
    p.add_argument("--num_query_tokens", type=int, default=64)
    p.add_argument("--qformer_layers", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--learning_rate", type=float, default=1e-3)
    p.add_argument("--num_epochs", type=int, default=5)
    p.add_argument("--sensor_dropout", type=float, default=0.5,
                   help="independent drop probability for LiDAR and 4D radar (paper: 0.5)")
    p.add_argument("--max_steps", type=int, default=-1)
    p.add_argument("--log_every", type=int, default=20)
    p.add_argument("--save_every", type=int, default=500)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--max_lidar_points", type=int, default=40000)
    p.add_argument("--max_radar_points", type=int, default=16000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sequences", nargs="+", default=None)
    return p.parse_args()


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def freeze_except_router(model):
    """Freeze everything except ``model.qformer.router`` (paper Section 3.5)."""
    for param in model.parameters():
        param.requires_grad_(False)
    router_params = []
    for name, param in model.named_parameters():
        if "router" in name.split("."):        # router.* and qformer.router.*
            param.requires_grad_(True)
            router_params.append(param)
    if not router_params:
        raise RuntimeError("no router parameters found in the model")
    model.eval()                      # frozen experts / captioning branch
    model.qformer.router.train()      # only the router keeps training behaviour
    return router_params


def apply_sensor_dropout(batch, prob, generator=None):
    """Independently zero the LiDAR / 4D radar returns of each sample.

    A dropped sensor is represented by an all-zero point cloud, which is the
    deterministic "no information" input for the point encoders.
    """
    if prob <= 0.0:
        return batch
    batch_size = len(batch["lidar_points"]) if batch.get("lidar_points") is not None else 0
    for name in ("lidar_points", "radar_points"):
        points = batch.get(name)
        if points is None:
            continue
        for index in range(batch_size):
            if random.random() < prob:
                tensor = points[index]
                if torch.is_tensor(tensor):
                    points[index] = torch.zeros_like(tensor)
    return batch


def per_sample_caption_loss(logits, labels, pad_token_id):
    """Cross entropy of the captioning branch, averaged over the answer tokens."""
    vocab = logits.shape[-1]
    token_loss = F.cross_entropy(
        logits.reshape(-1, vocab),
        labels.reshape(-1).to(logits.device),
        ignore_index=pad_token_id,
        reduction="none",
    ).view(labels.shape[0], -1)
    mask = (labels != pad_token_id).to(token_loss.dtype)
    return (token_loss * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)


def pseudo_labels(model, inputs, pad_token_id, task_ids=None):
    """Expert with the lowest captioning loss, per adaptive subtask.

    ``task_ids`` (optional, [B]) selects the subtask of each sample; when absent the
    pseudo label is computed per sample, which is the granularity of the released
    UniSCP target (one structured caption per frame).
    """
    losses = []
    for expert in range(NUM_EXPERTS):
        with torch.no_grad():
            outputs = model(**inputs, forced_expert=expert)
            losses.append(per_sample_caption_loss(outputs.logits, inputs["labels"], pad_token_id))
    stacked = torch.stack(losses, dim=0)      # [E, B]
    if task_ids is None:
        return stacked.argmin(dim=0), stacked   # [B]
    labels = torch.zeros(stacked.shape[1], dtype=torch.long, device=stacked.device)
    for task in sorted(set(int(t) for t in task_ids)):
        columns = [i for i, t in enumerate(task_ids) if int(t) == task]
        winner = stacked[:, columns].mean(dim=1).argmin()
        for i in columns:
            labels[i] = winner
    return labels, stacked


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    config = MultiModalVLMConfig(
        llm_model_path=args.llm_model_path,
        vision_model_path=args.vision_model_path,
        freeze_vision_model=True,
        freeze_llm_model=True,
        qformer_dim=512,
        qformer_layers=args.qformer_layers,
        qformer_heads=8,
        num_query_tokens=args.num_query_tokens,
        lidar_output_dim=256,
        radar_output_dim=256,
        image_pad_num=args.num_query_tokens,
    )
    model = MultiModalVLM(config)
    checkpoint = os.path.join(args.vqa_checkpoint, "pytorch_model.bin")
    if os.path.exists(checkpoint):
        state = torch.load(checkpoint, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        missing, unexpected = model.load_state_dict(state, strict=False)
        logger.info("loaded stage-1 weights (missing=%d, unexpected=%d)",
                    len(missing), len(unexpected))
    else:
        logger.warning("no pytorch_model.bin under %s: router will start from the "
                       "random initialisation", args.vqa_checkpoint)
    model.to(device)

    tokenizer = AutoTokenizer.from_pretrained(config.llm_model_path)
    processor = AutoImageProcessor.from_pretrained(args.vision_model_path)
    if "<|image_pad|>" not in tokenizer.get_vocab():
        tokenizer.add_special_tokens({"additional_special_tokens": ["<|image_pad|>"]})
        model.llm_model.resize_token_embeddings(len(tokenizer))
        model.tokenizer = tokenizer

    dataset = UniscpDataset(
        data_root=args.data_root,
        sequences=args.sequences,
        tokenizer=tokenizer,
        processor=processor,
        image_pad_num=config.image_pad_num,
        max_lidar_points=args.max_lidar_points,
        max_radar_points=args.max_radar_points,
        lidar_pc_range=config.lidar_pc_range,
        radar_pc_range=config.radar_pc_range,
    )
    if len(dataset) == 0:
        raise RuntimeError("no samples found under %s" % args.data_root)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, collate_fn=UniscpDataCollator(tokenizer))

    router_params = freeze_except_router(model)
    logger.info("trainable router parameters: %s",
                {n: tuple(p.shape) for n, p in model.named_parameters() if p.requires_grad})
    optimiser = torch.optim.AdamW(router_params, lr=args.learning_rate, weight_decay=0.0)
    pad_id = tokenizer.pad_token_id

    step, history = 0, []
    for epoch in range(args.num_epochs):
        for batch in loader:
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            batch = apply_sensor_dropout(batch, args.sensor_dropout)
            inputs = {
                "input_ids": batch["input_ids"],
                "labels": batch["labels"],
                "attention_mask": batch.get("attention_mask"),
                "pixel_values": batch.get("pixel_values"),
                "lidar_points": batch.get("lidar_points"),
                "radar_points": batch.get("radar_points"),
            }
            targets, expert_losses = pseudo_labels(
                model, inputs, pad_id, task_ids=batch.get("task_ids"))

            outputs = model(**inputs)
            logits = model.qformer.get_router_logits()
            if logits is None:
                continue
            num_queries = logits.shape[1]
            query_targets = targets.unsqueeze(1).expand(-1, num_queries).reshape(-1)
            loss = F.cross_entropy(logits.reshape(-1, NUM_EXPERTS), query_targets)

            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(router_params, 1.0)
            optimiser.step()

            step += 1
            if step % args.log_every == 0:
                share = torch.bincount(targets, minlength=NUM_EXPERTS).float() / targets.numel()
                logger.info("step %d | ce %.4f | pseudo %s",
                            step, loss.item(),
                            {EXPERT_NAMES[i]: round(float(share[i]), 3) for i in range(NUM_EXPERTS)})
                history.append({"step": step, "ce": float(loss.item()),
                                "pseudo_share": share.tolist()})
            if args.save_every and step % args.save_every == 0:
                torch.save({"router": model.qformer.router.state_dict(), "step": step},
                           os.path.join(args.output_dir, "router_step%d.pt" % step))
            if args.max_steps > 0 and step >= args.max_steps:
                break
        if args.max_steps > 0 and step >= args.max_steps:
            break

    torch.save({"router": model.qformer.router.state_dict(), "step": step},
               os.path.join(args.output_dir, "router_final.pt"))
    with open(os.path.join(args.output_dir, "routing_log.json"), "w", encoding="utf-8") as handle:
        json.dump({"steps": step, "sensor_dropout": args.sensor_dropout,
                   "adaptive_tasks": ADAPTIVE_TASKS, "history": history}, handle, indent=2)
    logger.info("saved router to %s", args.output_dir)


if __name__ == "__main__":
    main()
