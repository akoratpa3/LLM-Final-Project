"""Masked-diffusion pretraining with the data and hyperparameters of an AR pretraining config.

    torchrun --nproc_per_node 4 diffusion/pretrain.py <pt.yaml> model_name_or_path=<diffusion dir> [key=value ...]

The LLaMA-Factory config supplies the data mixture, packing, sample order, and Trainer
arguments, so the token stream and optimizer schedule match the AR run. Only the model and the
loss differ. The loss is the LLaDA objective:
https://github.com/ML-GSAI/LLaDA/blob/main/GUIDELINES.md
By default checkpoints go to a diffusion_pt directory beside the AR output_dir, and the packed
dataset is cached under saves/tokenized so later runs skip tokenization.
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from llamafactory.data import get_dataset, get_template_and_fix_tokenizer
from llamafactory.extras.ploting import plot_loss
from llamafactory.hparams import get_train_args
from llamafactory.model import load_tokenizer
from omegaconf import OmegaConf
from transformers import AutoConfig, AutoModel, Trainer, default_data_collator

MIN_MASK_RATIO = 1e-3  # Lower bound on the masking ratio t, which the loss divides by.


class DiffusionTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        tokens = inputs["input_ids"]
        is_real = inputs["attention_mask"].bool()
        t = torch.rand(len(tokens), 1, device=tokens.device)
        mask_ratio = ((1 - MIN_MASK_RATIO) * t + MIN_MASK_RATIO).expand_as(tokens)
        is_masked = (torch.rand_like(mask_ratio) < mask_ratio) & is_real
        noisy = torch.where(is_masked, self.model.config.mask_token_id, tokens)  # model may be DDP-wrapped
        logits = model(input_ids=noisy, attention_mask=inputs["attention_mask"]).logits
        token_loss = F.cross_entropy(logits[is_masked], tokens[is_masked], reduction="none")
        return (token_loss / mask_ratio[is_masked]).sum() / is_real.sum()


def parse_args(argv):
    config = OmegaConf.load(argv[1])
    overrides = OmegaConf.from_cli(argv[2:])
    # The defaults depend on the overridden values, so that a trial run caches its own dataset.
    resolved = OmegaConf.merge(config, overrides)
    defaults = {
        "output_dir": str(Path(resolved.output_dir).parent / "diffusion_pt"),
        "tokenized_path": f"saves/tokenized/{resolved.task_setting}_{resolved.task_token_count}",
    }
    merged = OmegaConf.merge(config, defaults, overrides)
    return get_train_args(OmegaConf.to_container(merged))


def load_data(model_args, data_args, training_args):
    """Tokenize the config's data, or load it from tokenized_path when that cache exists."""
    tokenizer_module = load_tokenizer(model_args)
    template = get_template_and_fix_tokenizer(tokenizer_module["tokenizer"], data_args)
    dataset_module = get_dataset(template, model_args, data_args, training_args, stage="pt",
                                 **tokenizer_module)
    return tokenizer_module, dataset_module


if __name__ == "__main__":
    model_args, data_args, training_args, finetuning_args, _ = parse_args(sys.argv)
    tokenizer_module, dataset_module = load_data(model_args, data_args, training_args)

    if model_args.train_from_scratch:
        config = AutoConfig.from_pretrained(model_args.model_name_or_path, trust_remote_code=True)
        model = AutoModel.from_config(config, trust_remote_code=True)
        model.model.reset_parameters()  # LLaDA's own initialization, which from_config skips.
    else:  # Mid-training continues from a pretrained checkpoint.
        model = AutoModel.from_pretrained(model_args.model_name_or_path, trust_remote_code=True,
                                          torch_dtype=torch.float32)
    if training_args.gradient_checkpointing:
        # LLaDA implements checkpointing itself rather than through the transformers API.
        model.model.set_activation_checkpointing("whole_layer")
        training_args.gradient_checkpointing = False

    trainer = DiffusionTrainer(model=model, args=training_args, data_collator=default_data_collator,
                               processing_class=tokenizer_module["tokenizer"], **dataset_module)
    result = trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    trainer.save_model()
    trainer.save_metrics("train", result.metrics)
    trainer.save_state()
    if trainer.is_world_process_zero() and finetuning_args.plot_loss:
        plot_loss(training_args.output_dir)
