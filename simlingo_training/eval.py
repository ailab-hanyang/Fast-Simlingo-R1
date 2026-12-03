"""Offline Simlingo inference from a trained checkpoint and its saved config."""

import hydra
import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf
from pytorch_lightning import Trainer
from transformers import AutoProcessor, AutoTokenizer

from simlingo_training.config import TrainConfig
from simlingo_training.models.checkpoint import checkpoint_run_dir, load_model_checkpoint


@hydra.main(config_path="config", config_name="config", version_base="1.1")
def main(cfg: TrainConfig):
    if cfg.checkpoint is None:
        raise ValueError('Pass checkpoint=/path/to/trained/checkpoint')
    if cfg.eval_mode not in ('QA', 'commentary', 'Dreaming'):
        raise ValueError(f'Unknown eval_mode: {cfg.eval_mode}')

    checkpoint = hydra.utils.to_absolute_path(cfg.checkpoint)
    run_dir = checkpoint_run_dir(checkpoint)
    saved = OmegaConf.load(run_dir / '.hydra' / 'config.yaml')
    data_cfg = saved.data_module
    data_cfg.batch_size = cfg.data_module.batch_size
    data_cfg.num_workers = cfg.data_module.num_workers
    data_cfg.driving_dataset = None
    data_cfg.dreamer_dataset = None
    data_cfg.qa_dataset = cfg.data_module.qa_dataset if cfg.eval_mode != 'Dreaming' else None
    data_cfg.insteval_dataset = cfg.data_module.insteval_dataset if cfg.eval_mode == 'Dreaming' else None
    data_cfg.base_dataset.img_augmentation = False
    data_cfg.base_dataset.img_shift_augmentation = False
    if cfg.eval_mode == 'Dreaming':
        data_cfg.base_dataset.use_safety_flag = True
    else:
        data_cfg.base_dataset.use_commentary = cfg.eval_mode == 'commentary'
        data_cfg.base_dataset.use_qa = cfg.eval_mode == 'QA'

    torch.set_float32_matmul_precision('high')
    pl.seed_everything(cfg.seed, workers=True)
    variant = saved.model.language_model.variant
    processor_type = AutoTokenizer if '2B' in variant else AutoProcessor
    processor = processor_type.from_pretrained(variant, trust_remote_code=True, use_fast=False)
    cache_dir = f"pretrained/{saved.model.vision_model.variant.split('/')[1]}"

    data_module = hydra.utils.instantiate(
        data_cfg, processor=processor, encoder_variant=saved.model.vision_model.variant,
        llm_variant=variant, predict=True, _recursive_=False,
    )
    model = hydra.utils.instantiate(
        saved.model, cfg_data_module=data_cfg, processor=processor,
        cache_dir=cache_dir, _recursive_=False,
    )
    load_model_checkpoint(model, checkpoint)
    model.prediction_output_dir = run_dir / 'predictions'
    model.eval()

    trainer = Trainer(
        accelerator='gpu' if cfg.gpus > 0 else 'cpu',
        devices=max(cfg.gpus, 1),
        precision=cfg.precision if cfg.gpus > 0 else '32-true',
        logger=False,
    )
    trainer.predict(model, data_module, return_predictions=False)


if __name__ == '__main__':
    main()
