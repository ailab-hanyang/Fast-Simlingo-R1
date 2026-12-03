import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from simlingo_training.models.adaptors.adaptors import AdaptorList, DrivingAdaptor, LanguageAdaptor
from simlingo_training.models.checkpoint import checkpoint_run_dir, load_model_checkpoint
from simlingo_training.models.utils import summarise_losses


class TinySimlingo(nn.Module):
    """Small contextual backbone that exercises the real action/language adaptors."""

    def __init__(self, diffusion=True):
        super().__init__()
        language = nn.Module()
        language.embed_tokens = nn.Embedding(32, 16)
        language.lm_head = nn.Linear(16, 32)
        self.backbone = nn.GRU(16, 16, batch_first=True)
        self.adaptors = AdaptorList(
            driving=DrivingAdaptor(16, predict_route_as_wps=True, speed_wps_mode='2d',
                                   use_diffusion=diffusion, diffusion_steps=3),
            language=LanguageAdaptor(SimpleNamespace(model=language)),
        )

    def forward(self, example, inference=False):
        inputs = self.adaptors(example, inference=inference)
        features, _ = self.backbone(inputs['inputs'])
        logits = self.adaptors.language.lm_head(features)
        if inference:
            driving = self.adaptors.split_outputs_by_adaptor(inputs, features)['driving']
            return self.adaptors.driving.get_predictions(driving)
        losses = self.adaptors.compute_loss(features, logits, inputs, example)
        return summarise_losses({k: v for k, v in losses.items() if k.endswith('_loss')}).loss


def example_batch():
    ids = torch.tensor([[0, 0, 1, 2, 3], [1, 2, 3, 4, 5]])
    valid = ids.ne(0)
    prompt = SimpleNamespace(phrase_ids=ids, phrase_valid=valid, loss_masking=valid)
    return SimpleNamespace(
        driving_input=SimpleNamespace(camera_images=torch.zeros(2, 1), prompt=prompt, prompt_inference=prompt),
        driving_label=SimpleNamespace(path=torch.randn(2, 20, 2).cumsum(1),
                                      waypoints=torch.randn(2, 10, 2).cumsum(1)),
    )


class DiffusionActionExpertTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(2)

    def test_training_checkpoint_and_inference(self):
        model = TinySimlingo()
        example = example_batch()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        before = model.adaptors.driving.action_expert.output[-1].weight.detach().clone()
        loss = model(example)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(model.backbone.weight_ih_l0.grad)
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.adaptors.driving.action_expert.parameters()))
        optimizer.step()
        self.assertFalse(torch.equal(before, model.adaptors.driving.action_expert.output[-1].weight))

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / '.hydra').mkdir()
            (run / '.hydra' / 'config.yaml').write_text('model: {}', encoding='utf-8')
            checkpoint = run / 'checkpoints' / 'epoch=001.ckpt'
            checkpoint.mkdir(parents=True)
            torch.save(model.state_dict(), checkpoint / 'pytorch_model.pt')
            lightning = checkpoint.parent / 'lightning.ckpt'
            torch.save({'state_dict': model.state_dict()}, lightning)
            self.assertEqual(checkpoint_run_dir(checkpoint / 'pytorch_model.pt'), run.resolve())
            self.assertEqual(checkpoint_run_dir(lightning), run.resolve())

            with torch.inference_mode():
                torch.manual_seed(11)
                expected = model.eval()(example, inference=True)
                for path in (checkpoint, checkpoint / 'pytorch_model.pt', lightning):
                    restored = TinySimlingo().eval()
                    load_model_checkpoint(restored, path)
                    torch.manual_seed(11)
                    actual = restored(example, inference=True)
                    self.assertEqual(actual['route'].shape, (2, 20, 2))
                    self.assertEqual(actual['speed_wps'].shape, (2, 10, 2))
                    for key in expected:
                        torch.testing.assert_close(actual[key], expected[key])

    def test_legacy_weights_are_only_accepted_as_training_warm_start(self):
        old = TinySimlingo(diffusion=False)
        new = TinySimlingo()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'legacy.pt'
            torch.save(old.state_dict(), path)
            with self.assertRaises(RuntimeError):
                load_model_checkpoint(TinySimlingo(), path)
            load_model_checkpoint(new, path, warm_start=True)
            torch.testing.assert_close(old.backbone.weight_ih_l0, new.backbone.weight_ih_l0)
            torch.testing.assert_close(old.adaptors.driving.query_embeds_wps, new.adaptors.driving.query_embeds_wps)

    def test_bfloat16_sampling_preserves_float32_actions(self):
        adaptor = DrivingAdaptor(16, predict_route_as_wps=True, speed_wps_mode='2d',
                                 use_diffusion=True, diffusion_steps=3).bfloat16()
        with torch.inference_mode():
            output = adaptor.get_predictions(torch.randn(2, 30, 16, dtype=torch.bfloat16))
        for values in output.values():
            self.assertEqual(values.dtype, torch.float32)
            self.assertTrue(torch.isfinite(values).all())


if __name__ == '__main__':
    unittest.main()
