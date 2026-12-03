import tempfile
import unittest
from pathlib import Path

import torch

from simlingo_training.models.checkpoint import load_model_checkpoint
from simlingo_training.models.grpo import DiffusionGRPO, group_advantages, trajectory_rewards
from test_diffusion_action_expert import TinySimlingo, example_batch


class DiffusionGRPOTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)

    def test_group_normalization_and_reward(self):
        rewards = torch.tensor([[1., 2., 3.], [100., 100., 100.]])
        advantages = group_advantages(rewards)
        torch.testing.assert_close(advantages.mean(dim=1), torch.zeros(2))
        torch.testing.assert_close(advantages[1], torch.zeros(3))
        labels = {'route': torch.zeros(2, 20, 2)}
        predictions = {'route': torch.stack([torch.zeros(20, 2), torch.ones(20, 2)])}
        scores = trajectory_rewards(predictions, labels)
        self.assertGreater(scores[0], scores[1])

    def test_sft_to_grpo_to_inference(self):
        sft = TinySimlingo()
        model = TinySimlingo()
        driving = model.adaptors.driving
        driving.grpo = DiffusionGRPO(driving.action_expert, group_size=3)
        model.requires_grad_(False)
        driving.action_expert.requires_grad_(True)
        example = example_batch()

        with tempfile.TemporaryDirectory() as tmp:
            sft_path = Path(tmp) / 'sft.pt'
            torch.save(sft.state_dict(), sft_path)
            load_model_checkpoint(model, sft_path, warm_start=True)
            for policy, reference, original in zip(driving.action_expert.parameters(),
                                                    driving.grpo.reference.parameters(),
                                                    sft.adaptors.driving.action_expert.parameters()):
                torch.testing.assert_close(policy, original)
                torch.testing.assert_close(reference, original)
                self.assertFalse(reference.requires_grad)

            with torch.no_grad():
                inputs = model.adaptors(example)
                features, _ = model.backbone(inputs['inputs'])
                features = model.adaptors.split_outputs_by_adaptor(inputs, features)['driving']
            labels = driving._action_labels(example.driving_label)
            optimizer = torch.optim.AdamW(driving.action_expert.parameters(), lr=1e-3)
            ref_before = [p.detach().clone() for p in driving.grpo.reference.parameters()]
            policy_before = driving.action_expert.output[-1].weight.detach().clone()
            loss, logs = driving.grpo(driving.action_expert, features, driving.action_mask,
                                      driving._split_actions, labels)
            self.assertTrue(torch.isfinite(loss))
            torch.testing.assert_close(logs['ratio'], torch.tensor(1.), atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(logs['kl'], torch.tensor(0.), atol=1e-5, rtol=0)
            self.assertGreater(logs['reward_std'].item(), 0)
            loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in driving.action_expert.parameters()))
            self.assertGreater(driving.action_expert.output[-1].weight.grad.norm().item(), 0)
            optimizer.step()
            self.assertFalse(torch.equal(driving.action_expert.output[-1].weight, policy_before))
            for parameter, original in zip(driving.grpo.reference.parameters(), ref_before):
                self.assertIsNone(parameter.grad)
                torch.testing.assert_close(parameter, original)
            self.assertIsNone(model.backbone.weight_ih_l0.grad)

            _, after = driving.grpo(driving.action_expert, features, driving.action_mask,
                                    driving._split_actions, labels)
            self.assertGreater(after['kl'].item(), 0)

            grpo_path = Path(tmp) / 'grpo.pt'
            torch.save(model.state_dict(), grpo_path)
            restored = TinySimlingo()
            restored.adaptors.driving.grpo = DiffusionGRPO(restored.adaptors.driving.action_expert, group_size=3)
            load_model_checkpoint(restored, grpo_path)
            with torch.inference_mode():
                torch.manual_seed(12)
                expected = model.eval()(example, inference=True)
                torch.manual_seed(12)
                actual = restored.eval()(example, inference=True)
            for name in expected:
                torch.testing.assert_close(actual[name], expected[name])


if __name__ == '__main__':
    unittest.main()
