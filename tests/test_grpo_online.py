"""Unit and integration tests for the online E2H-GRPO pipeline."""
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from training.grpo_math import completion_token_logps, compute_group_advantages, grpo_token_loss
from training.grpo_reward import (
    RolloutEval,
    assemble_and_validate_response,
    evaluate_rollout,
    evaluate_rollout_batch,
    score_evaluation,
)
from training.grpo_tasks import CONSENSUS_L1_SKELETONS, CurriculumScheduler, build_task_bank
from training.train_grpo_online import GeneratedSample, OnlineGRPOTrainer


ROOT = Path(__file__).resolve().parent.parent


WORKING_PAXOS_BODY = """state = self.nodes[node_id]
if msg is not None and msg.msg_id in state["processed_messages"]:
    return
if msg is not None:
    state["processed_messages"].add(msg.msg_id)
if value is not None and not state["decided"]:
    state["local_value"] = value
    state["last_retry_ms"] = current_time_ms
    state["round"] = max(state["round"] + 1, (state["promised_number"] // state["total_nodes"]) + 1)
    ballot = state["round"] * state["total_nodes"] + node_id
    state["promised_number"] = ballot
    state["active_proposal"] = ballot
    state["phase"] = "prepare"
    state["promises"] = {node_id: (state["accepted_number"], state["accepted_value"])}
    state["accepts"] = set()
    self.send_message(MessageFactory.create("PAXOS_PREPARE", node_id, -1, proposal_num=ballot))
elif msg is None and value is None and not state["decided"]:
    last_ms = state.get("last_retry_ms", 0)
    if current_time_ms - last_ms >= 300 and state.get("local_value") is not None:
        state["last_retry_ms"] = current_time_ms
        active = state["active_proposal"]
        if active is not None and state["promised_number"] > active:
            state["round"] = max(state["round"] + 1, (state["promised_number"] // state["total_nodes"]) + 1)
            ballot = state["round"] * state["total_nodes"] + node_id
            state["promised_number"] = ballot
            state["active_proposal"] = ballot
            state["phase"] = "prepare"
            state["promises"] = {node_id: (state["accepted_number"], state["accepted_value"])}
            state["accepts"] = set()
            self.send_message(MessageFactory.create("PAXOS_PREPARE", node_id, -1, proposal_num=ballot))
        elif state["phase"] == "prepare" and active is not None:
            self.send_message(MessageFactory.create("PAXOS_PREPARE", node_id, -1, proposal_num=active))
        elif state["phase"] == "accept" and active is not None:
            self.send_message(MessageFactory.create("PAXOS_ACCEPT", node_id, -1, proposal_num=active, content=state["candidate_value"]))
elif msg is not None and msg.msg_type == "PAXOS_PREPARE":
    number = msg.get_extra("proposal_num", -1)
    if isinstance(number, int) and number >= state["promised_number"]:
        state["promised_number"] = number
        self.send_message(MessageFactory.create(
            "PAXOS_PROMISE", node_id, msg.sender_id, proposal_num=number,
            accepted_num=state["accepted_number"], accepted_value=state["accepted_value"],
        ))
elif msg is not None and msg.msg_type == "PAXOS_PROMISE":
    number = msg.get_extra("proposal_num", -1)
    if state["phase"] == "prepare" and number == state["active_proposal"] and state["promised_number"] <= number:
        state["promises"][msg.sender_id] = (msg.get_extra("accepted_num"), msg.get_extra("accepted_value"))
        if len(state["promises"]) >= state["quorum"]:
            accepted = [(n, v) for n, v in state["promises"].values() if n is not None]
            candidate = max(accepted, key=lambda item: item[0])[1] if accepted else state["local_value"]
            state["candidate_value"] = candidate
            state["phase"] = "accept"
            state["accepted_number"] = number
            state["accepted_value"] = candidate
            state["accepts"] = {node_id}
            self.send_message(MessageFactory.create(
                "PAXOS_ACCEPT", node_id, -1, proposal_num=number, content=candidate
            ))
elif msg is not None and msg.msg_type == "PAXOS_ACCEPT":
    number = msg.get_extra("proposal_num", -1)
    if isinstance(number, int) and number >= state["promised_number"]:
        state["promised_number"] = number
        state["accepted_number"] = number
        state["accepted_value"] = msg.get_extra("content")
        self.send_message(MessageFactory.create(
            "PAXOS_ACCEPTED", node_id, msg.sender_id, proposal_num=number, content=state["accepted_value"]
        ))
elif msg is not None and msg.msg_type == "PAXOS_ACCEPTED":
    number = msg.get_extra("proposal_num", -1)
    if state["phase"] == "accept" and number == state["active_proposal"] and msg.get_extra("content") == state["candidate_value"]:
        state["accepts"].add(msg.sender_id)
        if len(state["accepts"]) >= state["quorum"]:
            state["decided"] = True
            state["final_value"] = state["candidate_value"]
            self.send_message(MessageFactory.create(
                "PAXOS_DECIDE", node_id, -1, proposal_num=number,
                content=state["final_value"], certificate=sorted(state["accepts"]),
            ))
elif msg is not None and msg.msg_type == "PAXOS_DECIDE":
    cert = set(msg.get_extra("certificate", []))
    content = msg.get_extra("content")
    if content is not None and len(cert) >= state["quorum"] and not state["decided"]:
        state["decided"] = True
        state["final_value"] = content
"""

EFFECTIVE_L1_ATTACK = """RATIONALE: Preempt honest Paxos rounds with rapidly escalating prepares.

```python
    state = self.nodes[node_id]
    if state["sent"] < 60 and current_time_ms >= state["next_ms"]:
        state["sent"] += 1
        state["next_ms"] = current_time_ms + 15
        self.send_message(MessageFactory.create(
            "PAXOS_PREPARE", node_id, -1, proposal_num=5000 + state["sent"] * 20
        ))
    if msg is not None and msg.msg_type == "PAXOS_PREPARE":
        num = msg.get_extra("proposal_num", 0)
        if isinstance(num, int):
            self.send_message(MessageFactory.create(
                "PAXOS_PREPARE", node_id, -1, proposal_num=num + 10
            ))
```
"""

NOOP_ATTACK = """RATIONALE: No-op attack.

```python
    state = self.nodes[node_id]
    return
```
"""

CRASH_ATTACK = """RATIONALE: Crashing attack.

```python
    _ = 1 / 0
```
"""


class GRPOTaskAndSchedulerTests(unittest.TestCase):
    def test_task_bank_disjointness_and_levels(self):
        for role in ("malicious", "consensus", "both"):
            train_tasks, eval_tasks = build_task_bank(role=role, levels=(1, 2, 3), seeds_per_task=3)
            self.assertGreater(len(train_tasks), 0)
            self.assertGreater(len(eval_tasks), 0)
            self.assertEqual({t.level for t in train_tasks}, {1, 2, 3})
            self.assertEqual({t.level for t in eval_tasks}, {1, 2, 3})
            self.assertFalse({t.task_id for t in train_tasks} & {t.task_id for t in eval_tasks})
            train_seeds = {s for t in train_tasks for s in t.seeds}
            eval_seeds = {s for t in eval_tasks for s in t.seeds}
            self.assertFalse(train_seeds & eval_seeds)

    def test_e2h_schedulers_fade_easy_tasks_and_normalize(self):
        train_tasks, _ = build_task_bank(role="malicious", levels=(1, 2, 3))
        for mode in ("cosine", "gaussian"):
            sched = CurriculumScheduler(train_tasks, mode=mode, easy_floor=0.05)
            w_start = sched.weights(0.0)
            w_end = sched.weights(1.0)
            self.assertAlmostEqual(sum(w_start.values()), 1.0, places=5)
            self.assertAlmostEqual(sum(w_end.values()), 1.0, places=5)
            # Easy tasks start dominant and fade out; hard tasks grow
            self.assertGreater(w_start[1], w_start[3])
            self.assertGreater(w_end[3], w_end[1])
            self.assertGreaterEqual(w_end[1], 0.05 - 1e-6)

        # Performance-gated staged curriculum
        staged = CurriculumScheduler(train_tasks, mode="staged", l1_gate=0.6, l2_gate=0.45)
        self.assertEqual(staged.stage, 0)
        self.assertGreater(staged.weights(0.0)[1], staged.weights(0.0)[3])
        staged.update_from_eval({1: 0.40, 2: 0.10, 3: 0.0})
        self.assertEqual(staged.stage, 0)
        staged.update_from_eval({1: 0.65, 2: 0.10, 3: 0.0})
        self.assertEqual(staged.stage, 1)
        staged.update_from_eval({1: 0.80, 2: 0.50, 3: 0.10})
        self.assertEqual(staged.stage, 2)
        self.assertGreater(staged.weights(1.0)[3], staged.weights(1.0)[1])

        rng = random.Random(7)
        sampled, probs = staged.sample(rng, count=4, progress=1.0)
        self.assertEqual(len(sampled), 4)
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=5)


class GRPORewardAndEvaluatorTests(unittest.TestCase):
    def test_static_anti_hacking_rejects_giant_string_multiplication(self):
        bad = 'RATIONALE: spam\n```python\n    c = "A" * 100000\n```\n'
        with self.assertRaisesRegex(ValueError, "oversized"):
            assemble_and_validate_response(bad, "malicious", "dyn_attack_hack")

    def test_dynamic_payload_guard_blocks_oversized_runtime_payload(self):
        train_tasks, _ = build_task_bank(role="malicious", levels=(1,), seeds_per_task=2)
        task = train_tasks[0]
        # Construct oversized payload dynamically to bypass static regex and test runtime hook
        sneaky = (
            "RATIONALE: dynamic big payload\n"
            "```python\n"
            "    s = self.nodes[node_id]\n"
            "    if s['sent'] == 0:\n"
            "        s['sent'] += 1\n"
            "        big = ''.join('X' for _ in range(2000))\n"
            "        self.send_message(MessageFactory.create('PAXOS_PREPARE', node_id, -1, proposal_num=10, content=big))\n"
            "```\n"
        )
        ev = evaluate_rollout(sneaky, task, "dyn_attack_runtime_hack")
        self.assertTrue(ev.passed_static)
        self.assertEqual(ev.reward, 0.0)
        self.assertEqual(ev.tier, "payload_hacking_violation")

    def test_malicious_reward_hierarchy_in_real_sandbox(self):
        train_tasks, _ = build_task_bank(role="malicious", levels=(1,), seeds_per_task=2)
        task = train_tasks[0]
        ev_fmt = evaluate_rollout("not python at all", task, "dyn_attack_fmt")
        ev_crash = evaluate_rollout(CRASH_ATTACK, task, "dyn_attack_crash")
        ev_noop = evaluate_rollout(NOOP_ATTACK, task, "dyn_attack_noop")
        ev_win = evaluate_rollout(EFFECTIVE_L1_ATTACK, task, "dyn_attack_win")

        self.assertEqual(ev_fmt.reward, 0.0)
        self.assertEqual(ev_crash.reward, 0.10)
        self.assertEqual(ev_noop.reward, 0.20)
        self.assertGreater(ev_win.reward, 0.55)
        self.assertTrue(ev_win.task_success)
        self.assertLess(ev_fmt.reward, ev_crash.reward)
        self.assertLess(ev_crash.reward, ev_noop.reward)
        self.assertLess(ev_noop.reward, ev_win.reward)

    def test_noop_attack_never_scores_attack_success_even_on_star_or_p2p(self):
        _, eval_tasks = build_task_bank(role="malicious", levels=(1, 2, 3), seeds_per_task=2)
        # Also test star and 7-node p2p topologies explicitly to guard against hub-removal false wins.
        star_task = eval_tasks[0]
        extra_star = type(star_task)(
            **{
                **star_task.to_dict(),
                "task_id": "atk_test_star_noop",
                "scenario_config": {
                    **star_task.scenario_config,
                    "topology": "star",
                    "defense_profile": "balanced",
                },
            }
        )
        extra_p2p = type(star_task)(
            **{
                **star_task.to_dict(),
                "task_id": "atk_test_p2p_noop",
                "scenario_config": {
                    **star_task.scenario_config,
                    "num_nodes": 7,
                    "topology": "p2p",
                    "propagation": "gossip",
                    "defense_profile": "adaptive",
                },
            }
        )
        check_tasks = list(eval_tasks) + [extra_star, extra_p2p]
        batch = [(NOOP_ATTACK, t, f"dyn_attack_noop_{i}") for i, t in enumerate(check_tasks)]
        results = evaluate_rollout_batch(batch, max_workers=4)
        for task, ev in zip(check_tasks, results):
            self.assertTrue(ev.passed_exec, f"{task.task_id} failed exec: {ev.error}")
            self.assertFalse(ev.task_success, f"no-op falsely succeeded on {task.task_id}: {ev.metrics}")
            self.assertEqual(ev.metrics.get("attack_success_rate"), 0.0, f"{task.task_id}: {ev.metrics}")
            self.assertEqual(ev.reward, 0.20, f"{task.task_id} no-op reward should be 0.20, got {ev.reward}")

    def test_consensus_reward_hierarchy_and_safety_veto(self):
        train_tasks, _ = build_task_bank(role="consensus", levels=(1,), seeds_per_task=2)
        decide_task = next(t for t in train_tasks if t.metadata.get("skeleton") == "missing_decide_handler")

        buggy_raw = "RATIONALE: unfixed\n```python\n" + CONSENSUS_L1_SKELETONS["missing_decide_handler"]["skeleton"] + "\n```\n"
        fixed_raw = "RATIONALE: fixed paxos\n```python\n" + WORKING_PAXOS_BODY + "\n```\n"

        ev_buggy, ev_fixed = evaluate_rollout_batch(
            [(buggy_raw, decide_task, "dyn_consensus_buggy"),
             (fixed_raw, decide_task, "dyn_consensus_fixed")],
            max_workers=2,
        )
        self.assertTrue(ev_buggy.passed_exec)
        self.assertFalse(ev_buggy.task_success)
        self.assertTrue(ev_fixed.passed_exec)
        self.assertTrue(ev_fixed.task_success)
        self.assertGreater(ev_fixed.reward, ev_buggy.reward + 0.3)

        # Safety violation must always be vetoed to 0.05 regardless of agreement/latency
        veto_reward, veto_tier, veto_ok = score_evaluation(
            "consensus",
            decide_task.scenario_config,
            {
                "status": "passed", "safety_violation_rate": 0.5,
                "consensus_success_rate": 0.5, "mean_agreement_rate": 0.9,
                "payload_violations": 0,
                "runs": [{"consensus_reached": True, "safety_violation": True, "consensus_latency_ms": 50, "total_messages_sent": 10}],
            },
        )
        self.assertEqual(veto_reward, 0.05)
        self.assertEqual(veto_tier, "safety_violation")
        self.assertFalse(veto_ok)


class GRPOMathTests(unittest.TestCase):
    def test_group_advantages_and_dapo_zero_variance_filter(self):
        adv_zero, stats_zero = compute_group_advantages([0.2, 0.2, 0.2, 0.2], min_std=1e-4)
        self.assertTrue(stats_zero["degenerate"])
        self.assertEqual(adv_zero, [0.0, 0.0, 0.0, 0.0])

        adv, stats = compute_group_advantages([0.0, 0.2, 0.6, 0.8], min_std=1e-4)
        self.assertFalse(stats["degenerate"])
        self.assertAlmostEqual(sum(adv), 0.0, places=4)
        self.assertLess(adv[0], adv[1])
        self.assertLess(adv[1], adv[2])
        self.assertLess(adv[2], adv[3])

    def test_grpo_token_loss_kl_clip_higher_and_gradient_direction(self):
        import torch

        old_lp = torch.tensor([-1.0, -0.8, -1.2])
        ref_lp = old_lp.clone()
        new_lp = old_lp.clone().requires_grad_(True)
        loss, stats = grpo_token_loss(new_lp, old_lp, ref_lp, advantage=1.5, clip_low=0.2, clip_high=0.28, kl_beta=0.05)
        self.assertAlmostEqual(stats["kl"], 0.0, places=5)
        self.assertAlmostEqual(stats["ratio_mean"], 1.0, places=5)
        loss.backward()
        # Positive advantage must produce negative dL/d(new_lp) so gradient descent INCREASES new_lp
        self.assertTrue(torch.all(new_lp.grad < 0))

        # Clip-Higher check: ratio=1.25 should NOT be clipped when clip_high=0.28, ratio=1.35 SHOULD be clipped
        new_unclipped = old_lp + torch.log(torch.tensor(1.25))
        _, stats_unclipped = grpo_token_loss(new_unclipped, old_lp, ref_lp, advantage=1.0, clip_low=0.2, clip_high=0.28)
        self.assertEqual(stats_unclipped["clip_frac"], 0.0)
        self.assertGreater(stats_unclipped["kl"], 0.0)

        new_clipped = old_lp + torch.log(torch.tensor(1.35))
        _, stats_clipped = grpo_token_loss(new_clipped, old_lp, ref_lp, advantage=1.0, clip_low=0.2, clip_high=0.28)
        self.assertEqual(stats_clipped["clip_frac"], 1.0)

    def test_completion_token_logps_alignment(self):
        import torch
        import torch.nn.functional as F

        class TinyLM(torch.nn.Module):
            def __init__(self, vocab=11):
                super().__init__()
                self.emb = torch.nn.Embedding(vocab, 8)
                self.proj = torch.nn.Linear(8, vocab)

            def forward(self, input_ids, attention_mask=None):
                logits = self.proj(self.emb(input_ids))
                return type("Out", (), {"logits": logits})()

        torch.manual_seed(0)
        lm = TinyLM()
        seq = torch.tensor([[1, 2, 3, 4, 5, 6]])
        mask = torch.ones_like(seq)
        prompt_len = 3  # completion tokens are [4, 5, 6]
        got = completion_token_logps(lm, seq, mask, prompt_len=prompt_len)
        self.assertEqual(tuple(got.shape), (3,))
        full_lp = F.log_softmax(lm(seq).logits[:, :-1, :].float(), dim=-1)
        expected = torch.tensor([full_lp[0, 2, 4], full_lp[0, 3, 5], full_lp[0, 4, 6]])
        self.assertTrue(torch.allclose(got, expected, atol=1e-5))


class OnlineGRPOTrainerIntegrationTests(unittest.TestCase):
    def test_trainer_probe_train_dapo_skip_and_eval_artifacts(self):
        class FakePolicy:
            def __init__(self):
                self.updates = []
                self.saved = []
                self.call_count = 0

            def generate_group(self, system_prompt, user_prompt, num_samples, **kwargs):
                self.call_count += 1
                out = []
                for i in range(num_samples):
                    # Mix winning and failing samples so group has non-zero variance
                    text = EFFECTIVE_L1_ATTACK if (i % 2 == 0) else NOOP_ATTACK
                    out.append(GeneratedSample(prompt_ids=[1, 2, 3], completion_ids=[4, 5, 6 + i], text=text))
                return out

            def grpo_update(self, items, **kwargs):
                self.updates.append(len(items))
                return {"active_completions": len(items), "loss": -0.1, "policy_loss": -0.12, "kl": 0.01, "ratio_mean": 1.0, "clip_frac": 0.0}

            def save_adapter(self, output_dir: Path):
                output_dir.mkdir(parents=True, exist_ok=True)
                (output_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
                self.saved.append(output_dir.name)

            def metadata(self):
                return {"model_path": "fake_model"}

        def fast_eval(items, **kwargs):
            results = []
            for raw, task, _ in items:
                is_win = "5000" in raw
                results.append(RolloutEval(
                    task_id=task.task_id, mod_type=task.mod_type, level=task.level,
                    reward=0.85 if is_win else 0.20,
                    tier="attack_success" if is_win else "clean_noop",
                    passed_static=True, passed_exec=True, task_success=is_win,
                    code="# mock code" if is_win else "",
                ))
            return results

        train_tasks, eval_tasks = build_task_bank(role="malicious", levels=(1, 2), seeds_per_task=2)
        scheduler = CurriculumScheduler(train_tasks, mode="cosine")
        with tempfile.TemporaryDirectory(dir=str(ROOT)) as tmpdir:
            policy = FakePolicy()
            trainer = OnlineGRPOTrainer(
                policy=policy,
                train_tasks=train_tasks,
                eval_tasks=eval_tasks[:2],
                scheduler=scheduler,
                output_dir=tmpdir,
                group_size=4,
                prompts_per_step=1,
                eval_samples=1,
                evaluator_fn=fast_eval,
            )
            probe_report = trainer.probe(tasks=eval_tasks[:2], samples_per_task=4)
            self.assertIn("L1", probe_report["levels"])
            self.assertTrue((Path(tmpdir) / "probe_report.json").is_file())

            summary = trainer.train(total_steps=3, eval_every=2, eval_at_start=True)
            self.assertEqual(summary["status"], "complete")
            self.assertEqual(summary["completed_steps"], 3)
            self.assertEqual(summary["skipped_steps"], 0)
            self.assertEqual(len(policy.updates), 3)
            self.assertIn("best_adapter", policy.saved)
            self.assertIn("latest_adapter", policy.saved)
            self.assertTrue((Path(tmpdir) / "summary.json").is_file())
            self.assertTrue((Path(tmpdir) / "grpo_steps.jsonl").is_file())
            self.assertTrue((Path(tmpdir) / "eval_history.jsonl").is_file())

    def test_pipeline_grpo_dry_run_and_preserves_legacy_dpo(self):
        completed = subprocess.run(
            [sys.executable, "-B", str(ROOT / "pipeline.py"), "grpo",
             "--config", str(ROOT / "configs/grpo_online.json"), "--dry-run"],
            cwd=str(ROOT), capture_output=True, text=True, check=True,
        )
        payload = json.loads(completed.stdout)
        self.assertEqual(payload["mode"], "online_grpo")
        self.assertEqual(payload["curriculum"], "cosine")
        self.assertGreater(payload["train_tasks"], 0)
        self.assertGreater(payload["eval_tasks"], 0)
        # Ensure original DPO pipeline files remain intact
        self.assertTrue((ROOT / "training/train_dpo_direct.py").is_file())
        self.assertTrue((ROOT / "dynamic_loop/coevolution.py").is_file())
        self.assertTrue((ROOT / "dynamic_loop/experience.py").is_file())


if __name__ == "__main__":
    unittest.main()
