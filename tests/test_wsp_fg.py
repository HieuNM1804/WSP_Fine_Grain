import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "wsp_fg"))
sys.path.insert(0, str(REPO / "wsp_fg" / "harness"))

from src.infer_raw_clip import fine_grained_accuracy, fine_grained_ranks  # noqa: E402


class FineGrainedRanksTests(unittest.TestCase):
    def test_category_gallery_and_pass_gallery(self):
        gallery = torch.eye(4)                       # photos 0,1 in group 0; photos 2,3 in group 1
        groups = torch.tensor([0, 0, 1, 1])
        queries = torch.stack([gallery[1] + 0.5 * gallery[0], gallery[2] + 0.9 * gallery[1]])
        ranks, top1, sizes = fine_grained_ranks(queries, gallery, torch.tensor([0, 1]), groups, torch.tensor([0, 2]))
        self.assertEqual(ranks.tolist(), [2, 1])     # query 0 prefers photo 1 over its own photo 0
        self.assertEqual(top1.tolist(), [1, 2])
        self.assertEqual(sizes.tolist(), [2, 2])
        ranks_all, top1_all, sizes_all = fine_grained_ranks(
            queries, gallery, torch.zeros(2), torch.zeros(4), torch.tensor([0, 2]))
        self.assertEqual(ranks_all.tolist(), [2, 1])
        self.assertEqual(sizes_all.tolist(), [4, 4])

    def test_target_outside_group_is_rejected(self):
        with self.assertRaises(RuntimeError):
            fine_grained_ranks(torch.eye(2), torch.eye(2), torch.tensor([0, 0]), torch.tensor([0, 1]),
                               torch.tensor([0, 1]))

    def test_accuracy_matches_ranks(self):
        gallery = torch.randn(200, 16)
        categories = torch.arange(200) // 100
        instances = torch.arange(200) % 100
        queries = gallery[[5, 150, 7]] + 0.8 * torch.randn(3, 16)
        q_cat, q_inst = torch.tensor([0, 1, 0]), torch.tensor([5, 50, 7])
        acc1, acc5 = fine_grained_accuracy(queries, gallery, q_cat, categories, q_inst, instances)
        ranks, _, _ = fine_grained_ranks(queries, gallery, q_cat, categories, torch.tensor([5, 150, 7]))
        self.assertAlmostEqual(acc1.item(), ranks.eq(1).float().mean().item(), places=6)
        self.assertAlmostEqual(acc5.item(), ranks.le(5).float().mean().item(), places=6)


def _fake_task(directory):
    root = Path(directory) / "data"
    rows = []
    for category in ("cat_a", "cat_b"):
        for p in range(3):
            photo = f"n{p}"
            rows.append({"id": f"photo/{category}/{photo}.jpg", "modality": "photo", "category": category,
                         "photo": photo})
            for s in range(1, 3):
                rows.append({"id": f"sketch/{category}/{photo}-{s}.png", "modality": "sketch",
                             "category": category, "photo": photo})
    task = Path(directory) / "task"
    (task / "practice").mkdir(parents=True)
    with open(task / "practice" / "index.jsonl", "w") as f:
        f.write("\n".join(json.dumps(r) for r in rows) + "\n")
    (task / "practice" / "categories.json").write_text(json.dumps(["cat_a", "cat_b"]))
    (task / "task.json").write_text(json.dumps({"name": "fake", "dataset": "sketchy_2", "root": str(root),
                                                "weights": "unused"}))
    return task


class SelectionTests(unittest.TestCase):
    def setUp(self):
        import forward
        self.forward = forward
        self.tmp = tempfile.TemporaryDirectory()
        self.ctx = forward.Context(_fake_task(self.tmp.name), self.tmp.name, 1e9)

    def tearDown(self):
        self.tmp.cleanup()

    def test_sketches_follow_their_photos(self):
        sketches, photos = self.ctx.select({"categories": ["cat_a"], "photos_per_category": 2,
                                            "sketches_per_photo": 1})
        self.assertEqual(len(photos), 2)
        self.assertEqual(len(sketches), 2)
        self.assertTrue(all(self.ctx.paired_photo(s) in photos for s in sketches))
        again = self.ctx.select({"categories": ["cat_a"], "photos_per_category": 2, "sketches_per_photo": 1})
        self.assertEqual((sketches, photos), again)  # fixed subsets
        everything = self.ctx.select({"categories": "all"})
        self.assertEqual((len(everything[0]), len(everything[1])), (12, 6))

    def test_missing_pair_is_refused(self):
        with self.assertRaises(self.forward.RequestError):
            self.ctx.select({"sketches": ["sketch/cat_a/n0-1.png"], "photos": ["photo/cat_a/n1.jpg"]})
        sketches, photos = self.ctx.select({"sketches": ["sketch/cat_a/n0-1.png"], "photos": ["photo/cat_a/n1.jpg"]},
                                           paired=False)
        self.assertEqual(len(sketches), 1)

    def test_unknown_or_unseen_ids_are_refused(self):
        with self.assertRaises(self.forward.RequestError):
            self.ctx.select({"categories": ["bat"]})
        with self.assertRaises(self.forward.RequestError):
            self.ctx.select({"sketches": [], "photos": ["photo/bat/n0.jpg"]})


class SnapshotTests(unittest.TestCase):
    def test_round_trip_drops_pass_arrays(self):
        import snapshot
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "runs" / "r1"
            (run / "work" / "fwd_1").mkdir(parents=True)
            (run / "work" / "edited").mkdir()
            (run / "work" / "notes.md").write_text("notes")
            (run / "work" / "edited" / "visual.proj.npy").write_bytes(b"x")
            (run / "work" / "fwd_1" / "sketch_emb.npy").write_bytes(b"big")
            (run / "work" / "fwd_1" / "per_query.csv").write_text("a,b")
            (run / "config.json").write_text(json.dumps({"task": "/old/task"}))
            (run / "state.json").write_text(json.dumps({"thread": "abc", "req_keys": {"k": 1}}))
            archive, _ = snapshot.save(run, Path(directory) / "snaps")
            restored = Path(snapshot.restore(archive, Path(directory) / "new_runs", task_dir="/new/task"))
            self.assertTrue((restored / "work" / "edited" / "visual.proj.npy").is_file())
            self.assertTrue((restored / "work" / "fwd_1" / "per_query.csv").is_file())
            self.assertFalse((restored / "work" / "fwd_1" / "sketch_emb.npy").exists())
            state = json.loads((restored / "state.json").read_text())
            self.assertIsNone(state["thread"])
            self.assertEqual(state["req_keys"], {})
            self.assertEqual(json.loads((restored / "config.json").read_text())["task"], os.path.abspath("/new/task"))
            self.assertTrue(any(f.endswith("_restored.txt") for f in os.listdir(restored / "notices")))


class RelayBackendTests(unittest.TestCase):
    def test_request_and_response_round_trip(self):
        import threading
        import backend_relay
        backend_relay.POLL_S = 0.05
        with tempfile.TemporaryDirectory() as directory:
            turn_dir = Path(directory) / "run" / "turns" / "t001"
            relay = Path(directory) / "run" / "relay"

            def local_side():
                for _ in range(200):
                    reqs = list(relay.glob("req_*.json")) if relay.is_dir() else []
                    if reqs:
                        req = json.loads(reqs[0].read_text())
                        record = {"ok": True, "answer": "hello " + req["prompt"], "audit": {"tool_free": True},
                                  "refused": False, "session": req["session_id"], "wall_s": 1.0}
                        resp = {"key": req["key"], "record": record, "files": {"events.jsonl": "{}\n"},
                                "host": "local relay"}
                        (relay / f"resp_{req['key']}.json").write_text(json.dumps(resp))
                        return
                    threading.Event().wait(0.05)

            worker = threading.Thread(target=local_side)
            worker.start()
            rec = backend_relay.call("world", "sid-1", False, str(turn_dir), "m", "xhigh", "Answer.", timeout=5)
            worker.join()
            self.assertEqual(rec["answer"], "hello world")
            self.assertEqual((turn_dir / "answer.md").read_text(), "hello world")
            self.assertEqual((turn_dir / "events.jsonl").read_text(), "{}\n")
            self.assertEqual(json.loads((turn_dir / "run.json").read_text())["relay"]["key"], "t001_1")


if __name__ == "__main__":
    unittest.main()
