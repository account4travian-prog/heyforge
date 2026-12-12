"""Core checks: the streaming step equals the training model, the export meets
the device contract and matches the float model, the detector behaves as the
firmware's, and the near-miss distance ranks sound-alikes first.

    python -m unittest discover -s tests -v
"""
import os
import unittest
from pathlib import Path

import numpy as np
import torch

from heyforge import contract, export, model, nearmiss
from heyforge.runtime import Detector, DeviceModel


def _net(seed=0):
    torch.manual_seed(seed)
    net = model.MixedNet().eval()
    for b in net.blocks:
        b.bn.running_mean.uniform_(-0.5, 0.5)
        b.bn.running_var.uniform_(0.5, 2.0)
    return net


class Streaming(unittest.TestCase):
    def test_window_is_two_seconds(self):
        self.assertEqual(model.WINDOW_FRAMES, 203)
        self.assertEqual(model.FINAL_FRAMES, 17)

    def test_streaming_step_equals_whole_window(self):
        net = _net()
        x = torch.rand(1, 40, model.WINDOW_FRAMES + 60, 1) * 26
        with torch.no_grad():
            stream = model.StreamingMixedNet(net).eval()
            states, ps = model.zero_states(), []
            for i in range(x.shape[2] // 3):
                out = stream(x[:, :, 3 * i:3 * i + 3], *states)
                states = list(out[1:])
                ps.append(float(out[0]))
            # The device's step i sees frames up to 3i+3; the whole-window model
            # on frames[1:] ends its windows at the same frames.
            whole = net(x[:, :, 1:])[0].numpy()
        np.testing.assert_allclose(np.array(ps[-len(whole):]), whole, atol=1e-5)

    def test_state_shapes_match_the_contract(self):
        stream = model.StreamingMixedNet(_net()).eval()
        with torch.no_grad():
            out = stream(torch.zeros(1, 40, 3, 1), *model.zero_states())
        self.assertEqual(tuple(out[0].shape), (1, 1))
        for k, s in enumerate(out[1:]):
            self.assertEqual(tuple(s.shape), (1, contract.STATE_CHANNELS[k], contract.STATE_LENGTHS[k], 1))


class Detection(unittest.TestCase):
    def test_needs_a_full_window_then_rests_two_seconds(self):
        d = Detector(0.22)
        self.assertEqual(d.detections(np.full(4, 0.9, np.float32)), [])   # window not full yet
        self.assertEqual(d.detections(np.full(5, 0.9, np.float32)), [4])
        p = np.zeros(200, np.float32)
        p[10] = 0.5                             # mean 0.1: below the cutoff
        self.assertEqual(d.detections(p), [])
        p[10:20] = 0.9
        hits = d.detections(p)
        self.assertEqual(len(hits), 1)
        p[:] = 0.9                              # always high: one fire per 2 s + refill
        hits = d.detections(p)
        self.assertGreater(min(np.diff(hits)), 2000 // 30)

    def test_fast_detector_equals_the_firmware_copy(self):
        rng = np.random.default_rng(3)
        for cut in (0.13, 0.22, 0.26):
            d = Detector(cut)
            for _ in range(20):
                p = (rng.random(3000) ** 6).astype(np.float32)       # mostly low, bursts high
                p[rng.integers(0, 3000, 30)] = 0.95
                self.assertEqual(d.detections(p), d.detections_reference(p))


class Export(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        cls.net = _net(1)
        cls.seqs = [rng.integers(-128, 60, size=(300, 40)).astype(np.int8) for _ in range(3)]
        cls.pte = export.export_pte(cls.net, cls.seqs, max_steps=300)

    def test_meets_the_device_contract(self):
        DeviceModel(self.pte)                    # raises ContractError otherwise

    def test_device_matches_float_within_quantization(self):
        r = export.compare_with_float(self.pte, self.net, self.seqs[:1])
        self.assertLess(r["max_abs_probability_gap"], 0.05)

    def test_single_delegate_no_cpu_ops_unplanned_io(self):
        from executorch.exir._serialize._program import deserialize_pte_binary

        plan = deserialize_pte_binary(self.pte).program.execution_plan[0]
        self.assertEqual([d.id for d in plan.delegates], ["EspNNBackend"])
        self.assertEqual(len(plan.chains[0].instructions), 1)
        for i in list(plan.inputs) + list(plan.outputs):
            self.assertIsNone(plan.values[i].val.allocation_info)


@unittest.skipUnless(os.environ.get("HEYFORGE_HEY_MUSE"), "set HEYFORGE_HEY_MUSE to the SDK's hey_muse.pte")
class StockModel(unittest.TestCase):
    def test_the_sdk_model_loads_under_the_same_contract(self):
        DeviceModel(Path(os.environ["HEYFORGE_HEY_MUSE"]))


class Batches(unittest.TestCase):
    def _data(self):
        from heyforge import train
        d = train.Data.__new__(train.Data)
        d.rng = np.random.default_rng(0)
        d.pos_train = np.full((50, model.WINDOW_FRAMES, 40), 200, np.uint8)
        d.hard_train = [np.full((30, model.WINDOW_FRAMES, 40), 100, np.uint8)]
        d.streams = [np.zeros((5000, 40), np.uint8)]
        d.stream_weights = np.array([1.0])
        return d

    def test_long_background_and_clips_keep_their_last_window(self):
        x, y, whole = self._data().batch(20, 0.3, 0.2, negative_steps=10)
        self.assertEqual(x.shape, (20, model.WINDOW_FRAMES + 27, 40))
        self.assertEqual(int(y.sum()), 6)
        self.assertEqual(whole.tolist(), [False] * 10 + [True] * 10)
        # A clip's own 203 frames end the sample; background fills the front.
        self.assertTrue((x[:6, -model.WINDOW_FRAMES:] == 200).all())
        self.assertTrue((x[6:10, -model.WINDOW_FRAMES:] == 100).all())
        self.assertTrue((x[:10, :27] == 0).all())

    def test_mined_negatives_join_as_clips(self):
        d = self._data()
        d.mined = [np.full((10, model.WINDOW_FRAMES, 40), 50, np.uint8)]
        x, y, whole = d.batch(20, 0.25, 0.25, negative_steps=4, mined_frac=0.25)
        self.assertEqual(int(y.sum()), 5)
        self.assertEqual(int(whole.sum()), 5)                 # 20 - 5 pos - 5 hard - 5 mined
        self.assertTrue((x[5:10, -model.WINDOW_FRAMES:] == 50).all())   # mined right after the positives

    def test_one_step_batches_are_plain_windows(self):
        x, y, whole = self._data().batch(16, 0.25, 0.25, negative_steps=1)
        self.assertEqual(x.shape, (16, model.WINDOW_FRAMES, 40))
        self.assertEqual(int(whole.sum()), 8)

    def test_split_keeps_every_copy_of_a_clip_together(self):
        import tempfile
        from heyforge import train
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "positive.npy"
            np.save(path, np.zeros((7 * 3, 4, 2), np.uint8))
            ids = np.repeat(np.arange(7, dtype=np.int32), 3)
            np.save(path.with_suffix(".clips.npy"), ids)
            tr, va = train.Data._split(path)
            self.assertEqual(len(tr) + len(va), 21)
            self.assertEqual(len(va), 3)            # clip 0, all three copies


class OwnVoice(unittest.TestCase):
    def test_phrases_are_found_by_loudness(self):
        from heyforge import voice
        sr = voice.SR
        rng = np.random.default_rng(0)
        audio = rng.normal(0, 0.001, sr * 8).astype(np.float32)          # quiet room
        spans = [(1.0, 1.8), (3.0, 3.6), (5.0, 6.1)]
        for s, e in spans:
            n = int((e - s) * sr)
            audio[int(s * sr):int(s * sr) + n] += 0.2 * np.sin(np.arange(n) * 0.3).astype(np.float32)
        audio[int(5.5 * sr):int(5.6 * sr)] = 0.0                           # a short pause inside a phrase
        found = voice.split_phrases(audio)
        self.assertEqual(len(found), 3)
        for (s, e), (fs, fe) in zip(spans, found):
            self.assertAlmostEqual(fs, s, delta=0.05)
            self.assertAlmostEqual(fe, e, delta=0.05)


class NearMiss(unittest.TestCase):
    def test_sound_alikes_rank_before_other_words(self):
        found = [w for w, _ in nearmiss.find("Hey Atlas", ["at last", "banana", "alice", "elephant", "cutlass"], 10)]
        self.assertIn("at last", found)
        self.assertNotIn("banana", found)
        self.assertNotIn("elephant", found)


if __name__ == "__main__":
    unittest.main()
