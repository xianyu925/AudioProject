"""Offline DSP checks. No checkpoints or GPU required."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from modules.song_mix import SR, remix, three_stems, suppress_bleed, separate


class SongTests(unittest.TestCase):
    def test_guarded_does_not_feed_harmony_to_demucs(self):
        lead = np.sin(2*np.pi*220*np.arange(SR)/SR).astype('float32')[None,:]
        instruments = .08*lead
        harmony = .5*lead
        with patch('librosa.load',return_value=(lead,SR)), \
             patch('modules.song_mix.load_roformer'), \
             patch('modules.song_mix.split_tracks',return_value=(lead,harmony,instruments)), \
             patch('modules.song_mix.demucs_voice',return_value=instruments) as demucs:
            voice, backing, _ = separate('example.wav', 'cpu', 'guarded')
            self.assertIs(demucs.call_args.args[0], instruments)
            np.testing.assert_array_equal(voice,lead[0])
            expected = harmony + suppress_bleed(instruments,lead[0],instruments)
            np.testing.assert_allclose(backing,expected.T)
            separate('example.wav', 'cpu', 'adaptive')
            demucs.assert_called_once()

    def test_bleed_guard(self):
        t = np.arange(2*SR) / SR
        lead = np.sin(2*np.pi*220*t).astype('float32')
        music = np.array([np.sin(2*np.pi*f*t) for f in (330,440)],dtype='float32')
        leak = lead[None]*.125
        result = suppress_bleed(music+leak, lead, leak)
        self.assertLess(np.std(result-music), np.std(leak)*.35)
        np.testing.assert_allclose(result[0]-result[1], music[0]-music[1], atol=4e-7)
        np.testing.assert_array_equal(suppress_bleed(music, lead*0, music), music)
        np.testing.assert_allclose(suppress_bleed(music, lead, music), music, atol=1e-5)

    def test_overlap_and_channels(self):
        def fake_model(batch):
            return torch.stack((batch * .5, batch * .125, batch * .375), dim=1)

        for channels in (1, 2):
            for n in (SR, 8*SR, 12*SR+1):
                x = np.random.default_rng(1).normal(size=(channels, n)).astype("float32")
                lead, backing, _ = three_stems(x, fake_model, "cpu")
                np.testing.assert_allclose(lead, x.mean(0)*.5, atol=1e-6)
                np.testing.assert_allclose(backing, x.T*.5, atol=1e-6)

    def test_remix_preserves_side_and_duration(self):
        t = np.arange(SR) / SR
        lead = .1 * np.sin(2*np.pi*220*t)
        backing = np.stack([.1*np.cos(2*np.pi*330*t), .1*np.cos(2*np.pi*440*t)], 1)
        for guide, room in ((None, 0), (lead, .05)):
            y = remix(lead[:-50], backing, .07, guide=guide, room=room)
            self.assertEqual(y.shape, backing.shape)
            np.testing.assert_allclose(y[:,0]-y[:,1], backing[:,0]-backing[:,1], atol=1e-6)
            self.assertGreater(np.std(y - backing), .01)

    def test_gap_and_quiet_phrase(self):
        x = .1*np.sin(2*np.pi*220*np.arange(3*SR)/SR)
        guide = x.copy()
        guide[SR:2*SR] = 0
        guide[2*SR:] *= .04
        x[2*SR:] *= .04
        y = remix(x, np.zeros((len(x),1)), np.std(x), guide=guide)[:,0]
        self.assertLess(np.std(y[SR+SR//3:2*SR-SR//3]), .001)
        self.assertGreater(np.std(y[-SR//2:]), .002)
        self.assertGreater(np.std(y[:SR//2]), .06)

    def test_invalid_remix(self):
        voice = np.ones(SR)
        backing = np.zeros((SR, 2))
        for wave, db, room in ((voice[:-5000], 0, 0), (voice, 13, 0),
                               (voice, 0, .21), (voice*0, 0, 0)):
            with self.assertRaises(ValueError):
                remix(wave, backing, .1, db, room=room)


if __name__ == "__main__":
    unittest.main()
