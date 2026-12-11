"""Calibrate pitch scoring using known tones, octave errors and missing frames."""
import numpy as np
import torch
from pitch_utils import shift_f0, pitch_metrics


def main():
    source = torch.tensor([0., 220., 440., 0., 330.])
    low = shift_f0(source, -2)
    assert torch.equal(low[source == 0], source[source == 0])
    assert torch.allclose(low[source > 1]/source[source > 1], torch.full((3,), 2**(-2/12)))
    assert torch.equal(shift_f0(source, 0), source)
    assert pitch_metrics(low, low)["acc50"] == 1
    original = pitch_metrics(source, low)
    assert abs(original["median_bias_cent"]+200) < 0.001
    assert original["acc50"] == 0
    octave = pitch_metrics(source, shift_f0(source, -12))
    assert abs(octave["mae_cent"]-1200) < 0.001 and octave["acc50"] == 0
    missing = pitch_metrics([220., 220., 220.], [220.])
    assert abs(missing["acc50"]-1/3) < 1e-10
    assert abs(missing["voiced_coverage"]-1/3) < 1e-10
    unvoiced = pitch_metrics([0., 220.], [220., 0.])
    assert unvoiced["voicing_false_alarm"] == 1 and unvoiced["voiced_coverage"] == 0
    assert unvoiced["mae_cent"] is None
    # Auto +12 with a manual -2 means +10, not replacement by -2.
    assert torch.allclose(shift_f0(shift_f0(source, 12), -2), shift_f0(source, 10))
    print("PASS: semitone units, silence preservation, auto+manual composition, octave penalties, missing frames, voicing")


if __name__ == "__main__":
    main()
