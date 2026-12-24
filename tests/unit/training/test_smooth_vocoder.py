from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")

from chotu_tts.models.v03 import ChotuV03Predictor, ChotuV03Vocoder  # noqa: E402
from training.export_onnx import StreamingChotuV03TTS  # noqa: E402
from training.smooth_vocoder import SmoothJoinVocoder  # noqa: E402

T = 40


def _pair():
    torch.manual_seed(0)
    plain, smooth = ChotuV03Vocoder().eval(), SmoothJoinVocoder().eval()
    smooth.load_state_dict(plain.state_dict())  # strict: the checkpoints are interchangeable
    return plain, smooth


def _features():
    lf0 = 5.0 + 0.3 * torch.sin(torch.arange(T) / 5.0)[None]
    mcep = torch.randn(1, T, 48) * 0.05
    mcep[:, :, 0] = -4.0
    return lf0, torch.rand(1, T), mcep, torch.rand(1, T, 5), torch.randn(1, T, 32), torch.randn(1, T), torch.randn(1, 128)


def test_same_state_dict_keys():
    plain, smooth = _pair()
    assert set(plain.state_dict()) == set(smooth.state_dict())


@torch.no_grad()
def test_matches_the_exported_synthesis():
    plain, smooth = _pair()
    for voc in (plain, smooth):  # the export keeps half of the creak bank, so compare without it
        voc.creak_re.zero_()
        voc.creak_im.zero_()
    lf0, v, mcep, bap, lat, energy, spk = _features()
    mine = smooth(lf0, v, mcep, bap, lat, energy, spk)
    plain_out = plain(lf0, v, mcep, bap, lat, energy, spk)  # before the export wrapper trims this model

    tts = StreamingChotuV03TTS(ChotuV03Predictor(), plain, smooth_joins=True).eval()
    stem, conv, phase, tail, pos, f0_prev = tts.init_states()[4:]
    feat = torch.cat([((lf0 - 5.2) * 2.5)[..., None], v[..., None], mcep * 0.25, bap, lat, energy[..., None]], -1)
    halo = torch.nn.functional.pad(feat.transpose(1, 2), (0, 1))
    shipped = tts._vocoder_stream(
        lf0, v, mcep, bap, halo, spk, stem, conv, phase, tail, pos, torch.tensor([T]),
        torch.cat([lf0[:, 1:], lf0[:, -1:]], 1), f0_prev,
    )[0]
    assert mine.std() > 1e-3
    assert (mine - shipped).abs().max() < 1e-3 * mine.abs().max()
    assert (mine - plain_out).abs().max() > 0.01 * mine.abs().max()


def test_gradients_are_finite():
    _, smooth = _pair()
    smooth(*_features()).square().mean().backward()
    grads = [p.grad for p in smooth.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
