"""The vocoder as the ``--smooth-joins`` export runs it, for training.

The shipped model joins frames smoothly: pitch glides in a straight line between
frame centres and breath noise overlaps at constant power (see
``StreamingChotuV03TTS`` in training/export_onnx.py). Training on the plain
overlap-add of ``ChotuV03Vocoder`` therefore teaches the weights to suit a
slightly different synthesizer. Weights and checkpoints are the same for both.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from chotu_tts.models.v03 import ChotuV03Vocoder

FS = 24000
TWO_PI = 2.0 * math.pi


def _wrap(phase: torch.Tensor) -> torch.Tensor:
    return phase - TWO_PI * torch.floor(phase / TWO_PI)


class SmoothJoinVocoder(ChotuV03Vocoder):
    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        super().__init__(cfg)
        # Not saved, so checkpoints stay interchangeable with ChotuV03Vocoder.
        n = torch.arange(self.win_out, dtype=torch.float32)
        hop, mid = float(self.hop_out), self.win_out / 2.0
        before, after = torch.clamp(n, max=mid), torch.clamp(n - mid, min=0.0)
        self.register_buffer("glide_prev", (0.5 * before * before - mid * before) / hop, persistent=False)
        self.register_buffer("glide_next", 0.5 * after * after / hop, persistent=False)
        self.hop_prev = -mid * mid / (2.0 * hop)
        self.hop_next = (hop - mid) ** 2 / (2.0 * hop)
        rng = np.random.default_rng(12345)
        spec = np.fft.rfft(rng.standard_normal((64, self.win_out)).astype(np.float32), axis=-1)
        self.register_buffer("flat_noise_re", torch.from_numpy(spec.real.astype(np.float32)), persistent=False)
        self.register_buffer("flat_noise_im", torch.from_numpy(spec.imag.astype(np.float32)), persistent=False)

    def forward(
        self,
        log_f0_80: torch.Tensor,
        v_80: torch.Tensor,
        mcep_80: torch.Tensor,
        bap_80: torch.Tensor,
        lat_80: torch.Tensor,
        energy_80: torch.Tensor,
        dec_spk: torch.Tensor,
    ) -> torch.Tensor:
        bsz, t_syn = log_f0_80.shape
        v_c = torch.clamp(v_80, 0.0, 1.0).unsqueeze(-1)
        feat = torch.cat(
            [((log_f0_80 - 5.2) * 2.5).unsqueeze(-1), v_c, mcep_80 * 0.25, bap_80, lat_80, energy_80.unsqueeze(-1)],
            dim=-1,
        ).transpose(1, 2)
        film = self._film(dec_spk)
        h = self.stem[1](self.stem[0](F.pad(feat, (self.stem_pad_left, self.la))))
        for bi, blk in enumerate(self.blocks):
            h = blk(h, film[:, bi, 0].unsqueeze(-1), film[:, bi, 1].unsqueeze(-1))
        h = self.out_norm(h).transpose(1, 2)
        h_mid = F.gelu(self.head0(h))

        # Phase: each frame holds its pitch at its centre and glides to its neighbours.
        f0 = torch.exp(torch.clamp(log_f0_80, 3.85, 6.2))
        rise_in = f0 - torch.cat([f0[:, :1], f0[:, :-1]], dim=1)
        rise_out = torch.cat([f0[:, 1:], f0[:, -1:]], dim=1) - f0
        step = _wrap((TWO_PI / FS) * (f0 * self.hop_out + rise_in * self.hop_prev + rise_out * self.hop_next))
        p_end = torch.cumsum(step, dim=1)
        p_start = _wrap(torch.cat([torch.zeros_like(p_end[:, :1]), p_end[:, :-1]], dim=1))
        f0, rise_in, rise_out = f0.unsqueeze(-1), rise_in.unsqueeze(-1), rise_out.unsqueeze(-1)
        theta = p_start.unsqueeze(-1) + (TWO_PI / FS) * (
            f0 * self.win_n + rise_in * self.glide_prev + rise_out * self.glide_next
        )

        # Harmonic source.
        k = torch.clamp(torch.floor((0.45 * FS) / f0), min=1.0)
        r = 0.55 + 0.435 * torch.sigmoid(self.tilt_head(h) + 1.5)
        r2, rk, cos_t = r * r, torch.pow(r, k), torch.cos(theta)
        num = r * cos_t - r2 - (rk * r) * torch.cos((k + 1.0) * theta) + (rk * r2) * torch.cos(k * theta)
        rms = torch.sqrt(0.5 * r2 * (1.0 - rk * rk) / (1.0 - r2) + 1e-8)
        xh = torch.fft.rfft(num / (1.0 - 2.0 * r * cos_t + r2) / rms * v_c * self.w_sqrt, n=self.win_out)
        idx = (torch.arange(t_syn, device=f0.device) * 7) % 64
        creak = 0.15 * torch.sigmoid(self.creak_head(h_mid)) * v_c
        xh_re = xh.real + creak * self.creak_re[idx]
        xh_im = xh.imag + creak * self.creak_im[idx]

        # Filter.
        nb = self.n_bins
        raw = self.head2(h_mid)
        proj = torch.matmul(mcep_80, self.phi_fused)
        phi = proj[:, :, nb:] * self.min_phase_scale
        env = torch.exp(torch.clamp(proj[:, :, :nb], -12.0, 6.0)) * torch.sigmoid(
            (mcep_80[:, :, 0:1] - self.silence_gate_thresh) * self.silence_gate_slope
        )
        a, b = env * (1.0 + raw[:, :, :nb]), env * raw[:, :, nb : 2 * nb]
        g_re, g_im = a * torch.cos(phi) - b * torch.sin(phi), a * torch.sin(phi) + b * torch.cos(phi)
        aper = torch.clamp(torch.matmul(bap_80, self.bap_mat), 0.03, 1.0)
        n_mag = env * (1.0 - v_c * (1.0 - aper)) * torch.exp(torch.clamp(raw[:, :, 2 * nb :], -4.0, 3.0))
        y_re = xh_re * g_re - xh_im * g_im + self.flat_noise_re[idx] * n_mag
        y_im = xh_re * g_im + xh_im * g_re + self.flat_noise_im[idx] * n_mag
        y = torch.fft.irfft(torch.complex(y_re, y_im), n=self.win_out) * self.w_sqrt

        hop, tail = self.hop_out, self.ola_tail
        prev = torch.cat([torch.zeros_like(y[:, :1, hop:]), y[:, :-1, hop:]], dim=1)
        out = torch.cat([y[:, :, :tail] + prev, y[:, :, tail:hop]], dim=2)
        return torch.clamp(out.reshape(bsz, t_syn * hop), -0.99, 0.99)
