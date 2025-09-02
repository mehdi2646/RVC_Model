# rvc_advanced.py
import math
import random
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset, DataLoader


# ---------------------------
# Config
# ---------------------------

@dataclass
class RVCConfig:
    sr: int = 16000
    hop: int = 320                 # ~20ms @ 16kHz
    content_dim: int = 256
    retr_dim: int = 256
    spk_dim: int = 128
    num_speakers: int = 1
    n_mels: int = 80


# ---------------------------
# Utilities
# ---------------------------

def mel_spectrogram(wav: torch.Tensor, sr: int, n_fft: int = 1024, hop: int = 320, n_mels: int = 80):
    """
    wav: [B, 1, T] -> [B, n_mels, T_frames]
    """
    mel_fn = torchaudio.transforms.MelSpectrogram(
        sample_rate=sr, n_fft=n_fft, hop_length=hop, f_min=0, f_max=sr // 2, n_mels=n_mels, power=2.0
    ).to(wav.device)
    mel = mel_fn(wav.squeeze(1))
    mel = torch.log(mel + 1e-6)
    return mel

def pad_or_trim(x: torch.Tensor, length: int):
    if x.shape[-1] > length:
        return x[..., :length]
    if x.shape[-1] < length:
        pad = length - x.shape[-1]
        return F.pad(x, (0, pad))
    return x

def trim_to_multiple(x: torch.Tensor, multiple: int):
    T = x.shape[-1]
    Tm = (T // multiple) * multiple
    return x[..., :Tm]

def upsample_to(w: torch.Tensor, target_len: int):
    return F.interpolate(w, size=target_len, mode="nearest")


# ---------------------------
# HuBERT Content Encoder (GPU-safe + autocast)
# ---------------------------

class HuBERTContentEncoder(nn.Module):
    def __init__(self, content_dim: int = 256, layer: int = -1):
        super().__init__()
        bundle = torchaudio.pipelines.HUBERT_BASE
        self.model = bundle.get_model()
        self.model.eval().requires_grad_(False)

        # HuBERT Base embedding dim (fallback 768)
        feat_dim = 768
        if hasattr(bundle, "_params") and hasattr(bundle._params, "encoder_embed_dim"):
            feat_dim = bundle._params.encoder_embed_dim

        self.proj = nn.Linear(feat_dim, content_dim)
        self.layer = layer  # -1 = last layer

    @torch.inference_mode()
    def forward(self, wav: torch.Tensor):
        """
        wav: [B, 1, T] @16k -> [B, C, T_frames]
        """
        # align model device with input
        model_dev = next(self.model.parameters()).device
        if model_dev != wav.device:
            self.model = self.model.to(wav.device)

        wav = wav.squeeze(1)
        if wav.is_cuda:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                feats_list, _ = self.model.extract_features(wav)
        else:
            feats_list, _ = self.model.extract_features(wav)

        last = feats_list[self.layer]              # [B, T_frames, feat_dim]
        last = self.proj(last)                     # [B, T_frames, C]
        return last.permute(0, 2, 1)               # [B, C, T_frames]


# ---------------------------
# F0 extraction with PyWORLD (Harvest)
# ---------------------------

class F0Extractor:
    def __init__(self, sr: int = 16000, hop: int = 320):
        import pyworld as pw
        self.pw = pw
        self.sr = sr
        self.hop = hop
        self.frame_period_ms = 1000.0 * hop / sr  # e.g., 20 ms

    @torch.inference_mode()
    def __call__(self, wav: torch.Tensor) -> torch.Tensor:
        """
        wav: [B, 1, T] float in [-1, 1] -> [B, 1, T_frames]
        """
        B, _, T = wav.shape
        f0_list = []
        for b in range(B):
            x = wav[b, 0].detach().cpu().numpy().astype(np.float64)
            _f0, t = self.pw.harvest(x, self.sr, frame_period=self.frame_period_ms)
            f0 = self.pw.stonemask(x, _f0, t, self.sr)
            f0_list.append(torch.from_numpy(f0).float())
        max_len = max(f.shape[0] for f in f0_list)
        f0_pad = []
        for f in f0_list:
            if f.shape[0] < max_len:
                f = F.pad(f, (0, max_len - f.shape[0]))
            f0_pad.append(f)
        f0 = torch.stack(f0_pad, dim=0).unsqueeze(1)
        return f0.to(wav.device)


# ---------------------------
# Retrieval Memory (kNN over content features)
# ---------------------------

class RetrievalMemory(nn.Module):
    def __init__(self, feat_dim: int = 256, bank_size: int = 65536, k: int = 8):
        super().__init__()
        self.register_buffer("bank", torch.randn(bank_size, feat_dim) * 0.01)
        self.k = k
        self.feat_dim = feat_dim
        self.filled = 0

    @torch.no_grad()
    def build(self, feats: torch.Tensor):
        """
        feats: [N, C, T_frames]
        """
        N, C, T = feats.shape
        flat = feats.permute(0, 2, 1).reshape(-1, C)   # [N*T, C]
        flat = F.normalize(flat, dim=-1)
        take = min(flat.shape[0], self.bank.shape[0])
        idx = torch.randperm(flat.shape[0], device=flat.device)[:take]
        self.bank[:take] = flat[idx]
        self.filled = take

    @torch.no_grad()
    def query(self, q: torch.Tensor) -> torch.Tensor:
        """
        q: [B, C, T_frames] -> [B, C, T_frames]
        """
        if self.filled == 0:
            return torch.zeros_like(q)
        B, C, T = q.shape
        qn = F.normalize(q, dim=1)
        bank = self.bank[:self.filled]  # [M, C]
        sims = torch.einsum("bct,mc->btm", qn, bank)            # [B, T, M]
        topv, topi = torch.topk(sims, k=min(self.k, bank.shape[0]), dim=-1)
        neigh = bank[topi]                                      # [B, T, k, C]
        weights = F.softmax(topv, dim=-1).unsqueeze(-1)         # [B, T, k, 1]
        agg = (neigh * weights).sum(dim=2)                      # [B, T, C]
        return agg.permute(0, 2, 1)                             # [B, C, T]


# ---------------------------
# Speaker Embedding
# ---------------------------

class SpeakerEmbedding(nn.Module):
    def __init__(self, num_speakers: int = 1, emb_dim: int = 128):
        super().__init__()
        self.table = nn.Embedding(num_speakers, emb_dim)

    def forward(self, spk_ids: torch.Tensor, T: int):
        emb = self.table(spk_ids)  # [B, D]
        return emb.unsqueeze(-1).repeat(1, 1, T)  # [B, D, T]


# ---------------------------
# HiFi-GAN style Generator and Discriminators
# ---------------------------

class ResBlock(nn.Module):
    def __init__(self, ch: int, k: int = 3, dils: Tuple[int, int, int] = (1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList([nn.Conv1d(ch, ch, k, padding=d * (k // 2), dilation=d) for d in dils])
        self.convs2 = nn.ModuleList([nn.Conv1d(ch, ch, k, padding=1, dilation=1) for _ in dils])
        self.act = nn.LeakyReLU(0.2)

    def forward(self, x):
        for c1, c2 in zip(self.convs1, self.convs2):
            y = self.act(c1(x))
            y = self.act(c2(y))
            x = x + y
        return x

class UpsampleBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, scale: int):
        super().__init__()
        self.conv = nn.ConvTranspose1d(in_ch, out_ch, kernel_size=scale * 2, stride=scale, padding=scale // 2)
        self.act = nn.LeakyReLU(0.2)
        self.res = ResBlock(out_ch)

    def forward(self, x):
        x = self.act(self.conv(x))
        x = self.res(x)
        return x

class Generator(nn.Module):
    """
    ورودی: شرطی‌سازی فریم‌محور [B, C_cond, T_frames]
    خروجی: موج [B, 1, T_audio] با T_audio ≈ T_frames * 320 (5*4*4*4)
    """
    def __init__(self,
                 content_dim: int = 256,
                 f0_dim: int = 1,
                 retr_dim: int = 256,
                 spk_dim: int = 128,
                 base_ch: int = 256,
                 up_scales: Tuple[int, ...] = (5, 4, 4, 4)):  # 5*4*4*4 = 320
        super().__init__()
        in_dim = content_dim + f0_dim + retr_dim + spk_dim
        self.pre = nn.Conv1d(in_dim, base_ch, 7, padding=3)
        chs = [base_ch, 128, 64, 32, 32]
        self.ups = nn.ModuleList([UpsampleBlock(chs[i], chs[i + 1], up_scales[i]) for i in range(len(up_scales))])
        self.post = nn.Sequential(
            nn.LeakyReLU(0.2),
            nn.Conv1d(chs[len(up_scales)], 1, 7, padding=3),
            nn.Tanh()
        )

    def forward(self, cond: torch.Tensor):
        x = self.pre(cond)
        for up in self.ups:
            x = up(x)
        return self.post(x)  # [B, 1, T_audio]


class PeriodDiscriminator(nn.Module):
    def __init__(self, period: int = 3):
        super().__init__()
        self.period = period
        self.convs = nn.ModuleList([
            nn.Conv2d(1, 32, (5, 1), (3, 1), padding=(2, 0)),
            nn.Conv2d(32, 128, (5, 1), (3, 1), padding=(2, 0)),
            nn.Conv2d(128, 512, (5, 1), (3, 1), padding=(2, 0)),
        ])
        self.act = nn.LeakyReLU(0.2)
        self.out = nn.Conv2d(512, 1, (3, 1), padding=(1, 0))

    def forward(self, x):  # x: [B, 1, T]
        B, _, T = x.shape
        pad = (self.period - (T % self.period)) % self.period
        if pad > 0:
            x = F.pad(x, (0, pad), "reflect")
            T = x.shape[-1]
        x = x.view(B, 1, T // self.period, self.period)
        feats = []
        h = x
        for c in self.convs:
            h = self.act(c(h))
            feats.append(h)
        out = self.out(h)
        return out, feats

class ScaleDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        wn = nn.utils.weight_norm
        self.convs = nn.ModuleList([
            wn(nn.Conv1d(1, 16, 15, 1, padding=7)),
            wn(nn.Conv1d(16, 64, 41, 4, groups=4, padding=20)),
            wn(nn.Conv1d(64, 256, 41, 4, groups=16, padding=20)),
            wn(nn.Conv1d(256, 1024, 41, 4, groups=64, padding=20)),
        ])
        self.act = nn.LeakyReLU(0.2)
        self.out = wn(nn.Conv1d(1024, 1, 5, 1, padding=2))

    def forward(self, x):
        feats = []
        h = x
        for c in self.convs:
            h = self.act(c(h))
            feats.append(h)
        out = self.out(h)
        return out, feats

class Discriminators(nn.Module):
    def __init__(self, periods=(2, 3, 5, 7, 11), num_scales=3):
        super().__init__()
        self.mpds = nn.ModuleList([PeriodDiscriminator(p) for p in periods])
        self.msds = nn.ModuleList([ScaleDiscriminator() for _ in range(num_scales)])

    def forward_mpd(self, x):
        outs, feats = [], []
        for d in self.mpds:
            o, f = d(x)
            outs.append(o)
            feats.extend(f)
        return outs, feats

    def forward_msd(self, x):
        outs, feats = [], []
        h = x
        for i, d in enumerate(self.msds):
            o, f = d(h)
            outs.append(o)
            feats.extend(f)
            if i < len(self.msds) - 1:
                h = F.avg_pool1d(h, 2, 2)
        return outs, feats


# ---------------------------
# Losses
# ---------------------------

def gan_g_loss(fake_preds: List[torch.Tensor]):
    loss = 0.0
    for p in fake_preds:
        loss = loss + F.mse_loss(p, torch.ones_like(p))
    return loss

def gan_d_loss(real_preds: List[torch.Tensor], fake_preds: List[torch.Tensor]):
    loss = 0.0
    for pr, pf in zip(real_preds, fake_preds):
        loss = loss + F.mse_loss(pr, torch.ones_like(pr))
        loss = loss + F.mse_loss(pf, torch.zeros_like(pf))
    return loss

def feature_matching_loss(real_feats: List[torch.Tensor], fake_feats: List[torch.Tensor]):
    loss = 0.0
    for r, f in zip(real_feats, fake_feats):
        loss = loss + F.l1_loss(r, f)
    return loss


# ---------------------------
# Dataset
# ---------------------------

class SingleSpeakerDataset(Dataset):
    """
    برداشت تکه‌های ثابت از یک موج مرجع و تریم بر حسب مضرب hop برای هم‌ترازی فریم‌ها.
    """
    def __init__(self, wav: torch.Tensor, segment: int = 16000 * 3, hop: int = 320):
        """
        wav: [1, T] @16k, mono
        """
        self.hop = hop
        self.wav = trim_to_multiple(wav, hop)
        self.segment = max(2 * hop, (segment // hop) * hop)
        self._len = max(64, self.wav.shape[-1] // self.segment)

    def __len__(self):
        return self._len

    def __getitem__(self, idx):
        T = self.wav.shape[-1]
        if T > self.segment:
            s = random.randint(0, T - self.segment)
            clip = self.wav[:, s:s + self.segment]
        else:
            clip = pad_or_trim(self.wav, self.segment)
        clip = trim_to_multiple(clip, self.hop)
        return clip, torch.tensor(0, dtype=torch.long)


# ---------------------------
# Full RVC System (+ chunked content)
# ---------------------------

class RVCSystem(nn.Module):
    def __init__(self, cfg: RVCConfig):
        super().__init__()
        self.cfg = cfg
        self.content = HuBERTContentEncoder(cfg.content_dim)
        self.f0ext = F0Extractor(cfg.sr, cfg.hop)
        self.retr = RetrievalMemory(cfg.retr_dim, bank_size=65536, k=8)
        self.spk = SpeakerEmbedding(cfg.num_speakers, cfg.spk_dim)
        self.gen = Generator(cfg.content_dim, 1, cfg.retr_dim, cfg.spk_dim, up_scales=(5, 4, 4, 4))
        self.disc = Discriminators()

    @torch.inference_mode()
    def content_chunked(self, wav: torch.Tensor, chunk_sec: float = 8.0):
        """
        wav: [1,1,T] @16k. خروجی: [1, C, Tf] با اتصال فریم‌ها از چند تکه.
        پردازش تکه‌ای برای جلوگیری از OOM.
        """
        assert wav.dim() == 3 and wav.shape[0] == 1, "expect wav [1,1,T]"
        sr = self.cfg.sr
        hop = self.cfg.hop
        chunk_samples = int(chunk_sec * sr)

        # تریم کلی به مضرب hop
        T = wav.shape[-1]
        Tm = (T // hop) * hop
        wav = wav[..., :Tm]
        if Tm <= chunk_samples:
            return self.content(wav)

        feats = []
        start = 0
        while start < Tm:
            end = min(start + chunk_samples, Tm)
            chunk = wav[..., start:end]
            t = chunk.shape[-1]
            t_m = (t // hop) * hop
            if t_m < hop:
                break
            chunk = chunk[..., :t_m]
            f = self.content(chunk)  # [1, C, Tf_chunk]
            feats.append(f)
            start = end

        cat = torch.cat(feats, dim=-1)  # [1, C, Tf_total]
        return cat

    def forward_generator(self, wav_src: torch.Tensor, spk_ids: torch.Tensor):
        """
        wav_src: [B, 1, T] @16k
        returns: [B, 1, T]
        """
        B, _, T = wav_src.shape

        c = self.content(wav_src)                  # [B, Cc, Tf_c]
        r = self.retr.query(c)                     # [B, Cr, Tf_c]
        f0 = self.f0ext(wav_src)                   # [B, 1,  Tf_f0]
        s = self.spk(spk_ids, c.shape[-1])         # [B, Cs, Tf_c]

        # هم‌طول‌سازی فریم‌ها قبل از cat
        min_Tf = min(c.shape[-1], r.shape[-1], f0.shape[-1], s.shape[-1])
        if c.shape[-1] != min_Tf:  c = c[..., :min_Tf]
        if r.shape[-1] != min_Tf:  r = r[..., :min_Tf]
        if f0.shape[-1] != min_Tf: f0 = f0[..., :min_Tf]
        if s.shape[-1] != min_Tf:  s = s[..., :min_Tf]

        cond = torch.cat([c, f0, r, s], dim=1)     # [B, Csum, Tf]
        wav_hat = self.gen(cond)                   # [B, 1, Tf*320] ~= [B,1,T]

        # تطبیق طول خروجی با ورودی
        if wav_hat.shape[-1] != T:
            if wav_hat.shape[-1] > T:
                wav_hat = wav_hat[..., :T]
            else:
                wav_hat = F.pad(wav_hat, (0, T - wav_hat.shape[-1]))
        return wav_hat


# ---------------------------
# Training
# ---------------------------

def set_requires_grad(module: nn.Module, flag: bool):
    for p in module.parameters():
        p.requires_grad = flag

def train_rvc_epoch(system: RVCSystem, loader: DataLoader, opt_g, opt_d, sr: int, hop: int, n_mels: int, device="cuda"):
    system.train()
    for batch in loader:
        wav, spk = batch  # wav: [B, 1, T]
        wav = wav.to(device)
        spk = spk.to(device)

        # بانک بازیابی را از همین batch بساز (ساده و پایدار)
        with torch.no_grad():
            feats = system.content(wav)
            system.retr.build(feats)

        # ===================== پاس D =====================
        set_requires_grad(system.disc, True)

        with torch.no_grad():
            wav_hat_detached = system.forward_generator(wav, spk)  # بدون گراف G

        real_mpd, _ = system.disc.forward_mpd(wav)
        fake_mpd, _ = system.disc.forward_mpd(wav_hat_detached)

        real_msd, _ = system.disc.forward_msd(wav)
        fake_msd, _ = system.disc.forward_msd(wav_hat_detached)

        d_loss = gan_d_loss(real_mpd + real_msd, fake_mpd + fake_msd)
        opt_d.zero_grad(set_to_none=True)
        d_loss.backward()
        opt_d.step()

        # ===================== پاس G =====================
        set_requires_grad(system.disc, False)  # D بدون گرادیان؛ مسیر گرادیان به G برقرار است

        wav_hat = system.forward_generator(wav, spk)  # گراف تازه

        fake_mpd_g, fake_mpd_feats_g = system.disc.forward_mpd(wav_hat)
        fake_msd_g, fake_msd_feats_g = system.disc.forward_msd(wav_hat)

        # real feats را دوباره و بدون گراف می‌گیریم (برای FM)
        with torch.no_grad():
            real_mpd_g, real_mpd_feats_g = system.disc.forward_mpd(wav)
            real_msd_g, real_msd_feats_g = system.disc.forward_msd(wav)

        g_gan = gan_g_loss(fake_mpd_g + fake_msd_g)
        fm = feature_matching_loss(
            [f.detach() for f in (real_mpd_feats_g + real_msd_feats_g)],
            fake_mpd_feats_g + fake_msd_feats_g
        )

        mel_real = mel_spectrogram(wav, sr, n_fft=1024, hop=hop, n_mels=n_mels)
        mel_fake = mel_spectrogram(wav_hat, sr, n_fft=1024, hop=hop, n_mels=n_mels)
        mel_l1 = F.l1_loss(mel_fake, mel_real)

        g_loss = g_gan + 10.0 * fm + 45.0 * mel_l1
        opt_g.zero_grad(set_to_none=True)
        g_loss.backward()
        opt_g.step()

        # D را برای batch بعدی دوباره فعال کن
        set_requires_grad(system.disc, True)

        yield {
            "d_loss": float(d_loss.detach().cpu()),
            "g_gan": float(g_gan.detach().cpu()),
            "fm": float(fm.detach().cpu()),
            "mel_l1": float(mel_l1.detach().cpu()),
            "g_loss": float(g_loss.detach().cpu()),
        }


# ---------------------------
# Inference
# ---------------------------

@torch.inference_mode()
def convert_voice(system: RVCSystem, wav_src: torch.Tensor, target_spk_id: int, device="cuda"):
    """
    wav_src: [T] یا [1, T] -> [1, T]
    """
    system.eval()
    if wav_src.dim() == 1:
        wav_src = wav_src.unsqueeze(0)
    wav_src = wav_src.unsqueeze(0).to(device)  # [1, 1, T]
    spk = torch.tensor([target_spk_id], device=device, dtype=torch.long)
    wav_hat = system.forward_generator(wav_src, spk)  # [1, 1, T]
    return wav_hat.squeeze(0)  # [1, T]
