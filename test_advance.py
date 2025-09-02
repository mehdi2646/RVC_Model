# train_and_infer.py
import argparse
from pathlib import Path
import sys
import torch
import torchaudio
from torch.utils.data import DataLoader
from tqdm import tqdm

CUR_DIR = Path(__file__).resolve().parent
sys.path.append(str(CUR_DIR))

from rvc_advanced import (
    RVCConfig,
    RVCSystem,
    SingleSpeakerDataset,
    train_rvc_epoch,
    convert_voice,
)

def load_mono_resample(path: Path, sr: int) -> torch.Tensor:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    wav, srx = torchaudio.load(path)
    if wav.shape[0] > 1:
        wav = torch.mean(wav, dim=0, keepdim=True)
    if srx != sr:
        wav = torchaudio.functional.resample(wav, srx, sr)
    wav = wav / (wav.abs().max() + 1e-9)
    return wav  # [1, T]

def parse_args():
    p = argparse.ArgumentParser(description="Train RVC on a.wav and convert b.wav")
    p.add_argument("--a", type=str, default=r"d:\wav-bank\a.wav", help="Path to training reference wav (target speaker)")
    p.add_argument("--b", type=str, default=r"d:\test\b.wav", help="Path to source wav to be converted")
    p.add_argument("--out", type=str, default=r"d:\test\b_converted.wav", help="Output path for converted audio")
    p.add_argument("--save", type=str, default="rvc_a_advanced.pth", help="Path to save/load trained model")
    p.add_argument("--sr", type=int, default=16000, help="Sample rate")
    p.add_argument("--hop", type=int, default=320, help="Hop length (frames ~20ms @16k)")
    p.add_argument("--mels", type=int, default=80, help="Number of mel bins")
    p.add_argument("--segment_sec", type=float, default=3.0, help="Training segment length in seconds")
    p.add_argument("--batch", type=int, default=2, help="Batch size")
    p.add_argument("--steps", type=int, default=800, help="Training steps (try 1500-3000 for better quality)")
    p.add_argument("--lr", type=float, default=2e-4, help="Learning rate for both G and D")
    p.add_argument("--only_train", action="store_true", help="Only train, skip inference")
    p.add_argument("--only_infer", action="store_true", help="Only inference, load --save checkpoint")
    p.add_argument("--retr_chunk_sec", type=float, default=8.0, help="Chunk seconds for retrieval features to avoid OOM")
    return p.parse_args()

def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cfg = RVCConfig(sr=args.sr, hop=args.hop, num_speakers=1, n_mels=args.mels)
    system = RVCSystem(cfg).to(device)

    a_path = Path(args.a)
    b_path = Path(args.b)
    out_path = Path(args.out)
    save_path = Path(args.save)

    # ====== Training ======
    if not args.only_infer:
        print(f"[INFO] Loading training reference: {a_path}")
        wav_a = load_mono_resample(a_path, cfg.sr)  # [1, T]
        segment = int(cfg.sr * args.segment_sec)
        dataset = SingleSpeakerDataset(wav_a, segment=segment, hop=cfg.hop)
        loader = DataLoader(dataset, batch_size=args.batch, shuffle=True, drop_last=True)

        opt_g = torch.optim.AdamW(system.gen.parameters(), lr=args.lr, betas=(0.8, 0.99))
        opt_d = torch.optim.AdamW(system.disc.parameters(), lr=args.lr, betas=(0.8, 0.99))

        total_steps = args.steps
        pbar = tqdm(total=total_steps, desc="Training")
        while total_steps > 0:
            for log in train_rvc_epoch(system, loader, opt_g, opt_d, cfg.sr, cfg.hop, cfg.n_mels, device=device):
                pbar.set_postfix(log)
                pbar.update(1)
                total_steps -= 1
                if total_steps <= 0:
                    break
        pbar.close()

        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(system.state_dict(), str(save_path))
        print(f"[OK] Model saved to: {save_path}")

    # ====== Inference ======
    if not args.only_train:
        if args.only_infer:
            if not save_path.exists():
                raise FileNotFoundError(f"Checkpoint not found: {save_path}")
            system.load_state_dict(torch.load(str(save_path), map_location=device))
            print(f"[INFO] Loaded checkpoint: {save_path}")

        if not b_path.exists():
            raise FileNotFoundError(f"Source file for conversion not found: {b_path}")

        # Build retrieval memory from a.wav using chunked features to avoid OOM
        print(f"[INFO] Preparing retrieval memory from: {a_path}")
        wav_a_full = load_mono_resample(a_path, cfg.sr).to(device).unsqueeze(0)  # [1,1,T]
        with torch.inference_mode():
            feats_ref = system.content_chunked(wav_a_full, chunk_sec=args.retr_chunk_sec)
            system.retr.build(feats_ref)

        # Convert b.wav
        print(f"[INFO] Converting source: {b_path}")
        wav_b = load_mono_resample(b_path, cfg.sr).squeeze(0)  # [T]
        with torch.inference_mode():
            wav_out = convert_voice(system, wav_b, target_spk_id=0, device=device)  # [1, T]
            wav_out = wav_out.clamp(-1, 1).cpu()

        out_path.parent.mkdir(parents=True, exist_ok=True)
        torchaudio.save(str(out_path), wav_out, cfg.sr)
        print(f"[DONE] Converted file written to: {out_path}")

if __name__ == "__main__":
    main()
