'''
Script to take in video, extract video & audio tensors, process with VFI model, save back the tensors to video using appropriate compression
'''

import os

import torch
import torch.nn.functional as F
import torchvision.io as io
from tqdm import tqdm

from src.model.model import VideoFrameInterpolation

BASE_DIR = "C:/Users/mithu/Desktop/Mithun/VFI Project/src/vids"
OUT_BASE_DIR = "C:/Users/mithu/Desktop/Mithun/VFI Project/src/vids_out"

def video_to_tensor(video_path):
    '''convert video to tensor of shape (T,C,H,W)'''

    target_path = video_path if os.path.isabs(video_path) or os.path.exists(video_path) else os.path.join(BASE_DIR, video_path)
    vframes, aframes, info = io.read_video(target_path, pts_unit="sec")
    vfps, afps = info["video_fps"], info.get("audio_fps", None)

    vframes = (vframes.permute(0, 3, 1, 2).float() / 255.0)
    return vframes, aframes, vfps, afps

def get_new_frames(model, vframes, batch_size=2):
    '''A Generator function yielding one second worth of new frames every iteration.'''
    sec_idx = 0
    T, _, H, W = vframes.shape
    device = next(model.parameters()).device

    while sec_idx < T - 1:
        final_idx = min(sec_idx + batch_size + 1, T)
        frame_pairs = torch.cat([vframes[sec_idx : final_idx - 1], vframes[sec_idx + 1 : final_idx]], dim=1)

        pad_h = (16 - H % 16) % 16
        pad_w = (16 - W % 16) % 16
        if pad_h > 0 or pad_w > 0:
            frame_pairs = F.pad(frame_pairs, (0, pad_w, 0, pad_h), mode="replicate")

        with torch.inference_mode():
            out, _, _ = model(frame_pairs.to(device))

        if pad_h > 0 or pad_w > 0:
            out = out[:, :, :H, :W]

        yield out.cpu(), sec_idx, final_idx
        sec_idx = final_idx - 1

def interpolate(vframes, get_new_frames):
    '''Takes the incoming output frames and interpolates them in btw the input frames'''
    _, C, H, W = vframes.shape
    accumulate = []
    with tqdm(total=vframes.shape[0], desc="Interpolating frames") as pbar:
        for out_frames, sec_idx, final_idx in get_new_frames:
            input_frames = vframes[sec_idx : final_idx]
            frame_pairs = torch.stack([input_frames[:-1], out_frames], dim=1)
            interpolated_frames = frame_pairs.reshape(-1, C, H, W)
            accumulate.append(interpolated_frames)
            pbar.update(out_frames.shape[0])
    accumulate.append(vframes[-1:])
    return torch.cat(accumulate, dim=0)

def tensor_to_video(out_frames, audio_frames, vfps, afps, out_video_path):
    '''convert the final video frame tensors back to video format with the audio frames merged'''
    new_vfps = round(2 * vfps)
    out_frames = (out_frames * 255.0).clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1)

    has_audio = audio_frames is not None and audio_frames.numel() > 0

    io.write_video(
        os.path.join(OUT_BASE_DIR, out_video_path),
        out_frames,
        new_vfps,
        audio_array=audio_frames if has_audio else None,
        audio_fps=afps if has_audio else None,
        video_codec="h264",
        audio_codec="aac" if has_audio else None
    )

if __name__ == "__main__":
    video_path = "car-detection.mp4"
    out_video_path = "car-detection-out-v5.mp4"
    batch_size = 2
    device = "cuda" if torch.cuda.is_available() else "cpu"

    checkpoint_path = r"C:\Users\mithu\Desktop\Mithun\VFI Project\model_checkpoint_v5.pt"
    model = VideoFrameInterpolation().to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    vframes, aframes, vfps, afps = video_to_tensor(video_path)
    out_frames = interpolate(vframes, get_new_frames(model, vframes, batch_size=batch_size))
    tensor_to_video(out_frames, aframes, vfps, afps, out_video_path)
