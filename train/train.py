import argparse
import json

import torch
import torch.nn as nn
import torch.optim as optim
from rich import panel, print
from tqdm import tqdm

from src.data.dataloaders import get_dataloaders
from src.model.config import train_config
from src.model.model import VideoFrameInterpolation
from src.train.loss_function import Loss

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
if torch.cuda.is_available():
    print(f"CUDA Device: {torch.cuda.get_device_name(0)}")
    print(f"FlashAttention SDP enabled: {torch.backends.cuda.flash_sdp_enabled()}")
    print(f"MemEfficient SDP enabled:  {torch.backends.cuda.mem_efficient_sdp_enabled()}")

def log(val_loss, train_loss, step):
    """Log validation and training loss to JSON files."""
    with open("val_loss_v6_3.json", "w") as f:
        json.dump({
            "step": step,
            "val_loss": val_loss
        }, f)
        f.write("\n")

    with open("train_loss_v6_3.json", "w") as f:
        json.dump({
            "step": step,
            "train_loss": train_loss
        }, f)
        f.write("\n")


def save(raw_model: VideoFrameInterpolation, optimizer: torch.optim, scheduler: torch.optim.lr_scheduler):
    torch.save(raw_model.state_dict(), "model_checkpoint_v6_3.pt")
    torch.save(optimizer.state_dict(), "optimizer_checkpoint_v6_3.pt")
    torch.save(scheduler.state_dict(), "scheduler_checkpoint_v6_3.pt")


def train_step(model, x, y, optimizer, scheduler, criterion, device):
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
        optimizer.zero_grad(set_to_none=True)
        out, warp_I0, warp_I2 = model(x)
        loss = criterion(out, y) + 0.25 * (criterion(warp_I0, y) + criterion(warp_I2, y))  # adding the loss of warped images to the final output loss
    loss.backward()

    optimizer.step()
    scheduler.step()

    imgs_processed = x.size(0)
    return loss.item(), imgs_processed


def eval_step(model, x, y, criterion, device):
    with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
        out, warp_I0, warp_I2 = model(x)
        loss = criterion(out, y) + 0.25 * (criterion(warp_I0, y) + criterion(warp_I2, y))  # adding the loss of warped images to the final output loss
    return loss.item()


def train(
    Model: VideoFrameInterpolation,
    epochs: int,
    train_dataloader: ...,
    val_dataloader: ...,
    train_conf: train_config,
    device,
):
    raw_model = Model().to(device)
    raw_model.load_state_dict(torch.load("C:\\Users\\mithu\\Desktop\\Mithun\\VFI Project\\model_checkpoint_v6_2.pt", map_location=device))
    model = torch.compile(raw_model)

    params = sum(param.numel() for param in model.parameters())
    print(panel.Panel(f"Total Model parameters :{params:_}", style="blue"))

    criterion = Loss(eps=1e-6, lambda_grad=0.3)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=train_conf.lr,
        weight_decay=train_conf.weight_decay,
        fused=(device == "cuda"),
    )
    optimizer.load_state_dict(torch.load("C:\\Users\\mithu\\Desktop\\Mithun\\VFI Project\\optimizer_checkpoint_v6_2.pt", map_location=device))
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs * len(train_dataloader), train_conf.lr * 0.1
    )
    scheduler.load_state_dict(torch.load("C:\\Users\\mithu\\Desktop\\Mithun\\VFI Project\\scheduler_checkpoint_v6_2.pt", map_location=device))

    print(panel.Panel("Training starting...", style="green"))
    step = 0
    total_train_images = len(train_dataloader.dataset)
    total_val_images = len(val_dataloader.dataset)
    train_loss_lst = []
    val_loss_lst = []
    for epoch in range(epochs):
        with tqdm(total=total_train_images, desc=f"Train Epoch {epoch + 1}/{epochs}", unit="img") as pbar:
            for x, y in train_dataloader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                train_loss, imgs_processed = train_step(model, x, y, optimizer, scheduler, criterion, device)
                pbar.update(imgs_processed)
                if step % 20 == 0:
                    pbar.set_postfix({"train_loss": f"{train_loss:.4f}"})
                step += 1
                train_loss_lst.append(train_loss)

        val_loss = 0
        count = 0
        with tqdm(total=total_val_images, desc=f"Val Epoch {epoch + 1}/{epochs}", unit="img") as val_pbar:
            for val_x, val_y in val_dataloader:
                val_x, val_y = val_x.to(device, non_blocking=True), val_y.to(device, non_blocking=True)
                val_loss += eval_step(model, val_x, val_y, criterion, device)
                count += 1
                val_pbar.update(val_x.size(0))
                val_pbar.set_postfix({"val_loss": f"{val_loss / count:.4f}"})
                
        avg_val = val_loss / count
        val_loss_lst.append(avg_val)
        log(val_loss_lst, train_loss_lst, epoch + 1)

        save(raw_model, optimizer, scheduler)
        print(panel.Panel(f"Model saved after epoch {epoch + 1}", style="green"))


if __name__ == "__main__":
    train_conf = train_config()
    ROOT_DIR = "C:/Users/mithu/Desktop/Mithun/VFI Project/src/vimeo_triplet"
    BATCH_SIZE = train_conf.batch_size
    NUM_WORKERS = 2
    CROP_SIZE = (224, 224)
    loader = get_dataloaders(ROOT_DIR, BATCH_SIZE, NUM_WORKERS, CROP_SIZE)
    train_dataloader = loader.get_trainloader()
    val_dataloader = loader.get_valloader()

    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()

    train(
        VideoFrameInterpolation,
        epochs=args.epochs,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        train_conf=train_conf,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )