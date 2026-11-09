import sys

import torch
import torch.nn as nn

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

try:
    from src.unet_parts import DoubleConv, Down, OutConv, Up
except ImportError:
    from unet_parts import DoubleConv, Down, OutConv, Up


class UNet(nn.Module):
    """
    Kiến trúc mạng U-Net hoàn chỉnh cho bài toán phân đoạn vạch đường và mặt đường.
    """

    def __init__(self, n_channels: int = 3, n_classes: int = 3) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes

        # Nhánh Encoder (Contracting Path)
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        self.down4 = Down(512, 1024)

        # Nhánh Decoder (Expansive Path)
        self.up1 = Up(1024, 512)
        self.up2 = Up(512, 256)
        self.up3 = Up(256, 128)
        self.up4 = Up(128, 64)

        # Khối đầu ra 1x1
        self.outc = OutConv(64, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        logits = self.outc(x)
        return logits


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(n_channels=3, n_classes=3).to(device)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("=" * 70)
    print(f"KIỂM THỬ TUẦN 4 - MÔ HÌNH U-NET (Thiết bị: {device})")
    print(f"Tổng số tham số huấn luyện: {total_params:,}")
    print("=" * 70)

    test_shapes = [
        (2, 3, 360, 480),
        (2, 3, 361, 481),
    ]

    with torch.no_grad():
        for shape in test_shapes:
            x_in = torch.randn(*shape, device=device)
            y_out = model(x_in)
            expected = (shape[0], model.n_classes, shape[2], shape[3])

            print(f"\n[Test] Input shape  : {tuple(x_in.shape)}")
            print(f"       Output shape : {tuple(y_out.shape)}")
            assert y_out.shape == expected, (
                f"Kích thước đầu ra {y_out.shape} không khớp với {expected}!"
            )
            print("       => Đạt yêu cầu: Xử lý lệch kích thước bằng F.pad và concat thành công!")

