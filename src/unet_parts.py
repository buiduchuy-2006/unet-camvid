from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """
    Khối tích chập kép của U-Net:
    Conv2d(3x3, padding=1) -> BatchNorm2d -> ReLU(inplace=True) ->
    Conv2d(3x3, padding=1) -> BatchNorm2d -> ReLU(inplace=True)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        mid_channels: Optional[int] = None,
    ) -> None:
        super().__init__()
        if mid_channels is None:
            mid_channels = out_channels

        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x)


class Down(nn.Module):
    """
    Khối thu nhỏ kích thước đặc trưng (Downsampling):
    MaxPool2d(2) -> DoubleConv
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.maxpool_conv(x)


class Up(nn.Module):
    """
    Khối phóng đại kích thước đặc trưng (Upsampling) và nối Skip Connection:
    - Dùng nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
    - Xử lý lệch kích thước bằng F.pad trước khi nối bằng torch.cat([x_skip, x_up], dim=1)
    - Đưa qua DoubleConv
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(
            in_channels, in_channels // 2, kernel_size=2, stride=2
        )
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x_up: torch.Tensor, x_skip: torch.Tensor) -> torch.Tensor:
        x_up = self.up(x_up)

        # Tính độ lệch chiều cao (H) và chiều rộng (W)
        diffY = x_skip.size()[2] - x_up.size()[2]
        diffX = x_skip.size()[3] - x_up.size()[3]

        # Bù kích thước cho x_up trước khi concat
        x_up = F.pad(
            x_up,
            [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2],
        )

        # Nối skip connection theo chiều kênh (dim=1)
        x = torch.cat([x_skip, x_up], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    """
    Khối tích chập đầu ra dùng Conv2d(1x1) ánh xạ về số lớp cần phân đoạn.
    """

    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)

