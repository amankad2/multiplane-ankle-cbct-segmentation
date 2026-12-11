import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """
    Apply two consecutive convolutional layers.

    Each convolution is followed by batch normalization
    and a ReLU activation.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        """Apply the two convolutional layers."""
        return self.layers(x)


class DownBlock(nn.Module):
    """
    Downsample feature maps and apply a double
    convolution block.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.layers = nn.Sequential(
            nn.MaxPool2d(kernel_size=2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        """Reduce spatial resolution and extract features."""
        return self.layers(x)


class UpBlock(nn.Module):
    """
    Upsample decoder features, concatenate encoder
    features, and apply a double convolution block.
    """

    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()

        # Double the spatial resolution of decoder features.
        self.up = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=2,
            stride=2
        )

        # Process concatenated decoder and encoder features.
        self.conv = DoubleConv(
            out_channels + skip_channels,
            out_channels
        )

    def forward(self, x, skip):
        """
        Upsample decoder features and combine them
        with the corresponding encoder features.
        """

        # Increase the spatial resolution.
        x = self.up(x)

        # Calculate any difference in spatial dimensions.
        diff_height = skip.size(2) - x.size(2)
        diff_width = skip.size(3) - x.size(3)

        # Match the encoder feature dimensions if necessary.
        x = F.pad(
            x,
            [
                diff_width // 2,
                diff_width - diff_width // 2,
                diff_height // 2,
                diff_height - diff_height // 2
            ]
        )

        # Concatenate along the feature-channel dimension.
        x = torch.cat([skip, x], dim=1)

        return self.conv(x)


class UNet2D(nn.Module):
    """
    Two-dimensional U-Net for multi-class segmentation
    of ankle CBCT images.

    The network accepts single-channel images and
    produces four-channel segmentation logits.
    """

    def __init__(self, in_channels=1, num_classes=4, base_channels=32):
        super().__init__()

        # Initial convolutional feature extraction.
        self.initial = DoubleConv(
            in_channels,
            base_channels
        )

        # Encoder: progressively reduce spatial resolution.
        self.down1 = DownBlock(
            base_channels,
            base_channels * 2
        )

        self.down2 = DownBlock(
            base_channels * 2,
            base_channels * 4
        )

        self.down3 = DownBlock(
            base_channels * 4,
            base_channels * 8
        )

        # Bottleneck: extract high-level image features.
        self.down4 = DownBlock(
            base_channels * 8,
            base_channels * 16
        )

        # Decoder: restore spatial resolution using
        # features from corresponding encoder levels.
        self.up1 = UpBlock(
            base_channels * 16,
            base_channels * 8,
            base_channels * 8
        )

        self.up2 = UpBlock(
            base_channels * 8,
            base_channels * 4,
            base_channels * 4
        )

        self.up3 = UpBlock(
            base_channels * 4,
            base_channels * 2,
            base_channels * 2
        )

        self.up4 = UpBlock(
            base_channels * 2,
            base_channels,
            base_channels
        )

        # Convert the final feature maps into class logits.
        self.output_conv = nn.Conv2d(
            base_channels,
            num_classes,
            kernel_size=1
        )

    def forward(self, x):
        """
        Perform the U-Net forward pass and return
        unnormalized segmentation logits.
        """

        # Extract encoder features at each resolution.
        x1 = self.initial(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        # Extract bottleneck features.
        x5 = self.down4(x4)

        # Reconstruct spatial resolution with skip connections.
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        # Produce one logit per class for every pixel.
        logits = self.output_conv(x)

        return logits