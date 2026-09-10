import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLUBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=False, groups=groups)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class ContextEmbeddingBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.bn = nn.BatchNorm2d(in_ch)
        self.conv_1x1 = ConvBNReLUBlock(in_ch, out_ch, kernel_size=1, padding=0)
        self.conv_3x3 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)

    def forward(self, x):
        feat = self.gap(x)
        feat = self.bn(feat)
        feat = self.conv_1x1(feat)
        return self.conv_3x3(x + feat)


class GatherAndExpansionLayer(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, expand_ratio=6):
        super().__init__()
        self.stride = stride
        mid_ch = in_ch * expand_ratio

        if stride == 1:
            self.conv = nn.Sequential(
                ConvBNReLUBlock(in_ch, in_ch, kernel_size=3, padding=1),
                ConvBNReLUBlock(in_ch, mid_ch, kernel_size=3, padding=1, groups=in_ch),
                nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch)
            )
        else:
            self.conv = nn.Sequential(
                ConvBNReLUBlock(in_ch, in_ch, kernel_size=3, padding=1),
                ConvBNReLUBlock(in_ch, mid_ch, kernel_size=3, stride=2, padding=1, groups=in_ch),
                ConvBNReLUBlock(mid_ch, mid_ch, kernel_size=3, padding=1, groups=mid_ch),
                nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch)
            )
            self.shortcut = nn.Sequential(
                ConvBNReLUBlock(in_ch, in_ch, kernel_size=3, stride=2, padding=1, groups=in_ch),
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch)
            )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        if self.stride == 1:
            return self.relu(x + self.conv(x))
        else:
            return self.relu(self.shortcut(x) + self.conv(x))


class BilateralGuidedAggregation(nn.Module):

    def __init__(self, out_ch=128):
        super().__init__()

        self.db_conv = nn.Sequential(
            ConvBNReLUBlock(64, out_ch, kernel_size=3, padding=1),
            nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False)
        )

        self.sb_conv = nn.Sequential(
            ConvBNReLUBlock(128, out_ch, kernel_size=3, padding=1)
        )

        self.conv_out = ConvBNReLUBlock(out_ch, out_ch, kernel_size=3, padding=1)

    def forward(self, db_feat, sb_feat):
        db_up = self.db_conv(db_feat)
        sb_up = F.interpolate(
            sb_feat,
            size=db_up.size()[2:],
            mode='bilinear',
            align_corners=False
        )
        sb_up = self.sb_conv(sb_up)
        fused = db_up + sb_up

        fused = F.interpolate(
            fused,
            scale_factor=0.25,
            mode='bilinear',
            align_corners=False
        )

        return self.conv_out(fused)

class SegmentHead(nn.Module):
    def __init__(self, in_ch, mid_ch, num_classes):
        super().__init__()
        self.conv = ConvBNReLUBlock(in_ch, mid_ch, kernel_size=3, padding=1)
        self.drop = nn.Dropout2d(0.1)
        self.cls = nn.Conv2d(mid_ch, num_classes, kernel_size=1)

    def forward(self, x, size):
        x = self.conv(x)
        x = self.drop(x)
        x = self.cls(x)
        return F.interpolate(x, size=size, mode='bilinear', align_corners=False)


class BiSeNetv2(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()

        self.detail = nn.Sequential(
            ConvBNReLUBlock(3, 64, kernel_size=3, stride=2, padding=1),
            ConvBNReLUBlock(64, 64, kernel_size=3, stride=1, padding=1),
            ConvBNReLUBlock(64, 64, kernel_size=3, stride=2, padding=1),
            ConvBNReLUBlock(64, 64, kernel_size=3, stride=1, padding=1),
            ConvBNReLUBlock(64, 64, kernel_size=3, stride=2, padding=1),
        )

        self.stem = nn.Sequential(
            ConvBNReLUBlock(3, 16, kernel_size=3, stride=2, padding=1),
            ConvBNReLUBlock(16, 16, kernel_size=3, stride=1, padding=1),
        )
        self.stg3 = nn.Sequential(
            GatherAndExpansionLayer(16, 32, stride=2),
            GatherAndExpansionLayer(32, 32, stride=1),
        )
        self.stg4 = nn.Sequential(
            GatherAndExpansionLayer(32, 64, stride=2),
            GatherAndExpansionLayer(64, 64, stride=1),
        )
        self.stg5 = nn.Sequential(
            GatherAndExpansionLayer(64, 128, stride=2),
            GatherAndExpansionLayer(128, 128, stride=1),
            GatherAndExpansionLayer(128, 128, stride=1),
        )
        self.ce = ContextEmbeddingBlock(128, 128)

        self.bga = BilateralGuidedAggregation(out_ch=128)
        self.head = SegmentHead(128, 1024, num_classes)

    def forward(self, x):
        input_size = x.size()[2:]
        feat_detail = self.detail(x)

        feat_stem = self.stem(x)
        feat_stg3 = self.stg3(feat_stem)
        feat_stg4 = self.stg4(feat_stg3)
        feat_stg5 = self.stg5(feat_stg4)
        feat_semantic = self.ce(feat_stg5)

        fused = self.bga(feat_detail, feat_semantic)
        logits = self.head(fused, size=input_size)
        return logits