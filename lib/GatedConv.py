import jittor as jt


class GatedConv2dWithActivation(jt.nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, batch_norm=True, activation=None):
        super(GatedConv2dWithActivation, self).__init__()
        self.batch_norm = batch_norm
        if activation is None:
            activation = jt.nn.LeakyReLU(0.2)
        self.activation = activation
        self.conv2d = jt.nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)
        self.mask_conv2d = jt.nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)
        self.batch_norm2d = jt.nn.BatchNorm2d(out_channels)
        self.sigmoid = jt.nn.Sigmoid()
        for m in self.modules():
            if isinstance(m, jt.nn.Conv2d):
                jt.init.kaiming_normal_(m.weight)

    def gated(self, mask):
        return self.sigmoid(mask)

    def execute(self, input):
        x = self.conv2d(input)
        mask = self.mask_conv2d(input)
        if self.activation is not None:
            x = self.activation(x) * self.gated(mask)
        else:
            x = x * self.gated(mask)
        if self.batch_norm:
            return self.batch_norm2d(x)
        return x
