import torch
import torch.nn as nn
import torch.nn.functional as F

class Padding(nn.Module):
    def __init__(self):
        super(Padding, self).__init__()
    def forward(self, x):
        x = F.pad(x, [0,0,1,1], mode='constant')
        x = F.pad(x, [1,1,0,0], mode='circular')
        return x
    
class DePadding(nn.Module):
    def __init__(self, slice_pad=slice(1,-1)):
        super(DePadding, self).__init__()
        self.slice = slice_pad
    def forward(self, x):
        return x[:,:,self.slice, self.slice]
    
# 自编码器模型
class MultiInputAutoencoder(nn.Module):
    def __init__(self, x1_channels, x2_channels, x3_channels):
        super(MultiInputAutoencoder, self).__init__()

        # Encoder for input 1
        self.encoder1 = nn.Sequential(
            Padding(),
            nn.Conv2d(x1_channels, 512, kernel_size=3, stride=2),
            nn.BatchNorm2d(512),
            nn.GELU(),
            Padding(),
            nn.Conv2d(512, 1024, kernel_size=3, stride=2),
            nn.BatchNorm2d(1024),
            nn.GELU(),
            Padding(),
            nn.Conv2d(1024, 2048, kernel_size=3, stride=1),
            nn.BatchNorm2d(2048),
            nn.GELU(),
            Padding(),
            nn.Conv2d(2048, 4096, kernel_size=3, stride=1),
            nn.BatchNorm2d(4096),
            nn.GELU()
        )

        # Encoder for input 2
        self.encoder2 = nn.Sequential(
            Padding(),
            nn.Conv2d(x2_channels, 256, kernel_size=3, stride=2),
            nn.BatchNorm2d(256),
            nn.GELU(),
            Padding(),
            nn.Conv2d(256, 512, kernel_size=3, stride=1),
            nn.BatchNorm2d(512),
            nn.GELU(),
            Padding(),
            nn.Conv2d(512, 1024, kernel_size=3, stride=1),
            nn.BatchNorm2d(1024),
            nn.GELU(),
            Padding(),
            nn.Conv2d(1024, 2048, kernel_size=3, stride=1),
            nn.BatchNorm2d(2048),
            nn.GELU()
        )
        
        
        # Encoder for input 3
        self.encoder3 = nn.Sequential(
            Padding(),
            nn.Conv2d(x3_channels, 128, kernel_size=3, stride=1), 
            nn.BatchNorm2d(128),
            nn.GELU(),
            Padding(),
            nn.Conv2d(128, 256, kernel_size=3, stride=1), 
            nn.BatchNorm2d(256),
            nn.GELU(),
            Padding(),
            nn.Conv2d(256, 512, kernel_size=3, stride=1), 
            nn.BatchNorm2d(512),
            nn.GELU(),
            Padding(),
            nn.Conv2d(512, 1024, kernel_size=3, stride=1), 
            nn.BatchNorm2d(1024),
            nn.GELU()
        )

        # Combined latent space
        self.latent = nn.Sequential(
            Padding(),
            nn.Conv2d(1024 * 7, 1024, kernel_size=3, stride=1), 
            nn.GELU(),
            Padding(),
            nn.Conv2d(1024, 1024, kernel_size=3, stride=1),
            nn.BatchNorm2d(1024),
            nn.GELU(),
            nn.Conv2d(1024, 8, kernel_size=1, stride=1),
        )

        
        
        
        # Decoder for input 1: reconstruct to (B, 112, 180, 360)
        self.decoder1 = nn.Sequential(
            nn.ConvTranspose2d(8, 2048, kernel_size=3, stride=1),  # (B, 64, 90, 180)
            DePadding(),
            nn.BatchNorm2d(2048),
            nn.GELU(),
            nn.ConvTranspose2d(2048, 1024, kernel_size=3, stride=1),  # (B, 64, 90, 180)
            DePadding(),
            nn.BatchNorm2d(1024),
            nn.GELU(),
            nn.ConvTranspose2d(1024, 512, kernel_size=3, stride=2),  # (B, 64, 90, 180)
            DePadding(slice_pad=slice(0,-1)),
            nn.BatchNorm2d(512),
            nn.GELU(),
            nn.ConvTranspose2d(512, x1_channels, kernel_size=3, stride=2),  # (B, 112, 180, 360)
            DePadding(slice_pad=slice(0,-1)),
        )

        # Decoder for input 2: reconstruct to (B, 56, 90, 180)
        self.decoder2 = nn.Sequential(
            nn.ConvTranspose2d(8, 1024, kernel_size=3, stride=1),  # (B, 64, 90, 180)
            DePadding(),
            nn.BatchNorm2d(1024),
            nn.GELU(),
            nn.ConvTranspose2d(1024, 512, kernel_size=3, stride=1),  # (B, 64, 90, 180)
            DePadding(),
            nn.BatchNorm2d(512),
            nn.GELU(),
            nn.ConvTranspose2d(512, 256, kernel_size=3, stride=1),  # (B, 64, 90, 180)
            DePadding(),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.ConvTranspose2d(256, x2_channels, kernel_size=3, stride=2),  # (B, 56, 90, 180)
            DePadding(slice_pad=slice(0,-1)),
        )

        # Decoder for input 3: reconstruct to (B, 28, 45, 90)
        self.decoder3 = nn.Sequential(
            nn.ConvTranspose2d(8, 512, kernel_size=3, stride=1),  # (B, 64, 90, 180)
            DePadding(),
            nn.BatchNorm2d(512),
            nn.GELU(),
            nn.ConvTranspose2d(512, 256, kernel_size=3, stride=1),  # (B, 64, 90, 180)
            DePadding(),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.ConvTranspose2d(256, 128, kernel_size=3, stride=1),  # (B, 64, 90, 180)
            DePadding(),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.ConvTranspose2d(128, x3_channels, kernel_size=1, stride=1),  # (B, 28, 45, 90)
        )
    
    def encoder(self, x1, x2, x3):
        # Encoder
        enc1 = self.encoder1(x1)
        enc2 = self.encoder2(x2)
        enc3 = self.encoder3(x3)    
        latent = self.latent(torch.cat((enc1, enc2, enc3), dim=1))
        return latent
    
    def decoder(self, latent):
        out1 = self.decoder1(latent)
        out2 = self.decoder2(latent)
        out3 = self.decoder3(latent)
        return out1, out2, out3

    def forward(self, data):
        x1, x2, x3 = data
        latent = self.encoder(x1, x2, x3)
        x1, x2, x3 = self.decoder(latent)
        return x1, x2, x3

class MultiInputAutoencoderWrapper(nn.Module):
    def __init__(self, *args, **kwargs):
        super(MultiInputAutoencoderWrapper, self).__init__()
        self.model = MultiInputAutoencoder(*args, **kwargs)
        
        print('MultiInputAutoencoderWrapper, learnable parameters:',
              sum(param.numel() for param in self.parameters()))

    
    @torch.no_grad
    def encoder_only(self, x):
        x1, x2, x3 = x
        B, H_x1, W_x1, T_x1, C_x1 = x1.size()
        B, H_x2, W_x2, T_x2, C_x2 = x2.size()
        B, H_x3, W_x3, T_x3, C_x3 = x3.size()

        x1 = x1.permute(0,4,3,1,2).reshape(B, C_x1 * T_x1, H_x1, W_x1)
        x2 = x2.permute(0,4,3,1,2).reshape(B, C_x2 * T_x2, H_x2, W_x2)
        x3 = x3.permute(0,4,3,1,2).reshape(B, C_x3 * T_x3, H_x3, W_x3)
        return self.model.encoder(x1, x2, x3)


    def forward(self, x):
        x1, x2, x3 = x
        B, H_x1, W_x1, T_x1, C_x1 = x1.size()
        B, H_x2, W_x2, T_x2, C_x2 = x2.size()
        B, H_x3, W_x3, T_x3, C_x3 = x3.size()

        x1 = x1.permute(0,4,3,1,2).reshape(B, C_x1 * T_x1, H_x1, W_x1)
        x2 = x2.permute(0,4,3,1,2).reshape(B, C_x2 * T_x2, H_x2, W_x2)
        x3 = x3.permute(0,4,3,1,2).reshape(B, C_x3 * T_x3, H_x3, W_x3)

        x1, x2, x3 = self.model([x1, x2, x3])

        x1 = x1.reshape(B, C_x1, T_x1, H_x1, W_x1).permute(0,3,4,2,1).contiguous()
        x2 = x2.reshape(B, C_x2, T_x2, H_x2, W_x2).permute(0,3,4,2,1).contiguous()
        x3 = x3.reshape(B, C_x3, T_x3, H_x3, W_x3).permute(0,3,4,2,1).contiguous()

        return x1, x2, x3 

# 测试模型
if __name__ == "__main__":
    # 定义输入矩阵
    input1 = torch.rand(1, 60, 180, 8, 68)
    input2 = torch.rand(1, 30, 90, 4, 68)
    input3 = torch.rand(1, 15, 45, 2, 68)

    # torch.Size([1, 60, 180, 8, 68])
    # torch.Size([1, 30, 90, 4, 68])
    # torch.Size([1, 15, 45, 2, 68])

    # 创建模型
    model = MultiInputAutoencoderWrapper(68*8, 68*4, 68*2)
    print('# model parameters:', sum(param.numel() for param in model.parameters()))
    output1, output2, output3 = model([input1, input2, input3])
    
    # 打印输出结果
    print("Output 1 shape:", output1.shape)
    print("Output 2 shape:", output2.shape) 
    print("Output 3 shape:", output3.shape)

    latent = model.encoder_only([input1, input2, input3])
    print(latent.shape)