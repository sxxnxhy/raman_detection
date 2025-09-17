import torch
import torch.nn as nn
import torch.nn.functional as F
import config

class SelfAttention(nn.Module):
    def __init__(self, in_channels):
        super(SelfAttention, self).__init__()
        # nn.Linear를 사용하여 어텐션 스코어를 계산 (W와 b를 모두 관리)
        self.attention_scores = nn.Linear(in_channels, 1)

    def forward(self, x):
        # shape of X: (Batch, Channels, Length)
        
        # shape change to fit the Linear layer : (Batch, Length, Channels)
        x_permuted = x.permute(0, 2, 1)

        # calculating the attention scores (Batch, Length, 1)
        e = torch.tanh(self.attention_scores(x_permuted))
        
        # 어텐션 가중치 계산
        # calculating the attention weights
        a = F.softmax(e, dim=1)
        
        # 가중치를 입력에 적용 (Broadcasting)
        # x_permuted가 아닌 원본 x에 곱해야 채널에 가중치가 적용됨
        # (Batch, Channels, Length) * (Batch, 1, Length)
        output = x * a.permute(0, 2, 1)
        
        return output


class RamanClassifier(nn.Module):
    def __init__(self, num_features, num_classes=config.NUM_CLASSES):
        super(RamanClassifier, self).__init__()

        self.conv_layers = nn.Sequential(
            nn.Conv1d(in_channels=num_features, out_channels=32, kernel_size=5, padding='same'),
            nn.ReLU(),
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=5, padding='same'),
            nn.ReLU(),
            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=5, padding='same'),
            nn.ReLU(),
            nn.Dropout(0.5)
        )
    
        self.attention = SelfAttention(in_channels=128)
        
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        
        self.fc_layers = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        
        # Conv 레이어로 특징 추출
        x = self.conv_layers(x)
        
        # 추출된 특징에 어텐션 적용
        x = self.attention(x)
        
        x = self.avg_pool(x)
        x = torch.flatten(x, 1)
        x = self.fc_layers(x)
        return x