import torch
import os

# 데이터 및 모델 경로
# DATA_DIR = './data'
DATA_DIR = 'C:/Users/syoo/Desktop/화생방/라만/241025_실제전달폴더/모의데이터'
MODEL_SAVE_DIR = './saved_models'
MODEL_SAVE_PATH = os.path.join(MODEL_SAVE_DIR, 'raman_classifier_v2.pth')

# 학습 하이퍼파라미터
BATCH_SIZE = 256
NUM_EPOCHS = 100
LEARNING_RATE = 0.001
NUM_WORKERS = 4  # 데이터 로딩에 사용할 CPU 코어 수
BEST_ACCURACY = 90

# 데이터셋 관련
TEST_SPLIT_RATIO = 0.3
RANDOM_SEED = 42
NUM_CLASSES = 5 
CLASS_LABELS = ["NB", "2-CEES", "DMMP", "4-NP&MC", "2-CEPS"]

# 장치 설정
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')