import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import torch
from torch.utils.data import Dataset, DataLoader
import config

def create_labeled_data(class_labels):
    label_map = {label.lower(): i for i, label in enumerate(class_labels)}
    print(label_map)
    return label_map


def load_and_preprocess_data(data_dir, class_labels, test_split_ratio, random_state):
    class_map = create_labeled_data(class_labels)
    
    raw_data_list = []  # 패딩 전 원본 데이터를 담을 리스트
    all_labels = []     # 레이블을 담을 리스트
    max_length = 0      # 최대 길이를 저장할 변수

    print("loading the datasets...")
    # 모든 파일을 한 번만 읽어서 메모리에 저장하고, 동시에 최대 길이 계산
    for class_name, label in class_map.items():
        directory = os.path.join(data_dir, class_name)
        if not os.path.isdir(directory):
            print(f"warning: '{directory}' can't find the directory.")
            continue
        
        for file in os.listdir(directory):
            if file.endswith('.csv'):
                file_path = os.path.join(directory, file)
                data_values = pd.read_csv(file_path).values
                
                raw_data_list.append(data_values)
                all_labels.append(label)
                
                # 현재 데이터의 길이가 기존 최대 길이보다 길면 갱신
                if data_values.shape[0] > max_length:
                    max_length = data_values.shape[0]

    if not raw_data_list:
        print("error: No CSV files to process.")
        return None

    print(f"loading the datasets completed. Total {len(raw_data_list)} files read.")
    print(f"Maximum sequence length is {max_length}.")

    # 패딩 적용
    print("Padding processing started...")
    num_features = raw_data_list[0].shape[1] #채널 수
    padded_data = []

    for data in raw_data_list:
        current_length = data.shape[0]
        processed_sequence = np.zeros((max_length, num_features))
        processed_sequence[:current_length, :] = data
        padded_data.append(processed_sequence)
        
    # 3D NumPy 배열로 최종 변환
    X = np.array(padded_data)
    y = np.array(all_labels)
    print(f"\nPadding complete. X shape: {X.shape}, y shape: {y.shape}")

    # # Min Max 스케일링 적용
    # print("Applying MinMax Scaling...")
    # n_samples, n_timesteps, n_features = X.shape
    # X_reshaped = X.reshape(-1, n_features)
    
    # scaler = MinMaxScaler()
    # X_scaled_reshaped = scaler.fit_transform(X_reshaped)
    
    # X_scaled = X_scaled_reshaped.reshape(n_samples, n_timesteps, n_features)
    # print(f"MinMax 스케일링 적용 완료. X_scaled shape: {X_scaled.shape}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_split_ratio, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test

class RamanDataset(Dataset):
    def __init__(self, features, labels):
        # (N, L, F) -> (N, F, L) 형태로 변환 (L: 길이, F: 채널)
        self.features = torch.tensor(features, dtype=torch.float32).permute(0, 2, 1)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]
