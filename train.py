import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import os
from tqdm import tqdm

import config
from dataset import load_and_preprocess_data, RamanDataset
from model import RamanClassifier

def main():
    print(f"device in use: {config.DEVICE}")

    # 데이터 로딩
    X_train, X_test, y_train, y_test = load_and_preprocess_data(
        config.DATA_DIR, config.CLASS_LABELS, config.TEST_SPLIT_RATIO, config.RANDOM_SEED
    )
    
    # Dataset 및 DataLoader 생성
    train_dataset = RamanDataset(X_train, y_train)
    test_dataset = RamanDataset(X_test, y_test)
    
    train_loader = DataLoader(
        train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=config.NUM_WORKERS
    )
    test_loader = DataLoader(
        test_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=config.NUM_WORKERS
    )
    
    num_features = X_train.shape[2]
    input_length = X_train.shape[1]
    model = RamanClassifier(num_features=num_features, num_classes=len(config.CLASS_LABELS)).to(config.DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    print("\n모델 구조:")
    print(model)
    print("\n모델 학습 시작...")
    
    print(f"Total number of training samples: {len(train_loader.dataset)}")
    print(f"Total number of test samples: {len(test_loader.dataset)}")
    # 학습 루프
    for epoch in range(config.NUM_EPOCHS):
        model.train()
        running_loss = 0.0
        
        for inputs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.NUM_EPOCHS}"):
            inputs, labels = inputs.to(config.DEVICE), labels.to(config.DEVICE)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            
        epoch_loss = running_loss / len(train_loader.dataset)
        
        # 평가
        model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(config.DEVICE), labels.to(config.DEVICE)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        accuracy = 100 * correct / total
        print(f'Epoch [{epoch+1}/{config.NUM_EPOCHS}], Loss: {epoch_loss:.4f}, Accuracy: {accuracy:.2f}%')
        
        #저장
        if accuracy > config.BEST_ACCURACY:
            torch.save(model.state_dict(), config.MODEL_SAVE_PATH)
            print(f"Best model saved with accuracy: {accuracy:.2f}%")

if __name__ == '__main__':
    main()