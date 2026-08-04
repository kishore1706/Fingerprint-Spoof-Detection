import os
import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import transforms, models
from torch.utils.data import DataLoader

from utils.dataset import FingerprintDataset
from utils.data_loader import load_dataset

#Device Configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)

#Image Transformations

train_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])

val_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])

#Loading Dataset

X_train, y_train, X_val, y_val, X_test, y_test = load_dataset("data")

train_dataset = FingerprintDataset(
    X_train,
    y_train,
    train_transform
)

val_dataset = FingerprintDataset(
    X_val,
    y_val,
    val_transform
)

test_dataset = FingerprintDataset(
    X_test,
    y_test,
    val_transform
)


#Creating DataLoaders

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)


#Loading MobileNetV3-Small

model = models.mobilenet_v3_small(weights="DEFAULT")
model.classifier[3] = nn.Linear(
    model.classifier[3].in_features,
    2
)

model = model.to(device)

#Loss Function and Optimizer

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

#Add the Training Loop

num_epochs = 20

best_val_accuracy = 0.0

os.makedirs("models", exist_ok=True)

for epoch in range(num_epochs):

    model.train()

    train_loss = 0
    train_correct = 0
    train_total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        train_loss += loss.item()

        _, predicted = outputs.max(1)

        train_total += labels.size(0)

        train_correct += predicted.eq(labels).sum().item()

    train_accuracy = 100 * train_correct / train_total

    ###############################################
    # Validation
    ###############################################

    model.eval()

    val_loss = 0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += loss.item()

            _, predicted = outputs.max(1)

            val_total += labels.size(0)

            val_correct += predicted.eq(labels).sum().item()

    val_accuracy = 100 * val_correct / val_total

    print(f"Epoch [{epoch+1}/{num_epochs}]")
    print(f"Train Loss : {train_loss:.4f}")
    print(f"Train Acc  : {train_accuracy:.2f}%")
    print(f"Val Loss   : {val_loss:.4f}")
    print(f"Val Acc    : {val_accuracy:.2f}%")
    print("-"*50)

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        torch.save(
            model.state_dict(),
            "models/liveness_model.pth"
        )

print("Training Complete!")
print("Best Validation Accuracy:", best_val_accuracy)


#Add Final Test Evaluation

model.load_state_dict(torch.load("models/liveness_model.pth"))

model.eval()

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        _, predicted = outputs.max(1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

test_accuracy = 100 * correct / total

print("=" * 50)
print(f"Test Accuracy : {test_accuracy:.2f}%")
print("=" * 50)