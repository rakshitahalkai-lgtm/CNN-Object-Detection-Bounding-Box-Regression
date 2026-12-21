import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from dataset import ShapesDataset
from model import CNNObjectDetector

def main():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = ShapesDataset()
    train_size = int(0.85 * len(dataset))
    val_size = len(dataset) - train_size
    train_set, val_set = random_split(dataset, [train_size, val_size])
    train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=32)

    model = CNNObjectDetector(num_classes=3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    class_loss_fn = nn.CrossEntropyLoss()
    box_loss_fn = nn.SmoothL1Loss()
    epochs = 12

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for images, labels, boxes in train_loader:
            images, labels, boxes = images.to(device), labels.to(device), boxes.to(device)
            optimizer.zero_grad()
            logits, predicted_boxes = model(images)
            loss = class_loss_fn(logits, labels) + 5.0 * box_loss_fn(predicted_boxes, boxes)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        correct, count, val_box_loss = 0, 0, 0.0
        with torch.no_grad():
            for images, labels, boxes in val_loader:
                images, labels, boxes = images.to(device), labels.to(device), boxes.to(device)
                logits, predicted_boxes = model(images)
                correct += (logits.argmax(1) == labels).sum().item()
                count += labels.size(0)
                val_box_loss += box_loss_fn(predicted_boxes, boxes).item()
        print(
            f"Epoch {epoch+1:02d}/{epochs} | train loss {total_loss/len(train_loader):.4f} "
            f"| validation accuracy {100*correct/count:.1f}% "
            f"| validation box loss {val_box_loss/len(val_loader):.4f}"
        )

    torch.save({"model_state_dict": model.cpu().state_dict()}, "model.pth")
    print("Training complete. Saved model.pth")

if __name__ == "__main__":
    main()
