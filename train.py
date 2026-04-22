import torch
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from model import PrunableNet
from utils import sparsity_loss, calculate_sparsity, test, plot_gates


def main(lambda_sparse=0.0001, epochs=20):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 🔥 NORMALIZATION ADDED
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5),
                             (0.5, 0.5, 0.5))
    ])

    trainset = datasets.CIFAR10(root='./data', train=True, download=False, transform=transform)
    testset = datasets.CIFAR10(root='./data', train=False, download=False, transform=transform)

    trainloader = DataLoader(trainset, batch_size=32, shuffle=True, num_workers=0)
    testloader = DataLoader(testset, batch_size=32, num_workers=0)

    model = PrunableNet().to(device)

    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for inputs, labels in trainloader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()

            outputs = model(inputs)
            ce_loss = F.cross_entropy(outputs, labels)

            sp_loss = sparsity_loss(model)

            loss = ce_loss + lambda_sparse * sp_loss

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

    acc = test(model, testloader, device)
    sparsity = calculate_sparsity(model)

    print(f"\n✅ Test Accuracy: {acc:.2f}%")
    print(f"✅ Sparsity Level: {sparsity:.2f}%\n")

    plot_gates(model)


if __name__ == "__main__":
    main(lambda_sparse=0.0001)