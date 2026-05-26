from torchvision import datasets

print("Downloading MNIST and generating processed files...")

datasets.MNIST(root="../data", train=True, download=True)
datasets.MNIST(root="../data", train=True, download=True)

print("Done! MNIST processed files created in ../data/MNIST/processed/")
