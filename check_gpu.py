import torch

print("=" * 50)
print("GPU CHECK")
print("=" * 50)

print("PyTorch Version :", torch.__version__)
print("CUDA Available  :", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU Name        :", torch.cuda.get_device_name(0))
else:
    print("No GPU detected by PyTorch.")