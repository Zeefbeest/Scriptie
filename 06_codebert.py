import torch
print("PyTorch Version:", torch.__version__)
print("Device Count:", torch.cuda.device_count())

try:
    print("Attempting to initialize CUDA...")
    torch.zeros(1).cuda()
except Exception as e:
    print("\n--- ERROR FOUND ---")
    print(e)