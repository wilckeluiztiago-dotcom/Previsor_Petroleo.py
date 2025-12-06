
import sys
import numpy as np
sys.path.append('/home/luiztiagowilcke188/Área de trabalho/Projetos/PrevisorPetroleo')

from neuro_core.tensores import Tensor

def test_matmul_4d():
    print("Testing Matmul with 4D tensors...")
    # Simulate shapes from Attention: (B, H, T, Dk)
    B, H, T, Dk = 2, 4, 10, 16
    
    # A: (B, H, T, Dk)
    # B: (B, H, Dk, T) (Transposed K)
    
    data_a = np.random.randn(B, H, T, Dk)
    data_b = np.random.randn(B, H, Dk, T)
    
    A = Tensor(data_a, requer_grad=True)
    B_tensor = Tensor(data_b, requer_grad=True)
    
    # C = A @ B -> (B, H, T, T)
    C = A.matmul(B_tensor)
    print(f"Forward output shape: {C.shape}")
    
    # Backward
    # This should trigger the error if .T is used on 4D tensor B
    try:
        C.backward()
        print("Backward pass successful.")
    except ValueError as e:
        print(f"Caught expected ValueError: {e}")
    except Exception as e:
        print(f"Caught unexpected error: {e}")

if __name__ == "__main__":
    test_matmul_4d()
