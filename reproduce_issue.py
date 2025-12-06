
import numpy as np
from neuro_core.normalizacao import LayerNorm
from neuro_core.tensores import Tensor

def test_layernorm():
    print("Testing LayerNorm...")
    # Create a dummy tensor
    data = np.random.randn(2, 5)
    x = Tensor(data, requer_grad=True)
    
    # Initialize LayerNorm
    ln = LayerNorm(features=5)
    
    # Forward pass
    try:
        out = ln(x)
        print("Forward pass successful.")
        print("Output shape:", out.shape)
    except Exception as e:
        print(f"Caught exception: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_layernorm()
