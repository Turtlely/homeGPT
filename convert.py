from safetensors.numpy import load_file
import numpy as np

weights = load_file("model/model.safetensors")
np.savez("model/gpt2_weights.npz", **weights)