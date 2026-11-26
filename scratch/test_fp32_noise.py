import numpy as np

# Demonstrate float32 vs float64 numerical finite difference error
eps = 1e-6
x = 1.23456789

# In float32:
x32 = np.float32(x)
p32 = np.float32(x32 + eps)
m32 = np.float32(x32 - eps)
fd32 = (np.tanh(p32) - np.tanh(m32)) / (2.0 * eps)

# In float64:
x64 = np.float64(x)
p64 = np.float64(x64 + eps)
m64 = np.float64(x64 - eps)
fd64 = (np.tanh(p64) - np.tanh(m64)) / (2.0 * eps)

exact = 1.0 - np.tanh(x)**2
print(f"Exact derivative:     {exact:.10f}")
print(f"Float64 finite diff:  {fd64:.10f} (error: {abs(fd64 - exact):.2e})")
print(f"Float32 finite diff:  {fd32:.10f} (error: {abs(fd32 - exact):.2e})")
