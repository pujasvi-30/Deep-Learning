import numpy as np

# 32x32 input image
input_image = np.random.randint(0, 256, (32, 32))

# 3x3 kernel
kernel = np.array([
    [1, 0, -1],
    [1, 0, -1],
    [1, 0, -1]
])

# Output size
output = np.zeros((30, 30))

# Convolution
for i in range(30):
    for j in range(30):
        region = input_image[i:i+3, j:j+3]
        output[i, j] = np.sum(region * kernel)

print("Input shape:", input_image.shape)
print("Kernel shape:", kernel.shape)
print("Output shape:", output.shape)
print("Convolution output:\n", output)