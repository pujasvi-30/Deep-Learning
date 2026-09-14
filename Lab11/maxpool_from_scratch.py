import numpy as np

# 32x32 input image
input_image = np.random.randint(0, 256, (32, 32))

pool_size = 2
stride = 2

# Output size
output = np.zeros((16, 16))

# Max pooling
for i in range(0, 32, stride):

    for j in range(0, 32, stride):
        region = input_image[i:i+pool_size, j:j+pool_size]
        output[i//stride, j//stride] = np.max(region)

print("Input shape:", input_image.shape)
print("Output shape:", output.shape)
print("MaxPool output:\n", output)