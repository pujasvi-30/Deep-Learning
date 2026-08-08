import numpy as np
import matplotlib.pyplot as plt

z=np.linspace(-10,10,100)
sig_deriv=z*(1-z)
tanh=(2/(1+(2.718**(-2*z))))-1
tanh_deriv=(1-tanh**2)
relu_deriv=np.where(z>0,1,0)
leaky_relu_deriv=[]
alpha=0.01
for i in range(z.shape[0]):
    if z[i]>0:
        leaky_relu_deriv.append(1)
    else:
        leaky_relu_deriv.append(alpha)

plt.subplot(2,2,1)
plt.plot(z,sig_deriv)
plt.title("derivative of sigma function")
plt.xlabel('z')
plt.ylabel('sig_deriv')

plt.subplot(2,2,2)
plt.plot(z,tanh_deriv)
plt.title("derivative of tanh function")
plt.xlabel('z')
plt.ylabel('tanh_deriv')

plt.subplot(2,2,3)
plt.plot(z,relu_deriv)
plt.title("derivative of relu function")
plt.xlabel('z')
plt.ylabel('relu_deriv')

plt.subplot(2,2,4)
plt.plot(z,leaky_relu_deriv)
plt.title("derivative of leaky_relu function")
plt.xlabel('z')
plt.ylabel('leaky_relu_deriv')

plt.show()


