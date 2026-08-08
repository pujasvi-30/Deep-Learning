import numpy as np
import matplotlib.pyplot as plt

z=np.linspace(-10,10,100)
sig= 1/(1+(2.718**(-z)))
tanh= (2/(1+(2.718**(-2*z))))-1
Relu=np.maximum(0,z)
alpha=0.01
lr=[]
for i in range(z.shape[0]):
    if z[i]>0:
        leak_relu=Relu[i]
        lr.append(leak_relu)
    else:
        leak_relu=alpha*z[i]
        lr.append(leak_relu)
lr=np.array(lr)
exp_z=np.exp(z)
exp_sum=np.sum(exp_z)
softmax=exp_z/exp_sum


plt.subplot(2,2,1)
plt.plot(z,sig)
plt.title("sigmoid function")
plt.xlabel('z')
plt.ylabel('sig')
#Range:between 0 and 1
#non 0 centered output
#function exhibits a steep gradient when the input values become too small or big
#tanh is a shifted version of sigmoid function so that it centers around 0

plt.subplot(2,2,2)
plt.plot(z,tanh)
plt.title('tanh function')
plt.xlabel('z')
plt.ylabel('tanh')
#Range: (-1,1)
#0 centered function output
#function exhibits steep gradient when input values become too small or big

plt.subplot(2,2,3)
plt.plot(z,Relu)
plt.title('ReLu function')
plt.xlabel('z')
plt.ylabel('Relu')
#Range: (0,infinity)
#non 0 centered function


plt.subplot(2,2,4)
plt.plot(z,lr)
plt.title('leaky ReLU function')
plt.xlabel('z')
plt.ylabel('Leak ReLU')
plt.show()
#Range: (-infinity, +infinity)
#0 centered function output


plt.plot(z,softmax)
plt.title('softmax function')
plt.xlabel('z')
plt.ylabel('softmax')
#Range: (0,1)
#non 0 centered function output

plt.show()
