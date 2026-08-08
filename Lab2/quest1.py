import numpy as np
np.random.seed(1)

X=[[0.3],[-1.2]]
w1=[[0.1,-1.1],[-0.1,0.4],[0.2,1.1]]
# X=np.random.rand(4,1)
# w=np.random.rand(1,4)
b1=[[1],[2],[3]]

def relu(X,w,bias):
    z=np.matmul(w,X)+bias
    return z

def res(z):
    a=np.maximum(0,z)
    return a

z1=relu(X,w1,b1)
a1=res(z1)
print("z1:",z1)
print("a1:",a1)


w2=[[0.2,0.1,-0.2],[0.3,0.1,-0.1]]
b2=[[4],[5]]
z2=relu(a1,w2,b2)
a2=res(z2)
print("z2:",z2)
print("a2:",a2)

w3=[[0.3,-0.3]]
b3=[[6]]
z3=relu(a2,w3,b3)
a3=res(z3)
print("z3:",z3)
print("a3:",a3)
print("final loss value",a3)



