#import time
import hplinalg as hp

#N = 10_000_000
#a = hp.NDArray(N)
#b = hp.NDArray(N)

#t0 = time.time()
#c = a + b
#print("SIMD add:", time.time() - t0)

#t1 = time.time()
#a1 = [0]*N
#b1 = [1]*N
#c1 = a1+b1

#print("Python list add:", time.time() - t1)

#a = hp.NDArray((10,2))
#for i in range(10):
#	for j in range(2):
#		a[i,j] = 1
#print((a + 2).sum())

a = hp.NDArray((5,))
b = hp.NDArray((5,))
for i in range(5):
    a[i] = i
    b[i] = 2*i

print(hp.dot(a, b))

A = hp.NDArray((3, 4))
x = hp.NDArray((4,))

k = 0
for i in range(3):
    for j in range(4):
        A[i, j] = k
        k += 1

for j in range(4):
    x[j] = 1

y = hp.matvec(A, x)
print([y[i] for i in range(3)]) 
print(type(y))


#60.0
#[6.0, 22.0, 38.0]
#<class 'hplinalg.NDArray'>
