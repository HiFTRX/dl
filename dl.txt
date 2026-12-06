1. Explore TensorFlow and Keras

import tensorflow as tf
from tensorflow import keras
print(tf.__version__, keras.__version__)
x = tf.constant([[1., 2], [3, 4]])
print(x @ x, tf.reduce_sum(x), tf.reduce_mean(x))
m = keras.Sequential([keras.Input((4,)), keras.layers.Dense(8, activation='relu'), keras.layers.Dense(1)])
m.compile('adam', 'mse'); m.summary()

________________________________________________________________________________________________________________________

2. MLP that simulates an XOR gate

import numpy as np
from tensorflow import keras
X = np.array([[0,0],[0,1],[1,0],[1,1]]); y = np.array([0,1,1,0])
m = keras.Sequential([keras.Input((2,)), keras.layers.Dense(4, activation='tanh'), keras.layers.Dense(1, activation='sigmoid')])
m.compile(keras.optimizers.Adam(0.1), 'binary_crossentropy')
m.fit(X, y, epochs=200, verbose=0)
print(m.predict(X).round())

________________________________________________________________________________________________________________________

3. Backpropagation for a deep network with two hidden layers

import numpy as np
np.random.seed(0)
X = np.array([[0,0],[0,1],[1,0],[1,1]]); y = np.array([[0],[1],[1],[0]])
s = lambda z: 1/(1+np.exp(-z))
W = [np.random.randn(a,b) for a,b in [(2,4),(4,4),(4,1)]]; b = [np.zeros(n) for n in (4,4,1)]
for _ in range(10000):
    a = [X]
    for w,c in zip(W,b): a.append(s(a[-1]@w + c))          # forward pass
    d = (a[-1]-y) * a[-1]*(1-a[-1])                        # output error
    for i in (2,1,0):                                      # backward pass
        g, gb = a[i].T@d, d.sum(0)
        d = d@W[i].T * a[i]*(1-a[i])
        W[i] -= 0.5*g; b[i] -= 0.5*gb
print(a[-1].round(3))

________________________________________________________________________________________________________________________

4. AND dataset: single-layer network trained with SGD (weights update after each sample)

import numpy as np
X = np.array([[0,0],[0,1],[1,0],[1,1]]); y = np.array([0,0,0,1])
s = lambda z: 1/(1+np.exp(-z)); w = np.zeros(2); b = 0
for _ in range(1000):
    for x,t in zip(X,y):
        o = s(x@w + b); w += 0.5*(t-o)*x; b += 0.5*(t-o)
print(s(X@w + b).round())

________________________________________________________________________________________________________________________

5. AND dataset: single-layer network trained in batch mode (weights update once per epoch, using all samples)

import numpy as np
X = np.array([[0,0],[0,1],[1,0],[1,1]]); y = np.array([0,0,0,1])
s = lambda z: 1/(1+np.exp(-z)); w = np.zeros(2); b = 0
for _ in range(1000):
    e = y - s(X@w + b); w += 0.5*X.T@e; b += 0.5*e.sum()
print(s(X@w + b).round())
