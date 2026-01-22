"""
LeNet CNN implementation from scratch in NumPy.
Includes forward pass, backward pass, and SGD training.

"""

import numpy as np

# Convolutional Layer Forward Pass & Backward Pass

def conv2d_frwd(X, W, b):
    """
    X: Input data of shape (C_in, H_in, W_in)
    W: Weights of shape (C_out, C_in, H_kernel, W_kernel)
    b: Bias of shape (C_out,)
    returns:
    Y: (C_out, H_in-H_kernel+1, W_in-W_kernel+1)
    """
    C_in, H_in, W_in = X.shape
    C_out, _, H_kernel, W_kernel = W.shape

    H_out = (H_in - H_kernel) + 1
    W_out = (W_in - W_kernel) + 1

    out = np.zeros((C_out, H_out, W_out))

    for c in range(C_out):
        for i in range(H_out):
            for j in range(W_out):
                
                # Filter
                h = i + H_kernel
                w = j + W_kernel

                x_slice = X[:, i:h, j:w]

                out[c, i, j] = np.sum(x_slice * W[c]) + b[c]
    
    return out, (X, W, b)

# --------------------------------------------------

def conv2d_bkwd(dout, cache):
    """
    dout: Upstream gradients of shape (C_out, H_out, W_out)
    cache: Tuple of (X, W, b) from conv2d_frwd
    returns:
    dX: Gradient with respect to X, of shape (C_in, H_in, W_in)
    dW: Gradient with respect to W, of shape (C_out, C_in, H_kernel, W_kernel)
    db: Gradient with respect to b, of shape (C_out,)
    """
    X, W, b = cache
    C, H, W_in = X.shape
    F, _, H_kernel, W_kernel = W.shape
    _, H_out, W_out = dout.shape

    dX = np.zeros_like(X)
    dW = np.zeros_like(W)
    db = np.zeros_like(b)

    for f in range(F):
        for i in range(H_out):
            for j in range(W_out):

                h = i + H_kernel
                w = j + W_kernel

                window = X[:, i:h, j:w]

                db[f] += dout[f, i, j]
                dW[f] += window * dout[f, i, j]
                dX[:, i:h, j:w] += W[f] * dout[f, i, j]
    
    return dX, dW, db

# ==================================================

# Max Pooling Layer Forward Pass & Backward Pass

def maxpool2d_frwd(X, pool_size=2, stride=2):
    """
    X: Input data of shape (C, H, W)
    pool_size: Size of the pooling window
    stride: Stride of the pooling operation
    returns:
    out: (C, H_out, W_out)
    """

    C, H, W = X.shape

    H_out = (H - pool_size) // stride + 1
    W_out = (W - pool_size) // stride + 1

    out = np.zeros((C, H_out, W_out))

    for c in range(C):
        for i in range(H_out):
            for j in range(W_out):

                h = i*stride + pool_size
                w = j*stride + pool_size

                window = X[c, i*stride:h, j*stride:w]
                out[c, i,j] = np.max(window)

    cache = (X, pool_size, stride)
    return out, cache

# --------------------------------------------------

def maxpool2d_bkwd(dout, cache):
    """
    dout: Upstream gradients of shape (C, H_out, W_out)
    cache: Tuple of (X, pool_size, stride) from maxpool2d_frwd
    returns:
    dX: Gradient with respect to X, of shape (C, H, W)
    """
    X, pool_size, stride = cache
    C, H, W = X.shape

    _, H_out, W_out = dout.shape

    dX = np.zeros_like(X)

    for c in range(C):
        for i in range(H_out):
            for j in range(W_out):

                h = i*stride + pool_size
                w = j*stride + pool_size

                window = X[c, i*stride:h, j*stride:w]

                mask = (window == np.max(window))

                dX[c, i*stride:h, j*stride:w] += mask * dout[c, i, j]
    
    return dX
# ==================================================

# Softmax, ReLU Activations, Flattening, Cross-Entropy Loss

def relu(X):
    return np.maximum(0,X)

# --------------------------------------------------

def relu_backward(dout, cache):
    Z = cache
    dZ = dout * (Z > 0)
    return dZ

# Assumes Z is 1-D vector
def softmax(Z):
    shift_Z = Z - np.max(Z)
    exps = np.exp(shift_Z)
    return exps / np.sum(exps)

# --------------------------------------------------

def flatten_forward(P1):
    cache = P1.shape
    # Flatten (C, H, W) into (C*H*W,)
    return P1.ravel(), cache

# --------------------------------------------------

def flatten_backward(dout, cache):
    # Reshape back to original shape
    return dout.reshape(cache)

# -------------------------------------------------

def cross_entropy(pred, Y):
    return -np.sum(Y * np.log(pred + 1e-8))

# ==================================================

# CNN forwards and backwards

def cnn_frwd(X, params):
    W1, b1 = params['W1'], params['b1']
    W2, b2 = params['W2'], params['b2']
    
    Z1, conv_cache = conv2d_frwd(X, W1, b1)
    A1 = relu(Z1)

    P1, pool_cache = maxpool2d_frwd(A1)

    F, flat_cache = flatten_forward(P1)

    Z2 = W2 @ F + b2
    A2 = softmax(Z2)
    caches = {
        'conv': conv_cache,
        'relu': Z1,
        'pool': pool_cache,
        'flat': flat_cache,
        'dense_input': F
    }
    
    return A2, caches

# -------------------------------------------------

def cnn_bkwd(dA2, Y, params, caches):
    
    dZ2 = dA2 - Y
    
    F = caches['dense_input']
    W2 = params['W2']
    
    dW2 = np.outer(dZ2, F)
    db2 = dZ2.copy()
    dF = W2.T @ dZ2
    
    dP1 = dF.reshape(caches['flat'])

    dA1 = maxpool2d_bkwd(dP1, caches['pool'])

    Z1 = caches['relu']
    dZ1 = dA1 * (Z1>0)

    dX, dW1, db1 = conv2d_bkwd(dZ1, caches['conv'])

    grads = {"dW1": dW1, "db1": db1, "dW2": dW2, "db2": db2}
    return grads

# ==================================================

# SGD Optimizer

def train_sgd_online(X_train, Y_train, params, lr=0.01, epochs=5):

    history = []

    for epoch in range(epochs):
        
        total_loss = 0
        correct = 0

        for i in range(len(X_train)):

            X = X_train[i]
            Y = Y_train[i]

            A2, caches = cnn_frwd(X, params)

            loss = cross_entropy(A2, Y)
            total_loss += loss

            if np.argmax(A2) == np.argmax(Y):
                correct += 1

            grads = cnn_bkwd(A2, Y, params, caches)

            params["W1"] -= lr * grads["dW1"]
            params["b1"] -= lr * grads["db1"]
            params["W2"] -= lr * grads["dW2"]
            params["b2"] -= lr * grads["db2"]
        
        acc = correct / len(X_train)

        history.append({
            "epoch": epoch+1,
            "loss": total_loss,
            "accuracy": acc
        })

        print(f"Epoch {epoch+1} | Loss {total_loss:.4f} | Acc {acc:.4f}")

    return history
# ==================================================

# Average Pooling Layer Forward Pass & Backward Pass

def avgpool2d_frwd(X, pool_size=2, stride=2):
    """
    Docstring for avgpool2d_frwd
    
    :param X: Input data of shape (C, H, W)
    :param pool_size: Size of the pooling window
    :param stride: Stride of the pooling window
    """
    C, H, W= X.shape

    H_out = (H - pool_size) // stride + 1
    W_out = (W - pool_size) // stride + 1

    out  = np.zeros((C, H_out, W_out))

    for c in range(C):
        for i in range(H_out):
            for j in range(W_out):

                h_start = i * stride
                h_end = h_start + pool_size
                w_start = j * stride
                w_end = w_start + pool_size

                window = X[c, h_start:h_end, w_start:w_end]
                out[c, i, j] = np.mean(window)
                
    cache = (X, pool_size, stride)
    return out, cache

def avgpool2d_bkwd(dout, cache):
    """
    Docstring for avgpool2d_bkwd
    
    :param dout: Upstream gradients of shape (C, H_out, W_out)
    :param cache: Tuple of (X, pool_size, stride) from avgpool2d_frwd
    """
    X, pool_size, stride = cache
    C, H, W = X.shape

    _, H_out, W_out = dout.shape

    dX = np.zeros_like(X)

    for c in range(C):
        for i in range(H_out):
            for j in range(W_out):

                h_start = i * stride
                h_end = h_start + pool_size
                w_start = j * stride
                w_end = w_start + pool_size

                gradient = dout[c, i, j] / (pool_size * pool_size)

                dX[c, h_start:h_end, w_start:w_end] += gradient
    return dX