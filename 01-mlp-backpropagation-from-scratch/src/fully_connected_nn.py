import numpy as np

# Matrix Shape
# X -> (N, input_size) || y -> (N, 1)
# W1 -> (hidden_size, input_size) || W2 -> (output_size, hidden_size)
# b1 -> (hidden_size, 1) || b2 -> (output_size, 1)
# Z1 and A1 -> (hidden_size, N)
# Z2 and A2 -> (output_size, N)

class FullyConnectedNN:
    def __init__(self, input_size, hidden_size, output_size, learning_rate = 1e-2):
        # Initialize parameters
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.learning_rate = learning_rate

        self.W1 = None
        self.W2 = None
        self.b1 = None
        self.b2 = None

        self.Z1 = None
        self.Z2 = None
        self.A1 = None
        self.A2 = None

        self.N = None

        # Dictionary for the gradients
        self.gradients = {
            'dW1': None, 'dW2': None, 'db1': None, 'db2': None
        }

    # Initialize weights and biases (σ=0.1)
    def init_parameters(self):
        self.W1 = np.random.randn(self.hidden_size, self.input_size) * 0.1
        self.W2 = np.random.randn(self.output_size, self.hidden_size) * 0.1
        self.b1 = np.random.randn(self.hidden_size, 1) * 0.1
        self.b2 = np.random.randn(self.output_size, 1) * 0.1

    # Forward Pass
    def forward(self, X):
        self.Z1 = np.dot(self.W1, X.T) + self.b1
        self.A1 = np.maximum(0, self.Z1) # ReLU activation
        self.Z2 = np.dot(self.W2, self.A1) + self.b2
        self.A2 = 1 / (1 + np.exp(-self.Z2)) # Sigmoid activation

        return self.A2

    # Binary predictions based on 0.5 threshold
    def predict(self, X):
        prediction = self.forward(X)

        return (prediction > 0.5).astype(int).flatten()

    # Calculation of BCE
    def loss(self, X, y):
        p = self.forward(X)
        y_reshaped = y.reshape(1, -1)
        p = p + 1e-15 # Add 1e-15 to void error { log(0) }
        return -np.mean(y_reshaped * np.log(p) + (1 - y_reshaped) * np.log(1 - p))

    # Gradient calculation of wights and biases
    def backward(self, X, y):
        dZ2 = self.A2 - y.reshape(1, -1)
        self.gradients['dW2'] = (1/X.shape[0]) * np.dot(dZ2, self.A1.T)
        self.gradients['db2'] = (1/X.shape[0]) * np.sum(dZ2, axis=1, keepdims=True)
        d_relu = np.where(self.Z1 > 0, 1, 0) # ReLU derivative
        dZ1 = np.dot(self.W2.T, dZ2) * d_relu
        self.gradients['dW1'] = (1/X.shape[0]) * np.dot(dZ1, X)
        self.gradients['db1'] = (1/X.shape[0]) * np.sum(dZ1, axis=1, keepdims=True)

    # Update parameters with Gradient Descent
    def step(self):
        self.W1 -= self.learning_rate * self.gradients['dW1']
        self.W2 -= self.learning_rate * self.gradients['dW2']
        self.b1 -= self.learning_rate * self.gradients['db1']
        self.b2 -= self.learning_rate * self.gradients['db2']

    def fit(self, X, y, iterations = 10000, batch_size = None, show_step = 1000):
        self.N = X.shape[0] # Number of training data
        self.init_parameters() #Initialize weights and biases

        # Create and randomize the Dataset order
        idx = np.arange(self.N)
        np.random.shuffle(idx)
        Xs = X[idx, :]
        ys = y[idx]

        # Check for batches (if no batch, use the full Dataset)
        if batch_size is None:
            batch_size = self.N
        idx = 0
        for i in range(iterations):
            # Extract the current batch
            Xb = Xs[idx:min(idx + batch_size, self.N), :]
            yb = ys[idx:min(idx + batch_size, self.N)]
            idx += batch_size

            # Start over if the batch is finished
            if idx >= self.N:
                idx = 0

            self.forward(Xb) # Forward Pass
            self.backward(Xb, yb) # Backpropagation
            self.step() # Update weights and biases

            # Print the loss during the training
            if i % show_step == 0:
                loss = self.loss(Xs, ys)
                print("Iteration %d, Loss: %f" % (i, loss))