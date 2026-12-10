import numpy as np
from sklearn import model_selection
from sklearn import metrics

from fully_connected_nn import FullyConnectedNN
from helpers import *
from generate_datasets import *

def experiment1(X, y, hidden_size = 3, learning_rate = 0.1, iterations = 10000):
    # Split the dataset, training(70%)-testing(30%)
    X_train, X_test, y_train, y_test = model_selection.train_test_split(
        X, y, train_size=0.7)

    # Initialize the nn with the parameters
    model = FullyConnectedNN(
        input_size=X.shape[1],
        output_size=1,
        hidden_size=hidden_size,
        learning_rate=learning_rate
    )

    # Train the model
    model.fit(X_train, y_train, iterations=iterations, batch_size=None, show_step=1000)

    # Test the model with the testing data
    yhat_test = model.predict(X_test)

    # Compute the accuracy of the model
    acc = metrics.accuracy_score(y_test, yhat_test)
    print(f"Test Set Accuracy: {acc:.4f}\n")

    # Visualize model's decisions
    plot_decision_boundary(model.predict, X, y)

if __name__ == "__main__":
    # First problem with linearly separable data
    C1 = np.array([[0, 8],
                   [0, 8]])
    X1, y1 = generate_binary_problem(centers=C1, N=1000)
    experiment1(X1, y1)

    # Second problem with overlapping classes
    C2 = np.array([[0, 2],
                   [0, 2]])
    X2, y2 = generate_binary_problem(centers=C2, N=1000)
    experiment1(X2, y2)

    # Third problem with Flower_Dataset and non-linearly separable
    X3, y3 = generate_flower_problem()
    experiment1(X3.T, y3)