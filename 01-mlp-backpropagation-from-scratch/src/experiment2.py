import numpy as np
import time
from sklearn import model_selection
from sklearn import metrics
from sklearn import datasets
from sklearn import preprocessing

from fully_connected_nn import FullyConnectedNN

def experiment2():
    # Load Dataset for breast_cancer
    d = datasets.load_breast_cancer()
    X = d.data
    y = d.target

    start_time = time.time() # Start the timer

    accuracies = np.array([])
    for i in range(20):
        # Split the dataset, training(70%)-testing(30%)
        X_train, X_test, y_train, y_test = model_selection.train_test_split(
            X, y, train_size = 0.7, random_state = i) # Add random_state for different splits

        scaler = preprocessing.MinMaxScaler() # Compress data into [0,1]
        X_train_s = scaler.fit_transform(X_train) # Min/Max and scale
        X_test_s = scaler.transform(X_test) # Scale only to avoid data leakage

        # Initialize the nn with the parameters
        model = FullyConnectedNN(
            input_size=X_train_s.shape[1],
            output_size=1,
            hidden_size=10,
            learning_rate=0.01,
        )

        # Train the model
        model.fit(X_train_s, y_train, iterations=10000, batch_size=64, show_step=1000)

        # Test the model with the testing data
        yhat_test = model.predict(X_test_s)

        # Compute and store the accuracy of the model
        acc = metrics.accuracy_score(y_test, yhat_test)
        accuracies = np.append(accuracies, acc)
        print(f"Iteration {i+1}/20 || Accuracy: {acc:.4f}\n")

    end_time = time.time() # Stop the timer
    total_time = end_time - start_time # Calculate total time

    # Store and compute final metrics
    accuracies = np.array(accuracies)
    print(f"\nMean Accuracy: {np.mean(accuracies):.4f}")
    print(f"Standard Deviation: {np.std(accuracies):.4f}")
    print(f"Total Time: {total_time:.4f}")

if __name__ == "__main__":
    experiment2()