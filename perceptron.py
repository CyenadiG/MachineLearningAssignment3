#-------------------------------------------------------------------------
# AUTHOR: your name
# FILENAME: title of the source file
# SPECIFICATION: description of the program
# FOR: CS 4210- Assignment #3
# TIME SPENT: how long it took you to complete the assignment
#-----------------------------------------------------------*/

#IMPORTANT NOTE: YOU ARE ALLOWED TO USE ANY PYTHON LIBRARY TO COMPLETE THIS PROGRAM

# IMPORTANT NOTE: YOU ARE ALLOWED TO USE ANY PYTHON LIBRARY TO COMPLETE THIS PROGRAM

from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
import numpy as np
import pandas as pd
import os

print("Current Working Directory: ", os.getcwd())

# Hyperparameters
n = [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0]
r = [True, False]

# Loading training data
df = pd.read_csv('optdigits.tra', sep=',', header=None)
X_training = np.array(df.values)[:, :64]
y_training = np.array(df.values)[:, -1]

# Loading test data
df = pd.read_csv('optdigits.tes', sep=',', header=None)
X_test = np.array(df.values)[:, :64]
y_test = np.array(df.values)[:, -1]

# Track the highest accuracy achieved by each classifier
highest_perceptron_acc = 0
highest_mlp_acc = 0

# Iterate over learning rates
for lr in n:
    # Iterate over shuffle settings
    for sh in r:

        # Iterate over the two algorithms: Perceptron and MLP
        for model in ["Perceptron", "MLP"]:

            if model == "Perceptron":
                clf = Perceptron(eta0=lr, shuffle=sh, max_iter=1000)
            else:
                clf = MLPClassifier(activation='logistic', learning_rate_init=lr,
                                    hidden_layer_sizes=(25,), shuffle=sh, max_iter=1000)

            # Train the model
            clf.fit(X_training, y_training)

            # Compute accuracy manually
            correct = 0
            for x_testSample, y_testSample in zip(X_test, y_test):
                prediction = clf.predict([x_testSample])
                if prediction == y_testSample:
                    correct += 1

            accuracy = correct / len(X_test)

            # Compare and print improvements
            if model == "Perceptron":
                if accuracy > highest_perceptron_acc:
                    highest_perceptron_acc = accuracy
                    print(f"Highest Perceptron accuracy so far: {accuracy:.4f}, Parameters: learning rate={lr}, shuffle={sh}")

            else:
                if accuracy > highest_mlp_acc:
                    highest_mlp_acc = accuracy
                    print(f"Highest MLP accuracy so far: {accuracy:.4f}, Parameters: learning rate={lr}, shuffle={sh}")
