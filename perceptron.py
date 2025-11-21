import numpy as np

class Perceptron:
    """
    Object to represent a perceptron model
    """

    def __init__(self, max_iters=1000):
        """
        Constructor called when object is initialized.
        """

        ###################
        ## DO NOT MODIFY ##
        ###################

        # max_iters is the maximum number of passes that 
        # are allowed through the entire training dataset
        self.max_iters = max_iters

        # parameters
        self.w = None
        self.b = None

        # stores number of iterations training took to converge
        self.num_iterations = None

    def train(self, X, y):
        """
        Trains perceptron model.

        Args:
            X (np array): n x d array of training data
            y (np array): array of training labels
        """

        # 1) initialize w and b
        w = np.zeros(X.shape[1])
        b = 0
        num_iterations = 0

        # 2) iterate up to max_iters
        for it in range(self.max_iters):
            num_iterations += 1
            errors = 0

            # iterate through each training sample
            for xi, yi in zip(X, y):
                z = np.dot(w, xi) + b
                # if misclassified, update
                if yi * z <= 0:
                    w = w + yi * xi
                    b = b + yi
                    errors += 1

            # if no errors, break early
            if errors == 0:
                break

        # 5) store results
        self.w = w
        self.b = b
        self.num_iterations = num_iterations

    def predict(self, X):
        """
        Computes predictions for multiple instances using perceptron.
        """

        # compute pre-activation
        z = np.dot(X, self.w) + self.b

        # initialize predictions
        y_pred = np.zeros(len(X))
        y_pred[z >= 0] = 1
        y_pred[z < 0] = -1

        return y_pred

    def name(self):
        """Name of model"""
        return 'Perceptron'
