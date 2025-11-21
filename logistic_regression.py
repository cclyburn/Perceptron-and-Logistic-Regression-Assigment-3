import numpy as np

class LogisticRegression:
    """
    Object to represent a logistic regression model
    """

    def __init__(self, max_iters=1000, alpha=.05):
        """
        Constructor called when object is initialized.
        """

        ###################
        ## DO NOT MODIFY ##
        ###################

        # alpha is the learning rate
        # max_iters is the maximum number of passes that 
        # are allowed through the entire training dataset
        self.alpha = alpha
        self.max_iters = max_iters

        # parameters
        self.w = None
        self.b = None

        # stores training loss per each iteration (epoch)
        self.training_loss_per_epoch = []

    def sigmoid(self, x):
        """
        Sigmoid function
        """
        sig = 1 / (1 + np.exp(-x))
        return sig

    def log_loss(self, y, y_hat, epsilon=1e-16):
        """
        Computes log loss
        """

        # DO NOT MODIFY THIS LINE OR PLACE ANY LINES OF CODE ABOVE IT
        # clip y_hat between eps and 1-eps for numerical stability
        y_hat = np.clip(y_hat, epsilon, 1 - epsilon)

        log_loss = -np.mean(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat))
        return log_loss

    def train(self, X, y):
        """
        Trains logistic regression using stochastic gradient descent.
        """

        # initialize w, b, and training loss
        w = np.zeros(X.shape[1])
        b = 0
        training_loss = []

        # keep a backup of the best weights seen so far
        prev_loss = np.inf
        prev_w = w.copy()
        prev_b = b

        # iterate epochs
        for epoch in range(self.max_iters):
            for i in range(len(X)):
                xi = X[i]
                yi = y[i]

                # pre-activation
                z = np.dot(w, xi) + b

                # activation
                a = self.sigmoid(z)

                # gradients for log loss 
                grad_w = (a - yi) * xi
                grad_b = (a - yi)

                # update weights and bias
                w = w - self.alpha * grad_w
                b = b - self.alpha * grad_b

            # compute predictions 
            y_hat = self.sigmoid(np.dot(X, w) + b)

            # compute average epoch training loss 
            epoch_loss = self.log_loss(y, y_hat)

            # if loss increased, restore previous best params and stop (do not record this epoch)
            if epoch_loss > prev_loss:
                w = prev_w.copy()
                b = prev_b
                break

            # record the epoch loss and update previous best
            training_loss.append(epoch_loss)
            prev_loss = epoch_loss
            prev_w = w.copy()
            prev_b = b

        # store w and b 
        self.w = w
        self.b = b
        self.training_loss_per_epoch = training_loss

    def predict(self, X, threshold=.5):
        """
        Computes predictions for multiple instances using logistic regression.
        """

        # Step 1: Compute pre-activation z = w*x + b for all samples
        z = np.dot(X, self.w) + self.b

        # Step 2: Compute activation (probabilities) using sigmoid
        a = self.sigmoid(z)

        # Step 3: Initialize predictions
        y_pred = np.zeros(len(X))

        # Step 4: Loop through each example and apply the threshold
        for i in range(len(X)):
            if a[i] >= threshold:
                y_pred[i] = 1
            else:
                y_pred[i] = 0

        return y_pred

    def name(self):
        """
        Name of model
        """
        return 'Logistic Regression'
import numpy as np

class LogisticRegression:
    """
    Object to represent a logistic regression model
    """

    def __init__(self, max_iters=1000, alpha=.05):
        """
        Constructor called when object is initialized.
        """

        ###################
        ## DO NOT MODIFY ##
        ###################

        # alpha is the learning rate
        # max_iters is the maximum number of passes that 
        # are allowed through the entire training dataset
        self.alpha = alpha
        self.max_iters = max_iters

        # parameters
        self.w = None
        self.b = None

        # stores training loss per each iteration (epoch)
        self.training_loss_per_epoch = []

    def sigmoid(self, x):
        """
        Sigmoid function
        """
        sig = 1 / (1 + np.exp(-x))
        return sig

    def log_loss(self, y, y_hat, epsilon=1e-16):
        """
        Computes log loss
        """

        # DO NOT MODIFY THIS LINE OR PLACE ANY LINES OF CODE ABOVE IT
        # clip y_hat between eps and 1-eps for numerical stability
        y_hat = np.clip(y_hat, epsilon, 1 - epsilon)

        log_loss = -np.mean(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat))
        return log_loss

    def train(self, X, y):
        """
        Trains logistic regression using stochastic gradient descent.
        """

        # initialize w, b, and training loss
        w = np.zeros(X.shape[1])
        b = 0
        training_loss = []

        # keep a backup of the best weights seen so far
        prev_loss = np.inf
        prev_w = w.copy()
        prev_b = b

        # iterate epochs
        for epoch in range(self.max_iters):
            for i in range(len(X)):
                xi = X[i]
                yi = y[i]

                # pre-activation
                z = np.dot(w, xi) + b

                # activation
                a = self.sigmoid(z)

                # gradients for log loss 
                grad_w = (a - yi) * xi
                grad_b = (a - yi)

                # update weights and bias
                w = w - self.alpha * grad_w
                b = b - self.alpha * grad_b

            # compute predictions 
            y_hat = self.sigmoid(np.dot(X, w) + b)

            # compute average epoch training loss 
            epoch_loss = self.log_loss(y, y_hat)

            # if loss increased, restore previous best params and stop (do not record this epoch)
            if epoch_loss > prev_loss:
                w = prev_w.copy()
                b = prev_b
                break

            # record the epoch loss and update previous best
            training_loss.append(epoch_loss)
            prev_loss = epoch_loss
            prev_w = w.copy()
            prev_b = b

        # store w and b 
        self.w = w
        self.b = b
        self.training_loss_per_epoch = training_loss

    def predict(self, X, threshold=.5):
        """
        Computes predictions for multiple instances using logistic regression.
        """

        # Step 1: Compute pre-activation z = w*x + b for all samples
        z = np.dot(X, self.w) + self.b

        # Step 2: Compute activation (probabilities) using sigmoid
        a = self.sigmoid(z)

        # Step 3: Initialize predictions
        y_pred = np.zeros(len(X))

        # Step 4: Loop through each example and apply the threshold
        for i in range(len(X)):
            if a[i] >= threshold:
                y_pred[i] = 1
            else:
                y_pred[i] = 0

        return y_pred

    def name(self):
        """
        Name of model
        """
        return 'Logistic Regression'
