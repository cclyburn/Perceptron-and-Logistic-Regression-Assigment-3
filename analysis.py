from os.path import join, dirname, abspath, exists
from os import mkdir
from perceptron import Perceptron
from logistic_regression import LogisticRegression
from utils import load_linearly_separable_small_margin_dataset, load_linearly_separable_large_margin_dataset, \
					plot_decision_boundary, accuracy_score, load_non_linear_dataset, load_log_reg_dataset, \
					load_roc_dataset
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


# directory where plots are saved do not modify
plots_directory = join(dirname(abspath(__file__)), '..', 'plots')
if not exists(plots_directory):
	mkdir(plots_directory)


def part1(max_iters=1000):

	"""
	In this problem you will explore the effect of the margin on the convergence of the 
	perceptron training algorithm. Follow the instructions below.

	- Train three perceptron models on three separate datasets that I have provided for you. 
	  Two datasets are linearly separable, one having a larger margin than the other. 
	  The third dataset is not linearly separable. 
	- Use the default value for the hyperparameter max_iters of 1000.
	- For each model, create a figure of the decision boundary overlayed on the dataset using the plot_decision_boundary 
	  function provided for you in utils.py.
	- For each model, print to the console both the accuracy achieved on the training dataset, as well as the number of iterations 
	  that was needed to converge. You may use the accuracy_score function provided for you in utils.py.
	"""

	# load datasets
	X_small_margin, y_small_margin = load_linearly_separable_small_margin_dataset()
	X_large_margin, y_large_margin = load_linearly_separable_large_margin_dataset()
	X_non_linear, y_non_linear= load_non_linear_dataset()

	# values to be printed
	small_margin_acc, large_margin_acc, non_linear_acc = 0, 0, 0
	small_margin_iters, large_margin_iters, non_linear_iters = 0, 0, 0

	# instantiate figures (placeholders; will be overwritten by plot functions)
	fig_small_margin, fig_large_margin, fig_non_linear = plt.figure(), plt.figure(), plt.figure()

	# --- Small margin dataset (inline iteration-extraction logic) ---
	percep_small = Perceptron(max_iters=max_iters)
	percep_small.train(X_small_margin, y_small_margin)
	y_pred_small = percep_small.predict(X_small_margin)
	small_margin_acc = accuracy_score(y_small_margin, y_pred_small)

	# inline: extract iterations from common attribute names
	small_margin_iters = "unknown"
	for attr in ("num_iterations", "iters", "num_epochs", "n_iters", "iterations"):
		val = getattr(percep_small, attr, None)
		if isinstance(val, (int, np.integer)):
			small_margin_iters = int(val)
			break

	fig_small_margin = plot_decision_boundary(
		X_small_margin, y_small_margin, percep_small,
		"Perceptron - Small margin (acc={:.3f}, iters={})".format(small_margin_acc, small_margin_iters)
	)

	# --- Large margin dataset ---
	percep_large = Perceptron(max_iters=max_iters)
	percep_large.train(X_large_margin, y_large_margin)
	y_pred_large = percep_large.predict(X_large_margin)
	large_margin_acc = accuracy_score(y_large_margin, y_pred_large)

	# inline: extract iterations
	large_margin_iters = "unknown"
	for attr in ("num_iterations", "iters", "num_epochs", "n_iters", "iterations"):
		val = getattr(percep_large, attr, None)
		if isinstance(val, (int, np.integer)):
			large_margin_iters = int(val)
			break

	fig_large_margin = plot_decision_boundary(
		X_large_margin, y_large_margin, percep_large,
		"Perceptron - Large margin (acc={:.3f}, iters={})".format(large_margin_acc, large_margin_iters)
	)

	# --- Non-linear dataset ---
	percep_non = Perceptron(max_iters=max_iters)
	percep_non.train(X_non_linear, y_non_linear)
	y_pred_non = percep_non.predict(X_non_linear)
	non_linear_acc = accuracy_score(y_non_linear, y_pred_non)

	# inline: extract iterations
	non_linear_iters = "unknown"
	for attr in ("num_iterations", "iters", "num_epochs", "n_iters", "iterations"):
		val = getattr(percep_non, attr, None)
		if isinstance(val, (int, np.integer)):
			non_linear_iters = int(val)
			break

	fig_non_linear = plot_decision_boundary(
		X_non_linear, y_non_linear, percep_non,
		"Perceptron - Non-linear (acc={:.3f}, iters={})".format(non_linear_acc, non_linear_iters)
	)

	# save figures and close them to free resources
	fig_small_margin.savefig(join(plots_directory, 'part1_small_margin.png'))
	plt.close(fig_small_margin)
	fig_large_margin.savefig(join(plots_directory, 'part1_large_margin.png'))
	plt.close(fig_large_margin)
	fig_non_linear.savefig(join(plots_directory, 'part1_non_linear.png'))
	plt.close(fig_non_linear)

	# print accuracy and iterations
	print(f'Part 1 - Linearly Separable Small Margin Accuracy: {np.round(small_margin_acc, 3)}')
	print(f'Part 1 - Linearly Separable Small Margin Iterations: {small_margin_iters}')
	print(f'Part 1 - Linearly Separable Large Margin Accuracy: {np.round(large_margin_acc, 3)}')
	print(f'Part 1 - Linearly Separable Large Margin Iterations: {large_margin_iters}')
	print(f'Part 1 - Non Linear Dataset Accuracy: {np.round(non_linear_acc, 3)}')
	print(f'Part 1 - Non Linear Dataset Iterations: {non_linear_iters}')


def part2(alphas=[.00001, .01, 1], max_iters=1000):

	"""
	In this problem you will explore the effects of the learning rate on the convergence of
	the logistic regression training algorithm. Follow the instructions below.

	- Train three logistic regression models, all on the provided log reg dataset. 
	  For each model use different learning rate values: .00001, .01, 1. Use the default 
	  value for the hyperparemeter max_iters of 1000.
	- For each model, create a figure for the decision boundary overlayed on the dataset 
	  using the plot_decision_boundary function provided for you in utils.py.
	- For each model, create a loss curve figure in which you will plot the training loss for each epoch. 
	  The y-axis should be the loss and the x-axis should be the epoch (iteration) number.
	- For each model, print to the console the loss on the training dataset, 
	  the number of epochs (iterations) needed to converge, and the accuracy on the training dataset.
	"""

	# load dataset
	X, y = load_log_reg_dataset()

	# values to be printed
	acc_a, acc_b, acc_c = 0, 0, 0
	n_iters_a, n_iters_b, n_iters_c = 0, 0, 0
	loss_a, loss_b, loss_c = 0, 0, 0

	# instantiate figures (placeholders)
	fig_loss_curve_a, fig_loss_curve_b, fig_loss_curve_c = plt.figure(), plt.figure(), plt.figure()
	fig_decision_boundary_a, fig_decision_boundary_b, fig_decision_boundary_c = plt.figure(), plt.figure(), plt.figure()

	# iterate through provided alphas and run experiments
	for idx, alpha in enumerate(alphas):
		clf = LogisticRegression(alpha=alpha, max_iters=max_iters)
		clf.train(X, y)

		# inline: get epoch count and loss history from common attribute names
		epochs_used = 0
		loss_history = []
		for attr in ("training_loss_per_epoch", "loss_history", "training_loss", "losses"):
			h = getattr(clf, attr, None)
			if isinstance(h, (list, tuple, np.ndarray)):
				loss_history = list(h)
				epochs_used = len(loss_history)
				break
		if epochs_used == 0:
			possible_epochs = getattr(clf, "n_iters", None) or getattr(clf, "num_epochs", None) or getattr(clf, "iters", None)
			if isinstance(possible_epochs, (int, np.integer)):
				epochs_used = int(possible_epochs)

		# if predict exists, use it; otherwise derive from predict_proba or manual sigmoid
		try:
			y_pred = clf.predict(X)
		except Exception:
			if hasattr(clf, "predict_proba"):
				y_pred = (clf.predict_proba(X) >= 0.5).astype(int)
			else:
				if hasattr(clf, "w") and hasattr(clf, "b"):
					z = np.dot(X, clf.w) + clf.b
					probs = 1 / (1 + np.exp(-z))
					y_pred = (probs >= 0.5).astype(int)
				else:
					raise RuntimeError("LogisticRegression must provide predict or predict_proba or w/b")

		acc = accuracy_score(y, y_pred)
		final_loss = loss_history[-1] if len(loss_history) > 0 else None

		# assign to the variables expected outside
		if idx == 0:
			acc_a, n_iters_a, loss_a = acc, epochs_used, final_loss
		elif idx == 1:
			acc_b, n_iters_b, loss_b = acc, epochs_used, final_loss
		else:
			acc_c, n_iters_c, loss_c = acc, epochs_used, final_loss

		# plot decision boundary
		title = f"LogReg (alpha={alpha}) — acc={acc:.3f}, epochs={epochs_used}"
		if idx == 0:
			fig_decision_boundary_a = plot_decision_boundary(X, y, clf, title)
		elif idx == 1:
			fig_decision_boundary_b = plot_decision_boundary(X, y, clf, title)
		else:
			fig_decision_boundary_c = plot_decision_boundary(X, y, clf, title)

		# create loss curve figure
		fig_loss, ax = plt.subplots()
		if len(loss_history) > 0:
			ax.plot(range(1, len(loss_history)+1), loss_history, marker='o')
		else:
			ax.text(0.5, 0.5, 'No loss history available', ha='center', va='center')
		ax.set_xlabel('Epoch')
		ax.set_ylabel('Training Loss')
		ax.set_title(f'Loss curve (alpha={alpha})')
		ax.grid(True)

		# store loss figures in the variables expected later
		if idx == 0:
			fig_loss_curve_a = fig_loss
		elif idx == 1:
			fig_loss_curve_b = fig_loss
		else:
			fig_loss_curve_c = fig_loss

	# save loss curve figures (fixed filename for alpha=1)
	fig_loss_curve_a.savefig(join(plots_directory, 'part2_loss_curve_alpha=.00001.png'))
	plt.close(fig_loss_curve_a)
	fig_loss_curve_b.savefig(join(plots_directory, 'part2_loss_curve_alpha=.01.png'))
	plt.close(fig_loss_curve_b)
	fig_loss_curve_c.savefig(join(plots_directory, 'part2_loss_curve_alpha=1.png'))
	plt.close(fig_loss_curve_c)
	
	# save decision boundary figures
	fig_decision_boundary_a.savefig(join(plots_directory, 'part2_decision_boundary_alpha=.00001.png'))
	plt.close(fig_decision_boundary_a)
	fig_decision_boundary_b.savefig(join(plots_directory, 'part2_decision_boundary_alpha=.01.png'))
	plt.close(fig_decision_boundary_b)
	fig_decision_boundary_c.savefig(join(plots_directory, 'part2_decision_boundary_alpha=1.png'))
	plt.close(fig_decision_boundary_c)

	# print results
	print(f'Part 2 - alpha=.00001 Loss: {np.round(loss_a,3) if loss_a is not None else None}')
	print(f'Part 2 - alpha=.00001 # Epochs: {n_iters_a}')
	print(f'Part 2 - alpha=.00001 Training Accuracy: {np.round(acc_a, 3)}')
	print(f'Part 2 - alpha=.01 Loss: {np.round(loss_b, 3) if loss_b is not None else None}')
	print(f'Part 2 - alpha=.01 # Epochs: {n_iters_b}')
	print(f'Part 2 - alpha=.01 Training Accuracy: {np.round(acc_b, 3)}')
	print(f'Part 2 - alpha=1 Loss: {np.round(loss_c, 3) if loss_c is not None else None}')
	print(f'Part 2 - alpha=1 # Epochs: {n_iters_c}')
	print(f'Part 2 - alpha=1 Training Accuracy: {np.round(acc_c, 3)}')


def part3(alphas=[.01,1], max_iters=1000):

	"""
	In this problem you will generate ROC curves and compute the AUC score.

	- Train two logistic regression models on the roc dataset with the following learning rates: .01, 1. 
	  Use the default value for the hyperparemeter max_iters of 1000.
	- For each model compute the true positive rate and false positive rate on the training set for 100
	  thresholds, evenly spaced between 0 and 1, inclusive.
	- For each model, create an ROC figure as a line plot with false positive rate on the x-axis
	  and true positive rate on the y-axis.
	- For each model, compute and print to the console the AUC score using a trapezoidal sum
	"""

	# load dataset
	X, y = load_roc_dataset()

	# values to be printed
	auc_small_alpha, auc_large_alpha= 0, 0

	# instantiate figures (placeholders)
	fig_roc_curve_a, fig_roc_curve_b = plt.figure(), plt.figure()

	thresholds = np.linspace(0.0, 1.0, 100)

	# first alpha = .01
	clf_a = LogisticRegression(alpha=alphas[0], max_iters=max_iters)
	clf_a.train(X, y)
	# try to obtain score/probabilities
	if hasattr(clf_a, "predict_proba"):
		scores_a = clf_a.predict_proba(X)
	else:
		if hasattr(clf_a, "sigmoid") and hasattr(clf_a, "w"):
			scores_a = clf_a.sigmoid(np.dot(X, clf_a.w) + clf_a.b)
		else:
			raise RuntimeError("LogisticRegression class must provide predict_proba or sigmoid/w,b")

	# inline: compute TPR and FPR arrays
	tprs_a = []
	fprs_a = []
	P = np.sum(y == 1)
	N = np.sum(y == 0)
	for t in thresholds:
		preds = (scores_a >= t).astype(int)
		TP = np.sum((preds == 1) & (y == 1))
		FP = np.sum((preds == 1) & (y == 0))
		TPR = TP / P if P > 0 else 0.0
		FPR = FP / N if N > 0 else 0.0
		tprs_a.append(TPR)
		fprs_a.append(FPR)
	fprs_a = np.array(fprs_a)
	tprs_a = np.array(tprs_a)
	order_a = np.argsort(fprs_a)
	auc_small_alpha = np.trapz(tprs_a[order_a], fprs_a[order_a])

	fig_roc_curve_a = plt.figure()
	ax_a = fig_roc_curve_a.add_subplot(1, 1, 1)
	ax_a.plot(fprs_a, tprs_a, marker='.')
	ax_a.plot([0, 1], [0, 1], linestyle='--', color='gray')
	ax_a.set_xlabel('False Positive Rate')
	ax_a.set_ylabel('True Positive Rate')
	ax_a.set_title(f'ROC (alpha={alphas[0]}) AUC={auc_small_alpha:.4f}')

	# second alpha = 1
	clf_b = LogisticRegression(alpha=alphas[1], max_iters=max_iters)
	clf_b.train(X, y)
	if hasattr(clf_b, "predict_proba"):
		scores_b = clf_b.predict_proba(X)
	else:
		if hasattr(clf_b, "sigmoid") and hasattr(clf_b, "w"):
			scores_b = clf_b.sigmoid(np.dot(X, clf_b.w) + clf_b.b)
		else:
			raise RuntimeError("LogisticRegression class must provide predict_proba or sigmoid/w,b")

	tprs_b = []
	fprs_b = []
	for t in thresholds:
		preds = (scores_b >= t).astype(int)
		TP = np.sum((preds == 1) & (y == 1))
		FP = np.sum((preds == 1) & (y == 0))
		TPR = TP / P if P > 0 else 0.0
		FPR = FP / N if N > 0 else 0.0
		tprs_b.append(TPR)
		fprs_b.append(FPR)
	fprs_b = np.array(fprs_b)
	tprs_b = np.array(tprs_b)
	order_b = np.argsort(fprs_b)
	auc_large_alpha = np.trapz(tprs_b[order_b], fprs_b[order_b])

	fig_roc_curve_b = plt.figure()
	ax_b = fig_roc_curve_b.add_subplot(1, 1, 1)
	ax_b.plot(fprs_b, tprs_b, marker='.')
	ax_b.plot([0, 1], [0, 1], linestyle='--', color='gray')
	ax_b.set_xlabel('False Positive Rate')
	ax_b.set_ylabel('True Positive Rate')
	ax_b.set_title(f'ROC (alpha={alphas[1]}) AUC={auc_large_alpha:.4f}')

	# save figures and close
	fig_roc_curve_a.savefig(join(plots_directory, f'part3_roc_curve_alpha=.01.png'))
	plt.close(fig_roc_curve_a)
	fig_roc_curve_b.savefig(join(plots_directory, f'part3_roc_curve_alpha=1.png'))
	plt.close(fig_roc_curve_b)

	# print results
	print(f'Part 3 - alpha=.01 AUC: {np.round(auc_small_alpha,3)}')
	print(f'Part 3 - alpha=.1 AUC: {np.round(auc_large_alpha,3)}')


if __name__ == '__main__':

	part1()
	part2()
	part3()
