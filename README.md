# Neural Networks Online

A four-week course on artificial neural networks, from the single neuron to transformers, with Python and Keras 3. Each week combines lecture notebooks, a hands-on lab, an assignment and the matching chapters of a companion manual.

The course has two layers:

- **Applied:** multilayer perceptrons for classification and regression, hyperparameter optimization, convolutional networks, recurrent networks, transformers, SAITS for time-series imputation, autoencoders, GANs and transfer learning.
- **How networks actually work:** what a ReLU network computes (folds and flat regions), why the smallest network that can represent a solution is usually the hardest to train, why depth needs residual connections, and how data leakage produces results that do not hold. The star-shaped region lab is the common thread.

Solved versions of the star and leakage labs are on the course site (Solution column in the Labs table). The Colab labs include a reference solution in the notebook itself.

This is the English edition of [rna-online](https://github.com/marsgr6/rna-online) (Spanish), revised and extended.

## Instructor

[Mario González](https://sitios.udla.edu.ec/direccion-investigacion-vinculacion/grupos-de-investigacion/si2lab/) · [Google Scholar](https://scholar.google.co.uk/citations?user=cmuZCwsAAAAJ&hl=en)

## How to work

- Read any notebook as a web page on the [course site](https://marsgr6.github.io/neural-nets-online/) (the HTML links below), open it in **Google Colab** (each notebook loads its data from this repository), or clone the repository and run it locally.
- Code targets Python 3.12, Keras 3 (TensorFlow backend) and scikit-learn ≥ 1.5. PyPOTS (PyTorch) is used for SAITS.
- Deep learning libraries change quickly. If a cell fails on a newer version, read the error message first; an AI assistant (e.g. Gemini in Colab) can help adapt the code.

## Contents

| Week | Lecture (HTML) | Notebook | Topics |
| :---: | --- | --- | --- |
| 1 | [01 · From neurons to the MLP](https://marsgr6.github.io/neural-nets-online/html/week1/01_from_neurons_to_mlp.html) | [.ipynb](week1/01_from_neurons_to_mlp.ipynb) · [Colab](https://colab.research.google.com/github/marsgr6/neural-nets-online/blob/main/week1/01_from_neurons_to_mlp.ipynb) | McCulloch-Pitts neuron, activation functions, linear regression as a network, gradient descent, data scaling |
| | [02 · What a network computes](https://marsgr6.github.io/neural-nets-online/html/week1/02_what_a_network_computes.html) | [.ipynb](week1/02_what_a_network_computes.ipynb) · [Colab](https://colab.research.google.com/github/marsgr6/neural-nets-online/blob/main/week1/02_what_a_network_computes.ipynb) | Two linear layers are one; a ReLU unit is a fold; XOR with two folds; flat regions; the width-1 trap |
| 2 | [03 · How networks learn](https://marsgr6.github.io/neural-nets-online/html/week2/03_how_networks_learn.html) | [.ipynb](week2/03_how_networks_learn.ipynb) · [Colab](https://colab.research.google.com/github/marsgr6/neural-nets-online/blob/main/week2/03_how_networks_learn.ipynb) | Backpropagation, loss functions by task, optimizers, learning rate, initialization, variability across seeds |
| | [04 · Validation and hyperparameter optimization](https://marsgr6.github.io/neural-nets-online/html/week2/04_mlp_validation_and_hpo.html) | [.ipynb](week2/04_mlp_validation_and_hpo.ipynb) · [Colab](https://colab.research.google.com/github/marsgr6/neural-nets-online/blob/main/week2/04_mlp_validation_and_hpo.ipynb) | Cross-validation, grid and random search, nested CV, feature importance, bounded regression |
| 3 | [05 · Deep networks](https://marsgr6.github.io/neural-nets-online/html/week3/05_deep_networks.html) | [.ipynb](week3/05_deep_networks.ipynb) · [Colab](https://colab.research.google.com/github/marsgr6/neural-nets-online/blob/main/week3/05_deep_networks.ipynb) | Width vs. depth, vanishing gradients, dead ReLUs, residual connections, normalization, regularization, deep MLP on MNIST |
| | [06 · CNNs and object detection](https://marsgr6.github.io/neural-nets-online/html/week3/06_cnn_and_object_detection.html) | [.ipynb](week3/06_cnn_and_object_detection.ipynb) · [Colab](https://colab.research.google.com/github/marsgr6/neural-nets-online/blob/main/week3/06_cnn_and_object_detection.ipynb) | Convolution, pooling, CNN classification, filters and activation maps, YOLO detection and tracking |
| 4 | [07 · Recurrent networks for time series](https://marsgr6.github.io/neural-nets-online/html/week4/07_recurrent_networks_time_series.html) | [.ipynb](week4/07_recurrent_networks_time_series.ipynb) · [Colab](https://colab.research.google.com/github/marsgr6/neural-nets-online/blob/main/week4/07_recurrent_networks_time_series.ipynb) | RNN and LSTM; univariate, multivariate and multi-step forecasting |
| | [08 · Text with LSTMs and transformers](https://marsgr6.github.io/neural-nets-online/html/week4/08_text_lstm_transformers.html) | [.ipynb](week4/08_text_lstm_transformers.ipynb) · [Colab](https://colab.research.google.com/github/marsgr6/neural-nets-online/blob/main/week4/08_text_lstm_transformers.ipynb) | Text preprocessing, LSTM classifier, attention and transformer encoder |
| | [09 · Autoencoders, GANs and transfer learning](https://marsgr6.github.io/neural-nets-online/html/week4/09_autoencoders_gans_transfer.html) | [.ipynb](week4/09_autoencoders_gans_transfer.ipynb) · [Colab](https://colab.research.google.com/github/marsgr6/neural-nets-online/blob/main/week4/09_autoencoders_gans_transfer.ipynb) | Anomaly detection, GANs for data augmentation, fine-tuning pretrained models |
| | [10 · SAITS and transformers for time series](https://marsgr6.github.io/neural-nets-online/html/week4/10_saits_transformers_time_series.html) | [.ipynb](week4/10_saits_transformers_time_series.ipynb) · [Colab](https://colab.research.google.com/github/marsgr6/neural-nets-online/blob/main/week4/10_saits_transformers_time_series.ipynb) | Missing-value imputation with SAITS, MLP with lags, transformers for forecasting |

## Labs

| Week | Lab (HTML) | Notebook | Solution | Topics |
| :---: | --- | --- | --- | --- |
| 2–3 | [The star: what is a network really doing?](https://marsgr6.github.io/neural-nets-online/html/labs/star_origami_lab.html) | [.ipynb](labs/star_origami_lab.ipynb) · [Colab](https://colab.research.google.com/github/marsgr6/neural-nets-online/blob/main/labs/star_origami_lab.ipynb) | [See solution](https://marsgr6.github.io/neural-nets-online/html/solutions/star_origami_lab_solutions.html) | Shallow vs. deep networks, representation vs. optimization, residual connections. Week 2: Parts 1, 2, 5, 6. Week 3: Parts 3, 4 |
| 2 | [Data leakage](https://marsgr6.github.io/neural-nets-online/html/labs/leakage_lab.html) | [.ipynb](labs/leakage_lab.ipynb) · [Colab](https://colab.research.google.com/github/marsgr6/neural-nets-online/blob/main/labs/leakage_lab.ipynb) | [See solution](https://marsgr6.github.io/neural-nets-online/html/solutions/leakage_lab_solutions.html) | Target leakage, preprocessing before the split, temporal leakage |
| 1 | [Classification and regression (Colab)](https://marsgr6.github.io/neural-nets-online/html/labs/colab_week1_classification_regression.html) | [.ipynb](labs/colab_week1_classification_regression.ipynb) · [Colab](https://colab.research.google.com/github/marsgr6/neural-nets-online/blob/main/labs/colab_week1_classification_regression.ipynb) | In the notebook | Wine and Diabetes datasets |
| 2 | [Hyperparameter optimization (Colab)](https://marsgr6.github.io/neural-nets-online/html/labs/colab_week2_hpo.html) | [.ipynb](labs/colab_week2_hpo.ipynb) · [Colab](https://colab.research.google.com/github/marsgr6/neural-nets-online/blob/main/labs/colab_week2_hpo.ipynb) | In the notebook | Cross-validation and grid search for MLPs |
| 3 | [CNN on Fashion-MNIST (Colab)](https://marsgr6.github.io/neural-nets-online/html/labs/colab_week3_cnn_fashion_mnist.html) | [.ipynb](labs/colab_week3_cnn_fashion_mnist.ipynb) · [Colab](https://colab.research.google.com/github/marsgr6/neural-nets-online/blob/main/labs/colab_week3_cnn_fashion_mnist.ipynb) | In the notebook | Image classification |
| 4 | [LSTM for time series (Colab)](https://marsgr6.github.io/neural-nets-online/html/labs/colab_week4_lstm.html) | [.ipynb](labs/colab_week4_lstm.ipynb) · [Colab](https://colab.research.google.com/github/marsgr6/neural-nets-online/blob/main/labs/colab_week4_lstm.ipynb) | In the notebook | Forecasting web visits |
| 4 | [SAITS and transformers (Colab)](https://marsgr6.github.io/neural-nets-online/html/labs/colab_week4_saits_transformers.html) | [.ipynb](labs/colab_week4_saits_transformers.ipynb) · [Colab](https://colab.research.google.com/github/marsgr6/neural-nets-online/blob/main/labs/colab_week4_saits_transformers.ipynb) | In the notebook | Imputation and forecasting |

Reference: [Neural network debugging cheat sheet](https://marsgr6.github.io/neural-nets-online/html/labs/nn_debugging_cheatsheet.html) ([Markdown](labs/nn_debugging_cheatsheet.md)).

## Assignments

| Week | Assignment (HTML) | Notebook | Topics |
| :---: | --- | --- | --- |
| 1 | [Assignment 1](https://marsgr6.github.io/neural-nets-online/html/assignments/assignment_1.html) | [.ipynb](assignments/assignment_1.ipynb) · [Colab](https://colab.research.google.com/github/marsgr6/neural-nets-online/blob/main/assignments/assignment_1.ipynb) | Binary classification with an MLP (Breast Cancer) |
| 2 | [Assignment 2](https://marsgr6.github.io/neural-nets-online/html/assignments/assignment_2.html) | [.ipynb](assignments/assignment_2.ipynb) · [Colab](https://colab.research.google.com/github/marsgr6/neural-nets-online/blob/main/assignments/assignment_2.ipynb) | Hyperparameter optimization; the smallest shallow star |
| 3 | [Assignment 3](https://marsgr6.github.io/neural-nets-online/html/assignments/assignment_3.html) | [.ipynb](assignments/assignment_3.ipynb) · [Colab](https://colab.research.google.com/github/marsgr6/neural-nets-online/blob/main/assignments/assignment_3.ipynb) | CNN on MNIST or LSTM for time series; plain vs. residual deep networks |
| 4 | [Assignment 4](https://marsgr6.github.io/neural-nets-online/html/assignments/assignment_4.html) | [.ipynb](assignments/assignment_4.ipynb) · [Colab](https://colab.research.google.com/github/marsgr6/neural-nets-online/blob/main/assignments/assignment_4.ipynb) | SAITS imputation and transformers for time series |

## Companion manual

[*Good practices for neural network modeling*](https://marsgr6.github.io/neural-nets-online/manual/manual.html) ([PDF](manual/manual.pdf)): workflow, preprocessing, validation and leakage, what a network computes, width and depth, training, representation vs. optimization, deep networks, regularization, hyperparameter optimization, architectures by data type, debugging and reporting.

## Further resources

- B. Mehlig, [Machine learning with neural networks](https://arxiv.org/pdf/1901.05639)
- M. J. Pyrcz (2024), *Applied Machine Learning in Python: A Hands-on Guide with Code*, [e-book](https://geostatsguy.github.io/MachineLearningDemos_Book/MachineLearning_ANN.html)
- [Stanford CS231n: Convolutional Neural Networks for Visual Recognition](https://www.youtube.com/playlist?list=PLC1qU-LWwrF64f4QKQT-Vg5Wr4qEE1Zxk)
- [Modern Computer Vision with PyTorch](https://github.com/PacktPublishing/Modern-Computer-Vision-with-PyTorch-2E)
- [Neural networks from scratch: animations](https://nnfs.io/neural_network_animations)
- [TensorFlow Playground](https://playground.tensorflow.org/) · [NN-SVG](https://alexlenail.me/NN-SVG/) · [Netron](https://netron.app/)
- [Backpropagation in convolutional neural networks](https://www.jefkine.com/general/2016/09/05/backpropagation-in-convolutional-neural-networks/)
