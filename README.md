# IMDB Movie Review Sentiment Classification using RNN

This project is a simple implementation of a Recurrent Neural Network (RNN) using TensorFlow and Keras to perform binary sentiment classification on the IMDB movie review dataset. The goal is to classify a given movie review as either "positive" or "negative".

## Project Overview

The model is built using a Keras `Sequential` API and includes the following key components:
* **Data Loading:** Utilizes the built-in `tensorflow.keras.datasets.imdb` dataset.
* **Preprocessing:** Reviews are padded and truncated to a uniform length (`max_review_length = 256`) using `pad_sequences`.
* **Model Architecture:** A simple neural network consisting of an Embedding layer, a SimpleRNN layer, and Dense layers for classification.

---

## Model Architecture

The model is structured as follows:

1.  **Embedding Layer:**
    * Takes the integer-encoded vocabulary (top 10,000 words) as input.
    * Maps each word index to a dense vector of `embedding_dim = 128`.
    * Input shape: `(batch_size, 256)`
    * Output shape: `(batch_size, 256, 128)`

2.  **SimpleRNN Layer:**
    * The core recurrent layer that processes the sequence of word embeddings.
    * Contains 32 units and returns only the final output of the sequence.
    * Output shape: `(batch_size, 32)`

3.  **Dense Hidden Layer:**
    * A standard fully-connected layer with 16 units and `relu` activation.

4.  **Dropout Layer:**
    * A `Dropout` layer with a rate of 0.2 is applied for regularization to prevent overfitting.

5.  **Output Layer:**
    * A single `Dense` neuron with a `sigmoid` activation function.
    * Outputs a probability between 0 (negative sentiment) and 1 (positive sentiment).

The model is compiled using:
* **Optimizer:** `adam`
* **Loss Function:** `binary_crossentropy` (suitable for binary classification)
* **Metrics:** `accuracy`

---

## Requirements

To run this project, you'll need the following Python libraries:

* `tensorflow`
* `numpy`
* `matplotlib` (imported in the notebook, though not used for plotting history)

You can install them using pip:
```bash
pip install tensorflow numpy matplotlib

How to Run
Clone the repository:

Bash

git clone [https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git](https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git)
cd YOUR_REPOSITORY
Install dependencies:

Bash

pip install -r requirements.txt
(Note: You should create a requirements.txt file containing the libraries listed above.)

Run the Notebook: Open and run the IMDB Classification Using RNN.ipynb notebook using Jupyter Notebook, JupyterLab, or Google Colab. The notebook will:

Download and preprocess the IMDB dataset.

Build the SimpleRNN model.

Train the model for 5 epochs.

Evaluate the model on the test dataset and print the final accuracy.

Results
Based on the notebook's execution, the model was trained for 5 epochs and achieved the following performance on the 25,000-review test set:

Final Test Loss: 0.8062

Final Test Accuracy: 0.5078 (or 50.78%)
