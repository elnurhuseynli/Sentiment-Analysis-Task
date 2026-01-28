# Sentiment Analysis Task

This project implements a Sentiment Analysis model to classify emotions in text data. It was developed as part of the AI Internship task.

## Project Structure

*   **`eda.py`**: Performs Exploratory Data Analysis to understand label distribution and text length.
*   **`preprocessing.py`**: Handles text cleaning (lowercasing, removing special characters/stopwords).
*   **`train.py`**: Trains a Logistic Regression model using TF-IDF vectorization. Achieving ~87% accuracy.
*   **`evaluate_test.py`**: Evaluates the model on the provided `test.csv` dataset.
*   **`app.py`**: A Gradio web interface for real-time testing.

## Setup & Usage

1.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

2.  **Run the Pipeline:**
    You can run the scripts in the following order:

    ```bash
    # 1. Analyze Data
    python eda.py

    # 2. Preprocess Data
    python preprocessing.py

    # 3. Train Model
    python train.py

    # 4. Evaluate on Test Data
    python evaluate_test.py
    ```

3.  **Run the Demo:**
    To launch the web interface:
    ```bash
    python app.py
    ```

## Results
The model achieves an accuracy of **87.85%** on the validation set and **86.90%** on the test set.

---
Submitted by Candidate
