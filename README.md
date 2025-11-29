# ECG Diagnosis: Deep Learning vs. Classical Machine Learning 🫀

## 📌 Project Overview
This project aims to automate the diagnosis of cardiovascular pathologies based on 12-lead ECG signals. The study performs a comparative analysis between **Deep Learning** architectures and **Classical Machine Learning** algorithms to determine the most effective approach for classifying raw electrocardiogram data.

Using the large-scale **PTB-XL dataset**, three models were implemented and evaluated:
1.  **1D-CNN (Convolutional Neural Network)**
2.  **Random Forest Classifier**
3.  **Decision Tree Classifier**

The results demonstrate that Deep Learning significantly outperforms classical methods when working with raw time-series data without manual feature extraction.

## 📂 Dataset
The project uses the **PTB-XL** dataset (v1.0.3), which contains:
*   21,837 clinical 12-lead ECG records.
*   10-second duration per record.
*   Annotations mapped to 5 diagnostic superclasses:
    *   **NORM:** Normal ECG
    *   **MI:** Myocardial Infarction
    *   **STTC:** ST/T Change
    *   **CD:** Conduction Disturbance
    *   **HYP:** Hypertrophy

*Note: The project utilizes the `scp_statements.csv` mapping to aggregate specific SCP-ECG codes into these 5 superclasses.*

## 🧠 Methodologies

### 1. Deep Learning Approach (The Winner 🏆)
*   **Model:** 1D Convolutional Neural Network (CNN).
*   **Input:** Raw signal data shaped as `(Samples, Time, Channels)`.
*   **Architecture:** Multiple Conv1D layers with Batch Normalization, Max Pooling, and Global Average Pooling to extract spatial and temporal patterns (QRS complexes, T-waves) directly from the raw signal.
*   **Why it works:** CNNs preserve the sequential nature of the ECG signal and automatically learn morphological features.

### 2. Classical Machine Learning Approaches (Baseline)
*   **Preprocessing:** The 3D signal data was "flattened" into 2D vectors (e.g., 12 leads × 1000 points = 12,000 features per patient).
*   **Models:**
    *   **Random Forest:** An ensemble of decision trees.
    *   **Decision Tree:** A single tree structure.
*   **Limitations:** Flattening the data destroys the temporal structure (time dependencies), treating the ECG signal as a bag of independent numbers rather than a continuous wave.

## 📊 Results & Comparative Analysis

The models were evaluated on a held-out test set using Accuracy, F1-Score, and ROC-AUC metrics.

| Model | Accuracy | ROC AUC (Avg) | Key Observation |
| :--- | :---: | :---: | :--- |
| **1D-CNN** | **~76%** | **High** | Successfully captures morphological patterns; high generalization. |
| **Random Forest** | ~64% | 0.75 - 0.82 | Improved over DT via ensemble voting, but struggles with raw signal complexity. |
| **Decision Tree** | ~46% | ~0.58 | Performs poorly; similar to random guessing due to overfitting and loss of temporal context. |

### Visualization
The repository includes generated plots for:
*   **Confusion Matrices:** To visualize misclassifications (e.g., confusing MI with NORM).
*   **ROC Curves:** To analyze the trade-off between sensitivity and specificity for each class.
*   **Training History:** Loss and Accuracy curves for the CNN.

## 🛠️ Technologies Used
*   **Language:** Python 3.x
*   **Deep Learning:** TensorFlow / Keras
*   **Machine Learning:** Scikit-learn
*   **Data Processing:** Pandas, NumPy, WFDB (Waveform Database)
*   **Visualization:** Matplotlib, Seaborn

## 🚀 How to Run
1.  Clone the repository.
2.  Download the PTB-XL dataset and place it in the project directory.
3.  Install dependencies:
    ```bash
    pip install pandas numpy matplotlib seaborn scikit-learn tensorflow wfdb
    ```
4.  Run the scripts:
    *   `cnn_model.py` for the Neural Network training.
    *   `ml_baselines.py` for Random Forest and Decision Tree comparison.

## 📝 Conclusion
This study confirms that **Convolutional Neural Networks (CNNs)** are superior for ECG analysis compared to traditional algorithms applied to raw data. While Random Forest provides a reasonable baseline, the loss of temporal information during data flattening severely limits the capability of classical ML models in this domain.

---
*Author: Hamza*
