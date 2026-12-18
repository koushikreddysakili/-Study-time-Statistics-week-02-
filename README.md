# Study-Time Statistics

## 1. Project Purpose

This project analyzes the relationship between daily study hours and quiz marks using Python, NumPy, and Matplotlib.

It calculates statistical measurements, examines the effect of outliers, and demonstrates gradient descent using three different learning rates.

## 2. Project Limitations

- The dataset contains only eight fictional records.
- The data is created for educational purposes.
- The results do not represent real student performance.
- Gradient descent uses a simple mathematical model and is not intended for real-world prediction.

## 3. Technologies Used

- Python
- NumPy
- Matplotlib
- CSV
- Unittest

## 4. Dataset Information

The project uses eight fictional study-hour values and their corresponding quiz marks.

| Study Hours | Quiz Marks |
|---:|---:|
| 1.0 | 42 |
| 1.5 | 48 |
| 2.0 | 55 |
| 2.5 | 62 |
| 3.0 | 68 |
| 3.5 | 74 |
| 4.0 | 81 |
| 5.0 | 88 |

Data provenance: All values are self-created fictional data.

## 5. Environment Setup

Install Python first.

Install the required libraries:

```bash
py -m pip install -r requirements.txt
```

## 6. Execution Order

Open the project folder in VS Code.

Run the main program:

```bash
py src/study_statistics.py
```

Run the automated tests:

```bash
py -m unittest discover -s tests -v
```

## 7. Project Outputs

The program generates the following files inside the outputs folder:

- `gradient_descent_losses.csv` – Loss values for three learning rates.
- `loss_vs_iteration.png` – Graph showing loss against iterations.
- `test_report.csv` – Manual test report.

## 8. Expected Successful Behavior

The program should:

1. Calculate mean, median, variance and standard deviation.
2. Calculate dot product, covariance and correlation.
3. Detect the undefined correlation for a constant vector.
4. Demonstrate the effect of an outlier.
5. Run gradient descent with three learning rates.
6. Save loss values in a CSV file.
7. Generate a loss-versus-iteration graph.
8. Pass all seven automated tests.

## 9. Testing

Seven automated test cases were executed successfully.

```text
Ran 7 tests
OK
```

The tests cover normal statistical calculations, constant-vector boundary behavior, outlier effects and gradient descent.

## 10. Conclusion

This project demonstrates basic statistical analysis, data handling, outlier detection and gradient descent using Python.

It also demonstrates how automated testing can verify the correctness of calculations.