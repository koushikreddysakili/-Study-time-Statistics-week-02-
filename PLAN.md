# Study-Time Statistics – Implementation Plan

## 1. Input
- Eight fictional daily study-hour values.
- Eight corresponding quiz marks.
- A modified dataset containing one outlier.
- A constant vector for boundary testing.

## 2. Expected Output
- Mean and median.
- Population and sample variance.
- Standard deviation.
- Dot product.
- Covariance and correlation.
- Comparison of statistics before and after an outlier.
- Gradient descent results for three learning rates.
- Loss-versus-iteration graph.
- Test report.

## 3. Operation Order
1. Define the input values.
2. Calculate descriptive statistics.
3. Calculate dot product and correlation.
4. Test a constant vector.
5. Introduce an outlier and compare results.
6. Run gradient descent with three learning rates.
7. Generate a loss graph.
8. Record test results and observations.

## 4. Dependencies
- Python
- NumPy
- Matplotlib
- Unittest (built into Python)

## 5. Data Source
All study hours and quiz marks are fictional,
self-created values for educational purposes.

# 6. Hand Calculation Verification

## A. Mean Calculation

Study hours:
1, 1.5, 2, 2.5, 3, 3.5, 4, 5

Formula:
Mean = Sum of values / Number of values
Mean = 22.5 / 8
Mean = **2.8125**
Program output: 2.8125
Result: Verified.

## B. Population Variance Calculation

Formula:
Population Variance = Sum of squared deviations / Number of values
Mean = 2.8125

Sum of squared deviations:
Σ(x - mean)² = 12.46875
Population Variance = 12.46875 / 8
Population Variance = **1.55859375**
Program output: 1.55859375
Result: Verified.

## C. First Gradient Descent Step

Initial weight (w) = 0
Learning rate = 0.01

Gradient formula:
Gradient = 2 × Mean((prediction - actual) × x)
At the initial weight of zero:
Gradient = -2 × Mean(x × y)

Using the normalized data:
Dot product of original values = 1606
Mean(x × y) = 1606 / (500 × 8)
Mean(x × y) = 0.4015
Gradient = -2 × 0.4015
Gradient = -0.803

Weight update formula:
New weight = Old weight - (Learning rate × Gradient)
New weight = 0 - (0.01 × -0.803)
New weight = **0.00803**
Result: First gradient descent step verified.