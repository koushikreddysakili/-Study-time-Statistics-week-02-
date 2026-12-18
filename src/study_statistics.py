import numpy as np

# Eight fictional daily study-hour values
study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])

# Corresponding quiz marks
quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88])

# Mean and median
mean_hours = np.mean(study_hours)
median_hours = np.median(study_hours)

# Population and sample variance
population_variance = np.var(study_hours)
sample_variance = np.var(study_hours, ddof=1)

# Standard deviation
population_std = np.std(study_hours)
sample_std = np.std(study_hours, ddof=1)

print("STUDY-TIME STATISTICS")
print("---------------------")

print("Study Hours:", study_hours)
print("Quiz Marks:", quiz_marks)

print("\nMean:", mean_hours)
print("Median:", median_hours)

print("\nPopulation Variance:", population_variance)
print("Sample Variance:", sample_variance)

print("\nPopulation Standard Deviation:", population_std)
print("Sample Standard Deviation:", sample_std)

# Dot product of two vectors
dot_product = np.dot(study_hours, quiz_marks)

# Covariance
covariance = np.cov(study_hours, quiz_marks)[0, 1]

# Correlation
correlation = np.corrcoef(study_hours, quiz_marks)[0, 1]

print("\nDOT PRODUCT")
print("-----------")
print("Dot Product:", dot_product)

print("\nCOVARIANCE AND CORRELATION")
print("--------------------------")
print("Covariance:", covariance)
print("Correlation:", correlation)
# Constant vector boundary test
constant_hours = np.array([5, 5, 5, 5, 5, 5, 5, 5])

constant_std = np.std(constant_hours)

if constant_std == 0:
    constant_correlation = None
    print("\nCONSTANT VECTOR TEST")
    print("--------------------")
    print("Study Hours:", constant_hours)
    print("Standard Deviation:", constant_std)
    print("Correlation: Undefined (zero standard deviation)")
else:
    constant_correlation = np.corrcoef(
        constant_hours, quiz_marks
    )[0, 1]

    # Outlier experiment
outlier_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 25.0])

# Original statistics
original_mean = np.mean(study_hours)
original_median = np.median(study_hours)
original_variance = np.var(study_hours)

# Statistics after adding outlier
outlier_mean = np.mean(outlier_hours)
outlier_median = np.median(outlier_hours)
outlier_variance = np.var(outlier_hours)

print("\nOUTLIER EXPERIMENT")
print("------------------")

print("Original Study Hours:", study_hours)
print("Modified Study Hours:", outlier_hours)

print("\nBefore Outlier:")
print("Mean:", original_mean)
print("Median:", original_median)
print("Variance:", original_variance)

print("\nAfter Outlier:")
print("Mean:", outlier_mean)
print("Median:", outlier_median)
print("Variance:", outlier_variance)

import matplotlib.pyplot as plt
import csv

# Normalize input data
x = study_hours / 5
y = quiz_marks / 100

# Gradient descent settings
learning_rates = [0.01, 0.1, 0.5]
iterations = 50
initial_weight = 0.0

all_losses = {}

print("\nGRADIENT DESCENT")
print("----------------")

for lr in learning_rates:

    weight = initial_weight
    losses = []

    for i in range(iterations + 1):

        # Calculate predictions and loss
        predictions = weight * x
        loss = np.mean((predictions - y) ** 2)
        losses.append(loss)

        # Calculate gradient
        gradient = 2 * np.mean((predictions - y) * x)

        # Update weight
        weight = weight - lr * gradient

    all_losses[lr] = losses

    print("\nLearning Rate:", lr)
    print("Final Weight:", weight)
    print("Initial Loss:", losses[0])
    print("Final Loss:", losses[-1])

import os

os.makedirs("outputs", exist_ok=True)

with open("outputs/gradient_descent_losses.csv", "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Iteration",
        "LR_0.01",
        "LR_0.1",
        "LR_0.5"
    ])

    for i in range(iterations + 1):

        writer.writerow([
            i,
            all_losses[0.01][i],
            all_losses[0.1][i],
            all_losses[0.5][i]
        ])

# Plot loss against iterations
for lr in learning_rates:
    plt.plot(
        range(iterations + 1),
        all_losses[lr],
        label=f"Learning Rate {lr}"
    )

plt.xlabel("Iterations")
plt.ylabel("Loss")
plt.title("Gradient Descent: Loss vs Iterations")
plt.legend()
plt.grid(True)

plt.savefig("outputs/loss_vs_iteration.png")
plt.show()

print("\nLoss CSV saved successfully.")
print("Loss graph saved successfully.")
