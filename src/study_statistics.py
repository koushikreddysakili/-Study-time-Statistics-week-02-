import numpy as np
import matplotlib.pyplot as plt
import csv
import os

study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88])

def calculate_statistics(data):

    mean = np.mean(data)
    median = np.median(data)

    population_variance = np.var(data)
    sample_variance = np.var(data, ddof=1)

    population_std = np.std(data)
    sample_std = np.std(data, ddof=1)

    return mean, median, population_variance, sample_variance, population_std, sample_std


mean, median, pop_var, sample_var, pop_std, sample_std = calculate_statistics(study_hours)

print("\nSTUDY-TIME STATISTICS")
print("---------------------")

print("Study Hours:", study_hours)
print("Quiz Marks:", quiz_marks)

print("\nMean:", mean)
print("Median:", median)

print("\nPopulation Variance:", pop_var)
print("Sample Variance:", sample_var)

print("\nPopulation Standard Deviation:", pop_std)
print("Sample Standard Deviation:", sample_std)

dot_product = np.dot(study_hours, quiz_marks)

covariance = np.cov(study_hours, quiz_marks)[0, 1]
correlation = np.corrcoef(study_hours, quiz_marks)[0, 1]

print("\nDOT PRODUCT")
print("-----------")
print("Dot Product:", dot_product)

print("\nCOVARIANCE AND CORRELATION")
print("--------------------------")
print("Covariance:", covariance)
print("Correlation:", correlation)


constant_hours = np.array([5, 5, 5, 5, 5, 5, 5, 5])

constant_std = np.std(constant_hours)

print("\nCONSTANT VECTOR TEST")
print("--------------------")

print("Study Hours:", constant_hours)
print("Standard Deviation:", constant_std)

if constant_std == 0:
    print("Correlation: Undefined (zero standard deviation)")
else:
    print("Correlation:", np.corrcoef(constant_hours, quiz_marks)[0, 1])

outlier_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 25.0])

print("\nOUTLIER EXPERIMENT")
print("------------------")

print("Original Study Hours:", study_hours)
print("Modified Study Hours:", outlier_hours)

print("\nBefore Adding Outlier:")
print("Mean:", np.mean(study_hours))
print("Median:", np.median(study_hours))
print("Variance:", np.var(study_hours))

print("\nAfter Adding Outlier:")
print("Mean:", np.mean(outlier_hours))
print("Median:", np.median(outlier_hours))
print("Variance:", np.var(outlier_hours))


# Normalize the input values
x = study_hours / 5
y = quiz_marks / 100

learning_rates = [0.01, 0.1, 0.5]
iterations = 50
initial_weight = 0.0

all_losses = {}

print("\nGRADIENT DESCENT")
print("----------------")

for learning_rate in learning_rates:

    weight = initial_weight
    losses = []

    for iteration in range(iterations + 1):

        # Calculate predictions
        predictions = weight * x

        # Calculate Mean Squared Error
        loss = np.mean((predictions - y) ** 2)
        losses.append(loss)

        # Calculate gradient
        gradient = 2 * np.mean((predictions - y) * x)

        # Update model weight
        weight = weight - learning_rate * gradient

    all_losses[learning_rate] = losses

    print("\nLearning Rate:", learning_rate)
    print("Final Weight:", weight)
    print("Initial Loss:", losses[0])
    print("Final Loss:", losses[-1])


os.makedirs("outputs", exist_ok=True)

with open("outputs/gradient_descent_losses.csv", "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow(["Iteration", "LR_0.01", "LR_0.1", "LR_0.5"])

    for iteration in range(iterations + 1):

        writer.writerow([
            iteration,
            all_losses[0.01][iteration],
            all_losses[0.1][iteration],
            all_losses[0.5][iteration]
        ])

print("\nLoss data saved to CSV successfully.")

for learning_rate in learning_rates:

    plt.plot(
        range(iterations + 1),
        all_losses[learning_rate],
        label=f"Learning Rate {learning_rate}"
    )

plt.xlabel("Iterations")
plt.ylabel("Loss")
plt.title("Gradient Descent: Loss vs Iterations")

plt.legend()
plt.grid(True)

plt.savefig("outputs/loss_vs_iteration.png")
plt.show()

print("Loss graph saved successfully.")