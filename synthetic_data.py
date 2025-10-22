# -*- coding: utf-8 -*-
# install libraries.
"""

pip install torch numpy scikit-learn gpytorch

"""

import numpy as np
from sklearn.datasets import make_classification
from scipy.stats import entropy
import torch
import torch.nn as nn
import torch.optim as optim
import gpytorch
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

# 1. Dataset Generation
def generate_dataset(n_samples=200, n_features=10, class_sep=1.0, flip_y=0.0, weights=None, random_state=0):
    X, y = make_classification(
        n_samples=n_samples, n_features=n_features,
        n_informative=n_features//2, n_redundant=0,
        n_classes=2, n_clusters_per_class=1,
        class_sep=class_sep, flip_y=flip_y,
        weights=weights, random_state=random_state
    )
    return X, y

# Member datasets (similar distribution)
member_datasets = [generate_dataset(random_state=i) for i in range(10)]
# save member dataset using pickle
with open('member_datasets.pkl', 'wb') as f:
    pickle.dump(member_datasets, f)

# Non-member datasets (distinct distribution)
non_member_datasets = [generate_dataset(class_sep=5.0, flip_y=0.2, weights=[0.8,0.2], random_state=200+i) for i in range(10)]
# save non_member_datasets using pickle
with open('non_member_datasets.pkl', 'wb') as f:
    pickle.dump(non_member_datasets, f)

# Additional non-member datasets (similar to member datasets)
# non_member_similar_datasets = []
non_member_similar_datasets = [generate_dataset(class_sep=3.0, random_state=300+i) for i in range(10)]
# save non_member_similar_datasets using pickle
with open('non_member_similar_datasets.pkl', 'wb') as f:
    pickle.dump(non_member_similar_datasets, f)

# read data using pickle
with open('member_datasets.pkl', 'rb') as f:
    member_datasets = pickle.load(f)

with open('non_member_datasets.pkl', 'rb') as f:
    non_member_datasets = pickle.load(f)

with open('non_member_similar_datasets.pkl', 'rb') as f:
    non_member_similar_datasets = pickle.load(f)

# 2. Train a Single Neural Network on All Member Datasets Combined
X_all = np.vstack([X for X, _ in member_datasets])
y_all = np.hstack([y for _, y in member_datasets])

class SmallMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim=16, output_dim=2):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
    def forward(self, x):
        return self.model(x)

def train_mlp(X, y, epochs=100):
    model = SmallMLP(input_dim=X.shape[1])
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    X_tensor = torch.FloatTensor(X)
    y_tensor = torch.LongTensor(y)
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        loss = criterion(model(X_tensor), y_tensor)
        loss.backward()
        optimizer.step()
    return model

trained_model = train_mlp(X_all, y_all)

# 3. Define Metric Computation (including perturbation magnitude)
def compute_metrics(model, X, y, fine_tune_epochs=5):
    X_tensor = torch.FloatTensor(X)
    y_tensor = torch.LongTensor(y)

    # Predictions
    outputs = model(X_tensor).detach()
    probs = torch.softmax(outputs, dim=1).numpy()

    # Accuracy
    preds = np.argmax(probs, axis=1)
    accuracy = (preds == y).mean()

    # Prediction entropy
    avg_entropy = np.mean([entropy(p) for p in probs])

    # Dataset statistics
    mean_feat = X.mean(axis=0)
    var_feat = X.var(axis=0)

    # Perturbation magnitude (fine-tune on a copy)
    model_copy = SmallMLP(input_dim=X.shape[1])
    model_copy.load_state_dict(model.state_dict())
    model_copy.train()
    optimizer = optim.Adam(model_copy.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    for _ in range(fine_tune_epochs):
        optimizer.zero_grad()
        loss = criterion(model_copy(X_tensor), y_tensor)
        loss.backward()
        optimizer.step()

    original_weights = torch.cat([p.data.flatten() for p in model.parameters()])
    finetuned_weights = torch.cat([p.data.flatten() for p in model_copy.parameters()])
    perturbation = torch.norm(finetuned_weights - original_weights, p=2).item()

    metrics = np.concatenate([[accuracy, avg_entropy, perturbation], mean_feat, var_feat])
    return metrics

# 4. Compute Metrics for GP training data
X_member = np.array([compute_metrics(trained_model, X, y) for X, y in member_datasets])
y_member = np.ones(len(X_member))

# Combine both non-member datasets (distinct and similar)
all_non_member_datasets = non_member_datasets + non_member_similar_datasets
X_nonmember = np.array([compute_metrics(trained_model, X, y) for X, y in all_non_member_datasets])
y_nonmember = np.zeros(len(X_nonmember))

X_gp = np.vstack([X_member, X_nonmember])
y_gp = np.hstack([y_member, y_nonmember])

# Convert to torch tensors
X_gp_tensor = torch.FloatTensor(X_gp)
y_gp_tensor = torch.FloatTensor(y_gp)

# 5. Gaussian Process Classification Model (GPyTorch)
class GPClassifier(gpytorch.models.ApproximateGP):
    def __init__(self, inducing_points):
        variational_distribution = gpytorch.variational.CholeskyVariationalDistribution(inducing_points.size(0))
        variational_strategy = gpytorch.variational.VariationalStrategy(self, inducing_points, variational_distribution)
        super().__init__(variational_strategy)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())
    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))

likelihood = gpytorch.likelihoods.BernoulliLikelihood()
model = GPClassifier(X_gp_tensor[:10])  # Use first 10 points as inducing points

model.train()
likelihood.train()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
mll = gpytorch.mlls.VariationalELBO(likelihood, model, num_data=X_gp_tensor.size(0))

for epoch in range(200):
    optimizer.zero_grad()
    loss = -mll(model(X_gp_tensor), y_gp_tensor)
    loss.backward()
    optimizer.step()
    if (epoch+1) % 40 == 0:
        print(f'Epoch {epoch+1}/200 - Loss: {loss.item():.4f}')

# 6. Inference on a New Dataset
model.eval()
likelihood.eval()

test_scenarios = {
    "Member Dataset (Used in model training)": member_datasets[0],
    "New Similar Dataset (Same distribution)": generate_dataset(random_state=1111),
    "Distinct Dataset (Different distribution)": generate_dataset(class_sep=3.0, flip_y=0.2, weights=[0.8,0.2], random_state=1111),
}

# Collect predicted likelihood distributions and mean probabilities
print("\n=== Membership Inference Results ===")
distributions = {}
mean_probs = {}
for label, (X_test, y_test) in test_scenarios.items():
    test_metrics = compute_metrics(trained_model, X_test, y_test)
    X_test_tensor = torch.FloatTensor(test_metrics).unsqueeze(0)

    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        pred = likelihood(model(X_test_tensor))
        membership_prob = pred.mean.item()
        print(f"{label}: Predicted Membership Probability = {membership_prob:.4f}")
        # Store the full predicted distribution and mean probability
        distributions[label] = pred
        mean_probs[label] = membership_prob

# Plot the distributions with mean probabilities
plt.figure(figsize=(6, 4))
colors = sns.color_palette("husl", len(distributions))  # Use a color palette for distinct colors
for idx, (label, dist) in enumerate(distributions.items()):
    # Sample from the distribution to visualize it
    samples = dist.sample((1000,)).numpy().flatten()  # Sample 1000 points from the distribution
    sns.kdeplot(samples, label=label, shade=True, color=colors[idx])
    # Add a vertical line for the mean probability
    mean_prob = mean_probs[label]
    plt.axvline(mean_prob, color=colors[idx], linestyle='--', alpha=0.7)
    # Annotate the mean probability value
    plt.text(mean_prob, plt.ylim()[1] * 0.9, f'{mean_prob:.2f}', color=colors[idx],
             ha='center', va='top', fontsize=8)

plt.xlabel('Membership Probability')
plt.ylabel('Density')
plt.title('Distribution of Predicted Membership Probabilities')
# Put legend in upper center
plt.legend(loc='center')
plt.xlim(0, 1)  # Membership probabilities are between 0 and 1
plt.tight_layout()

# Save the plot
# plt.savefig('membership_inference_distributions.png')

len(member_datasets[0][0])

len(generate_dataset(random_state=1111)[0])

"""# analysis"""

from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import numpy as np

# Assuming X_all, y_all, and non_member_datasets are defined from the previous code cells

# Combine member and non-member data for a single t-SNE transformation
# Ensure non_member_datasets is a list of (X, y) tuples
# and X_all_nonMember is defined, perhaps by combining the non_member_datasets X values
X_all_nonMember = np.vstack([X for X, _ in all_non_member_datasets])
y_all_nonMember = np.hstack([y for _, y in all_non_member_datasets])


X_combined = np.vstack([X_all, X_all_nonMember])

# Create a combined label that encodes both membership and class
# We'll use integers to represent the categories:
# 0: Non-member, class 0
# 1: Non-member, class 1
# 2: Member, class 0
# 3: Member, class 1

y_combined_categorical = np.zeros(len(X_combined), dtype=int)

# Assign labels for non-member data
y_combined_categorical[len(X_all):][y_all_nonMember == 0] = 0  # Non-member class 0
y_combined_categorical[len(X_all):][y_all_nonMember == 1] = 1  # Non-member class 1


# Assign labels for member data
y_combined_categorical[:len(X_all)][y_all == 0] = 2  # Member class 0
y_combined_categorical[:len(X_all)][y_all == 1] = 3  # Member class 1

tsne = TSNE(n_components=2, random_state=111)
X_combined_tsne = tsne.fit_transform(X_combined)

# Plotting
plt.figure(figsize=(8, 7)) # Make the figure slightly larger

# Use a colormap with enough distinct colors for the 4 categories
scatter = plt.scatter(X_combined_tsne[:, 0], X_combined_tsne[:, 1], c=y_combined_categorical, cmap='viridis')

# Increase font size of labels and ticks
plt.xlabel('t-SNE component 1', fontsize=12)
plt.ylabel('t-SNE component 2', fontsize=12)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)

# legend for training data
handles, _ = scatter.legend_elements()
legend_labels = [
    'Non-Member Class 0',
    'Non-Member Class 1',
    'Member Class 0',
    'Member Class 1'
]
legend1 = plt.legend(handles, legend_labels, fontsize=8, title="GP Training Data", loc="upper left")
plt.gca().add_artist(legend1)


# Add test points
test_labels = []
test_tsne_points = []
test_colors = ['red', 'purple', 'brown'] # Distinct colors for test points
test_markers = ['X', 'P', 'D'] # Distinct markers

# Iterate through test scenarios, apply t-SNE (fit_transform on combined, then transform test points)
# Need to fit t-SNE on the combined data again to get consistent transformation
tsne_test = TSNE(n_components=2, random_state=111)
X_all_for_tsne = np.vstack([X_combined] + [X_test for _, (X_test, _) in test_scenarios.items()])
tsne_results_all = tsne_test.fit_transform(X_all_for_tsne)

# Separate the t-SNE results back into training and test points
X_combined_tsne_recalculated = tsne_results_all[:len(X_combined)]
test_tsne_points_list = tsne_results_all[len(X_combined):]

for i, (label, (X_test, y_test)) in enumerate(test_scenarios.items()):
    # Get the pre-calculated t-SNE points for this test scenario
    test_tsne_points = test_tsne_points_list[i]
    # Reshape the test_tsne_points to be 2-dimensional (1 row, 2 columns)
    test_tsne_points_reshaped = test_tsne_points.reshape(1, -1)
    plt.scatter(test_tsne_points_reshaped[:, 0], test_tsne_points_reshaped[:, 1], color=test_colors[i], marker=test_markers[i], s=100, label=label)

# legend for test points
plt.legend(fontsize=8, title="GP Test Data", loc="upper right")

plt.title('t-SNE visualization of Member, Non-Member, and Test Data', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()

test_scenarios

# separately plot class balance
plt.figure()
unique, counts = np.unique(y_all, return_counts=True)
plt.bar(unique, counts)
plt.xlabel('Class')
plt.ylabel('Count')
plt.title('Class Balance')
plt.show()
