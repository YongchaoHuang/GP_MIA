"""
CIFAR-10 Membership Inference Attack using Gaussian Process Classification

Adapted from synthetic dataset approach to real-world CIFAR-10 dataset.
Uses GPyTorch for GP classification (same as reference code).

Structure:
1. Generate member datasets (subsets of CIFAR-10 training data)
2. Generate non-member datasets (SVHN, augmented CIFAR, interpolated data)
3. Train a single CNN on all member datasets combined
4. Compute metrics for each dataset (accuracy, entropy, loss, perturbation, input stats)
5. Train GP classifier on these metrics
6. Test on: member test, new similar member, and distinct non-member

Requirements:
    pip install torch torchvision gpytorch scikit-learn matplotlib seaborn numpy
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset, TensorDataset
import gpytorch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
import pickle
import copy
from scipy.stats import entropy

# Configuration
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(SEED)
np.random.seed(SEED)

# Dataset parameters
N_MEMBER_DATASETS = 10  # Number of member datasets
N_NONMEMBER_DATASETS = 10  # Number of distinct non-member datasets
N_SIMILAR_DATASETS = 10  # Number of similar non-member datasets
SAMPLES_PER_DATASET = 500  # Samples in each dataset
BATCH_SIZE = 128
FINE_TUNE_EPOCHS = 5

print(f"Using device: {DEVICE}")


# ============================================================
# 1. DATASET GENERATION
# ============================================================

def get_cifar10_data():
    """Load CIFAR-10 dataset"""
    transform = T.Compose([
        T.ToTensor(),
        T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    train_data = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform
    )
    test_data = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=transform
    )
    return train_data, test_data


def get_svhn_data():
    """Load SVHN dataset as distinct non-member"""
    transform = T.Compose([
        T.ToTensor(),
        T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    try:
        svhn_data = torchvision.datasets.SVHN(
            root='./data', split='test', download=True, transform=transform
        )
        return svhn_data
    except Exception as e:
        print(f"Could not load SVHN: {e}")
        return None


def create_augmented_dataset(base_dataset, num_samples, augment_strength=0.3):
    """Create augmented version of dataset (similar non-member)"""
    indices = np.random.choice(len(base_dataset), size=num_samples, replace=False)

    images = []
    labels = []

    for idx in indices:
        img, label = base_dataset[idx]
        # Apply augmentation
        img_aug = img + torch.randn_like(img) * augment_strength
        img_aug = torch.clamp(img_aug, -1, 1)
        images.append(img_aug)
        labels.append(label)

    images = torch.stack(images)
    labels = torch.tensor(labels, dtype=torch.long)
    return TensorDataset(images, labels)


def create_interpolated_dataset(dataset1, dataset2, num_samples, alpha=0.6):
    """Create interpolated dataset between two datasets"""
    idx1 = np.random.choice(len(dataset1), size=num_samples, replace=False)
    idx2 = np.random.choice(len(dataset2), size=num_samples, replace=False)

    images = []
    labels = []

    for i1, i2 in zip(idx1, idx2):
        img1, label1 = dataset1[i1]
        img2, label2 = dataset2[i2]

        # Interpolate
        img_mixed = alpha * img1 + (1 - alpha) * img2
        img_mixed = img_mixed + 0.05 * torch.randn_like(img_mixed)
        img_mixed = torch.clamp(img_mixed, -1, 1)

        images.append(img_mixed)
        labels.append(label1)

    images = torch.stack(images)
    labels = torch.tensor(labels, dtype=torch.long)
    return TensorDataset(images, labels)


def generate_member_datasets(cifar_train, n_datasets, samples_per_dataset):
    """Generate multiple member datasets from CIFAR-10 training data"""
    datasets = []
    used_indices = set()

    for i in range(n_datasets):
        # Sample without replacement across all datasets
        available_indices = list(set(range(len(cifar_train))) - used_indices)
        if len(available_indices) < samples_per_dataset:
            print(f"Warning: Not enough unique samples. Reusing some data.")
            available_indices = list(range(len(cifar_train)))

        indices = np.random.choice(available_indices, size=samples_per_dataset, replace=False)
        used_indices.update(indices)

        subset = Subset(cifar_train, indices)
        datasets.append(subset)

    return datasets


def generate_nonmember_datasets(svhn_data, cifar_train, n_distinct, n_similar, samples_per_dataset):
    """Generate non-member datasets (distinct and similar)"""
    distinct_datasets = []
    similar_datasets = []

    # Distinct non-members (SVHN or random noise)
    if svhn_data is not None:
        print("Using SVHN as distinct non-member...")
        for i in range(n_distinct):
            start_idx = i * samples_per_dataset
            end_idx = start_idx + samples_per_dataset
            indices = list(range(start_idx, min(end_idx, len(svhn_data))))
            if len(indices) < samples_per_dataset:
                # Wrap around if needed
                indices += list(range(samples_per_dataset - len(indices)))
            subset = Subset(svhn_data, indices)
            distinct_datasets.append(subset)
    else:
        print("Generating random noise as distinct non-member...")
        for i in range(n_distinct):
            rand_images = torch.rand(samples_per_dataset, 3, 32, 32) * 2 - 1
            rand_labels = torch.randint(0, 10, (samples_per_dataset,))
            distinct_datasets.append(TensorDataset(rand_images, rand_labels))

    # Similar non-members (augmented CIFAR)
    print("Creating augmented CIFAR as similar non-member...")
    for i in range(n_similar):
        aug_dataset = create_augmented_dataset(
            cifar_train, samples_per_dataset, augment_strength=0.4
        )
        similar_datasets.append(aug_dataset)

    return distinct_datasets, similar_datasets


print("\n" + "=" * 60)
print("STEP 1: Generating Datasets")
print("=" * 60)

# Load data
cifar_train, cifar_test = get_cifar10_data()
svhn_data = get_svhn_data()

# Generate member datasets
member_datasets = generate_member_datasets(
    cifar_train, N_MEMBER_DATASETS, SAMPLES_PER_DATASET
)
print(f"✓ Generated {len(member_datasets)} member datasets")

# Generate non-member datasets
distinct_nonmember_datasets, similar_nonmember_datasets = generate_nonmember_datasets(
    svhn_data, cifar_train, N_NONMEMBER_DATASETS, N_SIMILAR_DATASETS, SAMPLES_PER_DATASET
)
print(f"✓ Generated {len(distinct_nonmember_datasets)} distinct non-member datasets")
print(f"✓ Generated {len(similar_nonmember_datasets)} similar non-member datasets")

# Combine all non-member datasets
all_nonmember_datasets = distinct_nonmember_datasets + similar_nonmember_datasets

# Save datasets
with open('cifar_member_datasets.pkl', 'wb') as f:
    pickle.dump(member_datasets, f)
with open('cifar_nonmember_datasets.pkl', 'wb') as f:
    pickle.dump(all_nonmember_datasets, f)
print("✓ Saved datasets to disk")


# ============================================================
# 2. TRAIN MODEL ON ALL MEMBER DATA
# ============================================================

class SimpleCNN(nn.Module):
    """Simple CNN for CIFAR-10"""

    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 4 * 4, 128), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


def train_model_on_datasets(datasets, epochs=20, lr=0.001):
    """Train a single model on all member datasets combined"""
    # Combine all datasets
    all_loaders = [DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True) for ds in datasets]

    model = SimpleCNN(num_classes=10).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    print(f"\nTraining CNN on {len(datasets)} member datasets for {epochs} epochs...")
    model.train()

    for epoch in range(epochs):
        total_loss = 0
        total_correct = 0
        total_samples = 0

        # Iterate through all datasets
        for loader in all_loaders:
            for X, y in loader:
                X, y = X.to(DEVICE), y.to(DEVICE)

                optimizer.zero_grad()
                outputs = model(X)
                loss = criterion(outputs, y)
                loss.backward()
                optimizer.step()

                total_loss += loss.item() * X.size(0)
                _, predicted = torch.max(outputs, 1)
                total_correct += (predicted == y).sum().item()
                total_samples += X.size(0)

        avg_loss = total_loss / total_samples
        avg_acc = total_correct / total_samples

        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch + 1}/{epochs} - Loss: {avg_loss:.4f}, Acc: {avg_acc:.4f}")

    print("✓ Model training complete")
    return model


print("\n" + "=" * 60)
print("STEP 2: Training Model on Member Data")
print("=" * 60)

trained_model = train_model_on_datasets(member_datasets, epochs=20)

# Save model
torch.save(trained_model.state_dict(), 'cifar_trained_model.pth')
print("✓ Saved trained model")


# ============================================================
# 3. COMPUTE METRICS FOR EACH DATASET
# ============================================================

def compute_dataset_metrics(model, dataset, fine_tune_epochs=5):
    """
    Compute comprehensive metrics for a dataset.
    Returns a vector of metrics that can be used for GP classification.
    """
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    model.eval()
    criterion = nn.CrossEntropyLoss()

    all_probs = []
    all_labels = []
    all_losses = []
    all_images = []

    # Collect predictions and statistics
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            outputs = model(X)
            probs = torch.softmax(outputs, dim=1)
            loss = criterion(outputs, y)

            all_probs.append(probs.cpu().numpy())
            all_labels.append(y.cpu().numpy())
            all_losses.append(loss.item())
            all_images.append(X.cpu().numpy())

    all_probs = np.vstack(all_probs)
    all_labels = np.concatenate(all_labels)
    all_images = np.concatenate(all_images)

    # 1. Accuracy
    preds = np.argmax(all_probs, axis=1)
    accuracy = (preds == all_labels).mean()

    # 2. Average entropy
    avg_entropy = np.mean([entropy(p) for p in all_probs])

    # 3. Average loss
    avg_loss = np.mean(all_losses)

    # 4. Confidence
    avg_confidence = np.mean(np.max(all_probs, axis=1))

    # 5. Correct class confidence
    correct_confidence = np.mean(all_probs[np.arange(len(all_labels)), all_labels])

    # 6. Input statistics
    input_mean = float(np.mean(all_images))
    input_std = float(np.std(all_images))
    input_var = float(np.var(all_images))

    # 7. Perturbation magnitude (fine-tune and measure parameter change)
    model_copy = SimpleCNN(num_classes=10).to(DEVICE)
    model_copy.load_state_dict(model.state_dict())
    model_copy.train()

    optimizer = optim.Adam(model_copy.parameters(), lr=0.001)

    # Variable fine-tuning steps for variance
    actual_epochs = np.random.randint(max(1, fine_tune_epochs - 2), fine_tune_epochs + 3)

    for _ in range(actual_epochs):
        for X, y in loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            outputs = model_copy(X)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()

    # Compute parameter change
    original_params = torch.cat([p.data.flatten() for p in model.parameters()])
    finetuned_params = torch.cat([p.data.flatten() for p in model_copy.parameters()])
    perturbation = torch.norm(finetuned_params - original_params, p=2).item()
    perturbation_normalized = perturbation / np.sqrt(len(original_params))

    # Combine all metrics into a single vector
    metrics = np.array([
        accuracy,
        avg_entropy,
        avg_loss,
        avg_confidence,
        correct_confidence,
        perturbation_normalized,
        input_mean,
        input_std,
        input_var
    ])

    return metrics


print("\n" + "=" * 60)
print("STEP 3: Computing Metrics for GP Training")
print("=" * 60)

# Compute metrics for member datasets
print("Computing metrics for member datasets...")
X_member = []
for i, dataset in enumerate(member_datasets):
    metrics = compute_dataset_metrics(trained_model, dataset, fine_tune_epochs=FINE_TUNE_EPOCHS)
    X_member.append(metrics)
    if i == 0:
        print(f"  Example member metrics: {metrics[:3]} ...")
X_member = np.array(X_member)
y_member = np.ones(len(X_member))

print(f"✓ Computed metrics for {len(X_member)} member datasets")

# Compute metrics for non-member datasets
print("Computing metrics for non-member datasets...")
X_nonmember = []
for i, dataset in enumerate(all_nonmember_datasets):
    metrics = compute_dataset_metrics(trained_model, dataset, fine_tune_epochs=FINE_TUNE_EPOCHS)
    X_nonmember.append(metrics)
    if i == 0:
        print(f"  Example non-member metrics: {metrics[:3]} ...")
X_nonmember = np.array(X_nonmember)
y_nonmember = np.zeros(len(X_nonmember))

print(f"✓ Computed metrics for {len(X_nonmember)} non-member datasets")

# Combine for GP training
X_gp = np.vstack([X_member, X_nonmember])
y_gp = np.hstack([y_member, y_nonmember])

print(f"\n✓ GP training data shape: {X_gp.shape}")
print(f"✓ Class distribution: Member={int(y_gp.sum())}, Non-member={int(len(y_gp) - y_gp.sum())}")

# Check feature statistics
print("\nFeature statistics:")
feature_names = ['accuracy', 'entropy', 'loss', 'confidence', 'correct_conf',
                 'perturbation', 'input_mean', 'input_std', 'input_var']
for i, name in enumerate(feature_names):
    mean = np.mean(X_gp[:, i])
    std = np.std(X_gp[:, i])
    print(f"  {name}: mean={mean:.4f}, std={std:.4f}")

# Convert to torch tensors
X_gp_tensor = torch.FloatTensor(X_gp)
y_gp_tensor = torch.FloatTensor(y_gp)

# Save GP training data
with open('gp_training_data.pkl', 'wb') as f:
    pickle.dump((X_gp, y_gp, feature_names), f)


# ============================================================
# 4. TRAIN GAUSSIAN PROCESS CLASSIFIER
# ============================================================

class GPClassifier(gpytorch.models.ApproximateGP):
    """GP Classifier using variational inference (same as reference code)"""

    def __init__(self, inducing_points):
        variational_distribution = gpytorch.variational.CholeskyVariationalDistribution(
            inducing_points.size(0)
        )
        variational_strategy = gpytorch.variational.VariationalStrategy(
            self, inducing_points, variational_distribution
        )
        super().__init__(variational_strategy)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)


print("\n" + "=" * 60)
print("STEP 4: Training Gaussian Process Classifier")
print("=" * 60)

# Initialize GP model
likelihood = gpytorch.likelihoods.BernoulliLikelihood()
n_inducing = min(15, len(X_gp_tensor))
gp_model = GPClassifier(X_gp_tensor[:n_inducing])

gp_model.train()
likelihood.train()

# Training
optimizer = torch.optim.Adam(gp_model.parameters(), lr=0.01)
mll = gpytorch.mlls.VariationalELBO(likelihood, gp_model, num_data=X_gp_tensor.size(0))

n_gp_epochs = 300
print(f"Training GP for {n_gp_epochs} epochs...")

for epoch in range(n_gp_epochs):
    optimizer.zero_grad()
    output = gp_model(X_gp_tensor)
    loss = -mll(output, y_gp_tensor)
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 50 == 0:
        print(f"  Epoch {epoch + 1}/{n_gp_epochs} - Loss: {loss.item():.4f}")

print("✓ GP training complete")

# Check training accuracy
gp_model.eval()
likelihood.eval()

with torch.no_grad(), gpytorch.settings.fast_pred_var():
    pred = likelihood(gp_model(X_gp_tensor))
    pred_probs = pred.mean.numpy()
    pred_labels = (pred_probs > 0.5).astype(int)
    train_acc = (pred_labels == y_gp).mean()
    print(f"✓ GP training accuracy: {train_acc:.3f}")

# Save GP model
torch.save({
    'model_state': gp_model.state_dict(),
    'likelihood_state': likelihood.state_dict(),
}, 'gp_model.pth')

# ============================================================
# 5. TEST ON NEW DATASETS
# ============================================================

print("\n" + "=" * 60)
print("STEP 5: Testing on New Datasets")
print("=" * 60)

# Create test scenarios
test_scenarios = {}

# 1. Member dataset (from training)
test_scenarios["Member Dataset (from training)"] = member_datasets[0]

# 2. New member dataset (same distribution, not in training)
new_member_indices = np.random.choice(
    range(len(cifar_train)), size=SAMPLES_PER_DATASET, replace=False
)
test_scenarios["New Member Dataset (same distribution)"] = Subset(cifar_train, new_member_indices)

# 3. Distinct non-member
if svhn_data is not None:
    distinct_test_indices = list(range(10000, 10000 + SAMPLES_PER_DATASET))
    test_scenarios["Distinct Non-Member (SVHN)"] = Subset(svhn_data, distinct_test_indices)
else:
    rand_images = torch.rand(SAMPLES_PER_DATASET, 3, 32, 32) * 2 - 1
    rand_labels = torch.randint(0, 10, (SAMPLES_PER_DATASET,))
    test_scenarios["Distinct Non-Member (Random Noise)"] = TensorDataset(rand_images, rand_labels)

# 4. Similar non-member (augmented CIFAR)
test_scenarios["Similar Non-Member (Augmented CIFAR)"] = create_augmented_dataset(
    cifar_train, SAMPLES_PER_DATASET, augment_strength=0.4
)

# 5. Interpolated (between CIFAR and SVHN)
if svhn_data is not None:
    test_scenarios["Interpolated (CIFAR + SVHN)"] = create_interpolated_dataset(
        cifar_train, svhn_data, SAMPLES_PER_DATASET, alpha=0.6
    )

# Inference
print("\n=== Membership Inference Results ===\n")
distributions = {}
mean_probs = {}

for label, test_dataset in test_scenarios.items():
    test_metrics = compute_dataset_metrics(trained_model, test_dataset, fine_tune_epochs=FINE_TUNE_EPOCHS)
    X_test_tensor = torch.FloatTensor(test_metrics).unsqueeze(0)

    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        pred = likelihood(gp_model(X_test_tensor))
        membership_prob = pred.mean.item()

        # Determine verdict
        if membership_prob > 0.6:
            verdict = "✓ MEMBER"
        elif membership_prob < 0.4:
            verdict = "✗ NON-MEMBER"
        else:
            verdict = "~ UNCERTAIN"

        print(f"{label}:")
        print(f"  Probability: {membership_prob:.4f} {verdict}")

        distributions[label] = pred
        mean_probs[label] = membership_prob

# ============================================================
# 6. VISUALIZATIONS
# ============================================================

print("\n" + "=" * 60)
print("STEP 6: Creating Visualizations")
print("=" * 60)

# Plot 1: Distribution of predicted probabilities
plt.figure(figsize=(10, 6))
colors = sns.color_palette("husl", len(distributions))

for idx, (label, dist) in enumerate(distributions.items()):
    samples = dist.sample((1000,)).numpy().flatten()
    sns.kdeplot(samples, label=label, shade=True, color=colors[idx], alpha=0.5)

    mean_prob = mean_probs[label]
    plt.axvline(mean_prob, color=colors[idx], linestyle='--', alpha=0.7, linewidth=2)
    plt.text(mean_prob, plt.ylim()[1] * 0.85, f'{mean_prob:.2f}',
             color=colors[idx], ha='center', va='top', fontsize=10, weight='bold')

plt.xlabel('Membership Probability', fontsize=12)
plt.ylabel('Density', fontsize=12)
plt.title('Distribution of Predicted Membership Probabilities', fontsize=14, weight='bold')
plt.legend(loc='upper right', fontsize=9)
plt.xlim(0, 1)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('membership_inference_distributions.png', dpi=150, bbox_inches='tight')
print("✓ Saved: membership_inference_distributions.png")
plt.show()

# Plot 2: t-SNE visualization of training data
print("\nComputing t-SNE embedding...")


# Get subset of actual data for visualization (not just metrics)
def get_data_samples(dataset, n_samples=200):
    """Get actual image data from dataset for t-SNE"""
    loader = DataLoader(dataset, batch_size=n_samples, shuffle=False)
    X, y = next(iter(loader))
    return X.view(X.size(0), -1).numpy(), y.numpy()


# Sample from member and non-member datasets
member_samples = []
member_labels = []
for ds in member_datasets[:3]:  # First 3 member datasets
    X, y = get_data_samples(ds, n_samples=100)
    member_samples.append(X)
    member_labels.append(y)

nonmember_samples = []
nonmember_labels = []
for ds in all_nonmember_datasets[:3]:  # First 3 non-member datasets
    X, y = get_data_samples(ds, n_samples=100)
    nonmember_samples.append(X)
    nonmember_labels.append(y)

X_member_vis = np.vstack(member_samples)
y_member_vis = np.concatenate(member_labels)
X_nonmember_vis = np.vstack(nonmember_samples)
y_nonmember_vis = np.concatenate(nonmember_labels)

# Combine for t-SNE
X_combined = np.vstack([X_member_vis, X_nonmember_vis])
y_combined_class = np.concatenate([y_member_vis, y_nonmember_vis])
membership = np.concatenate([
    np.ones(len(X_member_vis)),
    np.zeros(len(X_nonmember_vis))
])

# Create categorical labels (membership + class)
y_categorical = membership * 2 + (y_combined_class > 4).astype(int)

# Compute t-SNE
tsne = TSNE(n_components=2, random_state=42, perplexity=30)
X_tsne = tsne.fit_transform(X_combined)

# Plot
plt.figure(figsize=(10, 8))
scatter = plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y_categorical,
                      cmap='viridis', s=20, alpha=0.6)

handles, _ = scatter.legend_elements()
legend_labels = [
    'Non-Member Group A',
    'Non-Member Group B',
    'Member Group A',
    'Member Group B'
]
plt.legend(handles, legend_labels, fontsize=10, title="Training Data", loc="upper left")

plt.xlabel('t-SNE Component 1', fontsize=12)
plt.ylabel('t-SNE Component 2', fontsize=12)
plt.title('t-SNE Visualization of Member vs Non-Member Data', fontsize=14, weight='bold')
plt.grid(True, alpha=0.3, linestyle='--')
plt.tight_layout()
plt.savefig('tsne_visualization.png', dpi=150, bbox_inches='tight')
print("✓ Saved: tsne_visualization.png")
plt.show()

# Plot 3: Feature importance (variance between member and non-member)
feature_importance = np.abs(np.mean(X_member, axis=0) - np.mean(X_nonmember, axis=0))
feature_importance_normalized = feature_importance / np.max(feature_importance)

plt.figure(figsize=(10, 6))
bars = plt.barh(feature_names, feature_importance_normalized, color='steelblue')
plt.xlabel('Normalized Difference (Member - Non-Member)', fontsize=12)
plt.ylabel('Feature', fontsize=12)
plt.title('Feature Importance for Membership Inference', fontsize=14, weight='bold')
plt.xlim(0, 1.1)

# Add values on bars
for i, (bar, val) in enumerate(zip(bars, feature_importance_normalized)):
    plt.text(val + 0.02, i, f'{val:.3f}', va='center', fontsize=9)

plt.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
print("✓ Saved: feature_importance.png")
plt.show()

print("\n" + "=" * 60)
print("✓ Experiment Complete!")
print("=" * 60)
print("\nSummary:")
print(f"  Member datasets: {N_MEMBER_DATASETS}")
print(f"  Non-member datasets: {len(all_nonmember_datasets)}")
print(f"  GP training accuracy: {train_acc:.3f}")
print(f"  Features used: {len(feature_names)}")
print("\nTest Results:")
for label, prob in mean_probs.items():
    print(f"  {label}: {prob:.4f}")