"""
Assignment 3: RNN Memory Model
Vanilla RNN trained on Delayed Match-to-Sample task
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from scipy.cluster.hierarchy import dendrogram, linkage
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
np.random.seed(42)
torch.manual_seed(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

print("="*70)
print("RNN MEMORY MODEL - DELAYED MATCH-TO-SAMPLE")
print("="*70)

#%% DELAYED MATCH-TO-SAMPLE DATASET

class DelayedMatchToSampleDataset(Dataset):
    def __init__(self, n_trials=1000, dt=10, noise_level=0.01):
        self.n_trials = n_trials
        self.dt = dt
        self.noise_level = noise_level
        
        self.fixation_steps = int(100 / dt)
        self.sample_steps = int(200 / dt)
        self.delay_steps = int(500 / dt)
        self.probe_steps = int(200 / dt)
        self.response_steps = int(100 / dt)
        
        self.total_steps = (self.fixation_steps + self.sample_steps + 
                           self.delay_steps + self.probe_steps + 
                           self.response_steps)
        
        self.input_dim = 3
        self.output_dim = 1
        
        self.trials = self._generate_trials()
        
    def _generate_trials(self):
        trials = []
        
        for _ in range(self.n_trials):
            sample = np.random.choice([1, 2])
            probe = np.random.choice([1, 2])
            label = 1 if sample == probe else 0
            
            input_seq = np.zeros((self.total_steps, self.input_dim))
            
            t = 0
            input_seq[t:t+self.fixation_steps, 0] = 1
            t += self.fixation_steps
            
            input_seq[t:t+self.sample_steps, sample] = 1
            t += self.sample_steps
            
            input_seq[t:t+self.delay_steps, 0] = 1
            t += self.delay_steps
            
            input_seq[t:t+self.probe_steps, probe] = 1
            t += self.probe_steps
            
            input_seq[t:t+self.response_steps, 0] = 1
            
            input_seq += np.random.randn(*input_seq.shape) * self.noise_level
            
            trials.append({
                'input': input_seq,
                'label': label,
                'sample': sample,
                'probe': probe
            })
        
        return trials
    
    def __len__(self):
        return self.n_trials
    
    def __getitem__(self, idx):
        trial = self.trials[idx]
        return (
            torch.FloatTensor(trial['input']),
            torch.FloatTensor([trial['label']]),
            trial['sample'],
            trial['probe']
        )


print("\n" + "="*70)
print("PART 1: Task Design")
print("="*70)

train_dataset = DelayedMatchToSampleDataset(n_trials=2000)
val_dataset = DelayedMatchToSampleDataset(n_trials=500)
test_dataset = DelayedMatchToSampleDataset(n_trials=500)

print(f"\nDataset created:")
print(f"  Training trials: {len(train_dataset)}")
print(f"  Validation trials: {len(val_dataset)}")
print(f"  Test trials: {len(test_dataset)}")
print(f"  Trial duration: {train_dataset.total_steps * train_dataset.dt} ms")

# Visualize example trials
fig, axes = plt.subplots(4, 1, figsize=(12, 8))

for trial_idx in range(4):
    ax = axes[trial_idx]
    trial = train_dataset[trial_idx]
    input_seq = trial[0].numpy()
    label = trial[1].item()
    sample = trial[2]
    probe = trial[3]
    
    time_axis = np.arange(len(input_seq)) * train_dataset.dt
    
    ax.plot(time_axis, input_seq[:, 0], label='Fixation', linewidth=2, alpha=0.7)
    ax.plot(time_axis, input_seq[:, 1], label='Stimulus A', linewidth=2, alpha=0.7)
    ax.plot(time_axis, input_seq[:, 2], label='Stimulus B', linewidth=2, alpha=0.7)
    
    sample_name = 'A' if sample == 1 else 'B'
    probe_name = 'A' if probe == 1 else 'B'
    match_str = 'MATCH' if label == 1 else 'NON-MATCH'
    
    ax.set_ylabel('Input', fontsize=10)
    ax.set_title(f'Trial {trial_idx+1}: Sample={sample_name}, Probe={probe_name} → {match_str}',
                fontsize=11, fontweight='bold')
    ax.legend(loc='upper right', fontsize=9)
    ax.set_ylim(-0.1, 1.2)
    ax.grid(True, alpha=0.3)
    
    if trial_idx == 3:
        ax.set_xlabel('Time (ms)', fontsize=10)

plt.tight_layout()
plt.savefig('dms_example_trials.png', dpi=150, bbox_inches='tight')
plt.show()


#%% RNN MODEL

class VanillaRNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(VanillaRNN, self).__init__()
        
        self.hidden_size = hidden_size
        self.rnn = nn.RNN(input_size, hidden_size, batch_first=True, 
                         nonlinearity='tanh')
        self.fc = nn.Linear(hidden_size, output_size)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x, return_hidden=False):
        hidden_states, _ = self.rnn(x)
        final_hidden = hidden_states[:, -1, :]
        output = self.fc(final_hidden)
        output = self.sigmoid(output)
        
        if return_hidden:
            return output, hidden_states
        
        return output


print("\n" + "="*70)
print("PART 2: RNN Model")
print("="*70)

input_size = train_dataset.input_dim
hidden_size = 128
output_size = 1

model = VanillaRNN(input_size, hidden_size, output_size).to(device)

print(f"\nModel architecture:")
print(f"  Input size: {input_size}")
print(f"  Hidden size: {hidden_size}")
print(f"  Output size: {output_size}")
print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")


#%% TRAINING

def train_epoch(model, dataloader, criterion, optimizer):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for inputs, labels, _, _ in dataloader:
        inputs = inputs.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        predicted = (outputs > 0.5).float()
        correct += (predicted == labels).sum().item()
        total += labels.size(0)
    
    return total_loss / len(dataloader), correct / total


def validate(model, dataloader, criterion):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, labels, _, _ in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            predicted = (outputs > 0.5).float()
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
    
    return total_loss / len(dataloader), correct / total


print("\n" + "="*70)
print("PART 3: Training")
print("="*70)

batch_size = 32
n_epochs = 100
learning_rate = 0.001

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size)
test_loader = DataLoader(test_dataset, batch_size=batch_size)

criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

train_losses = []
train_accs = []
val_losses = []
val_accs = []

best_val_acc = 0
best_model_state = None

print(f"\nTraining for {n_epochs} epochs...")

for epoch in tqdm(range(n_epochs), desc="Training"):
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer)
    val_loss, val_acc = validate(model, val_loader, criterion)
    
    train_losses.append(train_loss)
    train_accs.append(train_acc)
    val_losses.append(val_loss)
    val_accs.append(val_acc)
    
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_model_state = model.state_dict().copy()
    
    if (epoch + 1) % 10 == 0:
        print(f"\nEpoch {epoch+1}/{n_epochs}")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc*100:.2f}%")
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc*100:.2f}%")

model.load_state_dict(best_model_state)
torch.save(best_model_state, 'best_rnn_dms_model.pth')

test_loss, test_acc = validate(model, test_loader, criterion)

print(f"\n{'='*70}")
print(f"TRAINING COMPLETE")
print(f"{'='*70}")
print(f"\nBest validation accuracy: {best_val_acc*100:.2f}%")
print(f"Test accuracy: {test_acc*100:.2f}%")

# Plot training curves
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(train_losses, label='Train Loss', linewidth=2)
ax1.plot(val_losses, label='Val Loss', linewidth=2)
ax1.set_xlabel('Epoch', fontsize=12)
ax1.set_ylabel('Loss', fontsize=12)
ax1.set_title('Training and Validation Loss', fontsize=13, fontweight='bold')
ax1.legend(fontsize=11)
ax1.grid(True, alpha=0.3)

ax2.plot(np.array(train_accs)*100, label='Train Accuracy', linewidth=2)
ax2.plot(np.array(val_accs)*100, label='Val Accuracy', linewidth=2)
ax2.axhline(y=90, color='red', linestyle='--', linewidth=2, label='90% threshold')
ax2.set_xlabel('Epoch', fontsize=12)
ax2.set_ylabel('Accuracy (%)', fontsize=12)
ax2.set_title('Training and Validation Accuracy', fontsize=13, fontweight='bold')
ax2.legend(fontsize=11)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('rnn_training_curves.png', dpi=150, bbox_inches='tight')
plt.show()


#%% HIDDEN STATE ANALYSIS

print("\n" + "="*70)
print("PART 4: Hidden State Dynamics Analysis")
print("="*70)

def extract_hidden_states(model, dataset, n_trials=200):
    model.eval()
    
    hidden_states_all = []
    labels_all = []
    samples_all = []
    probes_all = []
    
    with torch.no_grad():
        for i in range(min(n_trials, len(dataset))):
            inputs, label, sample, probe = dataset[i]
            inputs = inputs.unsqueeze(0).to(device)
            
            _, hidden = model(inputs, return_hidden=True)
            hidden = hidden.squeeze(0).cpu().numpy()
            
            hidden_states_all.append(hidden)
            labels_all.append(label.item())
            samples_all.append(sample)
            probes_all.append(probe)
    
    return np.array(hidden_states_all), labels_all, samples_all, probes_all


print("\nExtracting hidden states...")
hidden_states, labels, samples, probes = extract_hidden_states(model, test_dataset, n_trials=200)

print(f"✓ Extracted hidden states")
print(f"  Shape: {hidden_states.shape}")

# Apply PCA
print("\nApplying PCA...")

n_trials, n_timesteps, hidden_dim = hidden_states.shape
hidden_flat = hidden_states.reshape(-1, hidden_dim)

pca = PCA(n_components=3)
hidden_pca = pca.fit_transform(hidden_flat)
hidden_pca = hidden_pca.reshape(n_trials, n_timesteps, 3)

print(f"✓ PCA complete")
print(f"  Explained variance: {pca.explained_variance_ratio_[:3]}")
print(f"  Cumulative: {np.sum(pca.explained_variance_ratio_[:3])*100:.1f}%")


#%% VISUALIZE TRAJECTORIES

print("\nVisualizing trajectories...")

match_trials = [i for i, l in enumerate(labels) if l == 1]
nonmatch_trials = [i for i, l in enumerate(labels) if l == 0]

fixation_end = train_dataset.fixation_steps
sample_end = fixation_end + train_dataset.sample_steps
delay_end = sample_end + train_dataset.delay_steps
probe_end = delay_end + train_dataset.probe_steps

# 3D trajectories
fig = plt.figure(figsize=(15, 5))

ax1 = fig.add_subplot(131, projection='3d')
for trial_idx in match_trials[:20]:
    traj = hidden_pca[trial_idx]
    ax1.plot(traj[:, 0], traj[:, 1], traj[:, 2], 
            color='red', alpha=0.3, linewidth=1)
    ax1.scatter(traj[0, 0], traj[0, 1], traj[0, 2], 
               color='green', s=50, marker='o')
    ax1.scatter(traj[-1, 0], traj[-1, 1], traj[-1, 2], 
               color='blue', s=50, marker='s')

ax1.set_xlabel('PC1', fontsize=10)
ax1.set_ylabel('PC2', fontsize=10)
ax1.set_zlabel('PC3', fontsize=10)
ax1.set_title('Match Trials', fontsize=12, fontweight='bold', color='red')

ax2 = fig.add_subplot(132, projection='3d')
for trial_idx in nonmatch_trials[:20]:
    traj = hidden_pca[trial_idx]
    ax2.plot(traj[:, 0], traj[:, 1], traj[:, 2], 
            color='blue', alpha=0.3, linewidth=1)
    ax2.scatter(traj[0, 0], traj[0, 1], traj[0, 2], 
               color='green', s=50, marker='o')
    ax2.scatter(traj[-1, 0], traj[-1, 1], traj[-1, 2], 
               color='blue', s=50, marker='s')

ax2.set_xlabel('PC1', fontsize=10)
ax2.set_ylabel('PC2', fontsize=10)
ax2.set_zlabel('PC3', fontsize=10)
ax2.set_title('Non-Match Trials', fontsize=12, fontweight='bold', color='blue')

ax3 = fig.add_subplot(133, projection='3d')
for trial_idx in match_trials[:10]:
    traj = hidden_pca[trial_idx]
    ax3.plot(traj[:, 0], traj[:, 1], traj[:, 2], 
            color='red', alpha=0.3, linewidth=1, label='Match' if trial_idx == match_trials[0] else '')

for trial_idx in nonmatch_trials[:10]:
    traj = hidden_pca[trial_idx]
    ax3.plot(traj[:, 0], traj[:, 1], traj[:, 2], 
            color='blue', alpha=0.3, linewidth=1, label='Non-match' if trial_idx == nonmatch_trials[0] else '')

ax3.set_xlabel('PC1', fontsize=10)
ax3.set_ylabel('PC2', fontsize=10)
ax3.set_zlabel('PC3', fontsize=10)
ax3.set_title('Combined', fontsize=12, fontweight='bold')
ax3.legend()

plt.suptitle('Hidden State Trajectories (3D PCA)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('rnn_trajectories_3d.png', dpi=150, bbox_inches='tight')
plt.show()


# Delay period analysis
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

ax = axes[0, 0]
for trial_idx in match_trials[:30]:
    traj = hidden_pca[trial_idx, sample_end:delay_end, :]
    ax.plot(traj[:, 0], traj[:, 1], color='red', alpha=0.2, linewidth=1)
    ax.scatter(traj[0, 0], traj[0, 1], color='red', s=30, alpha=0.5)

for trial_idx in nonmatch_trials[:30]:
    traj = hidden_pca[trial_idx, sample_end:delay_end, :]
    ax.plot(traj[:, 0], traj[:, 1], color='blue', alpha=0.2, linewidth=1)
    ax.scatter(traj[0, 0], traj[0, 1], color='blue', s=30, alpha=0.5)

ax.set_xlabel('PC1', fontsize=11)
ax.set_ylabel('PC2', fontsize=11)
ax.set_title('Delay Period: PC1 vs PC2', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3)

ax = axes[0, 1]
time_axis = np.arange(n_timesteps) * train_dataset.dt

for trial_idx in match_trials[:30]:
    ax.plot(time_axis, hidden_pca[trial_idx, :, 0], 
           color='red', alpha=0.2, linewidth=1)

for trial_idx in nonmatch_trials[:30]:
    ax.plot(time_axis, hidden_pca[trial_idx, :, 0], 
           color='blue', alpha=0.2, linewidth=1)

ax.axvspan(sample_end*train_dataset.dt, delay_end*train_dataset.dt, 
          alpha=0.2, color='yellow', label='Delay period')
ax.set_xlabel('Time (ms)', fontsize=11)
ax.set_ylabel('PC1', fontsize=11)
ax.set_title('PC1 Over Time', fontsize=12, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)

ax = axes[1, 0]
match_delay = hidden_pca[match_trials, sample_end:delay_end, :2].reshape(-1, 2)
nonmatch_delay = hidden_pca[nonmatch_trials, sample_end:delay_end, :2].reshape(-1, 2)

ax.hexbin(match_delay[:, 0], match_delay[:, 1], 
         gridsize=30, cmap='Reds', alpha=0.6, label='Match')
ax.hexbin(nonmatch_delay[:, 0], nonmatch_delay[:, 1], 
         gridsize=30, cmap='Blues', alpha=0.6, label='Non-match')

ax.set_xlabel('PC1', fontsize=11)
ax.set_ylabel('PC2', fontsize=11)
ax.set_title('State Space Density (Delay Period)', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3)

ax = axes[1, 1]
match_var = np.var(hidden_pca[match_trials, :, 0], axis=0)
nonmatch_var = np.var(hidden_pca[nonmatch_trials, :, 0], axis=0)

ax.plot(time_axis, match_var, color='red', linewidth=2, label='Match')
ax.plot(time_axis, nonmatch_var, color='blue', linewidth=2, label='Non-match')
ax.axvspan(sample_end*train_dataset.dt, delay_end*train_dataset.dt, 
          alpha=0.2, color='yellow')
ax.set_xlabel('Time (ms)', fontsize=11)
ax.set_ylabel('Variance', fontsize=11)
ax.set_title('PC1 Variance Over Time', fontsize=12, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('rnn_delay_analysis.png', dpi=150, bbox_inches='tight')
plt.show()


#%% ATTRACTOR DYNAMICS ANALYSIS

print("\n" + "="*70)
print("PART 6: Attractor Dynamics Analysis")
print("="*70)

def compute_state_stability(hidden_states, time_window):
    n_trials = len(hidden_states)
    stabilities = []
    
    for trial in range(n_trials):
        states = hidden_states[trial, time_window, :]
        dists = []
        for t in range(len(states)-1):
            dist = np.linalg.norm(states[t+1] - states[t])
            dists.append(dist)
        stabilities.append(np.mean(dists))
    
    return stabilities


print("\nComputing state stability...")

fixation_stability = compute_state_stability(hidden_states, range(0, fixation_end))
sample_stability = compute_state_stability(hidden_states, range(fixation_end, sample_end))
delay_stability = compute_state_stability(hidden_states, range(sample_end, delay_end))
probe_stability = compute_state_stability(hidden_states, range(delay_end, probe_end))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.boxplot([fixation_stability, sample_stability, delay_stability, probe_stability],
           labels=['Fixation', 'Sample', 'Delay', 'Probe'],
           patch_artist=True,
           boxprops=dict(facecolor='lightblue', alpha=0.7))
ax1.set_ylabel('State Stability\n(mean consecutive distance)', fontsize=11)
ax1.set_title('Neural State Stability by Task Period', fontsize=12, fontweight='bold')
ax1.grid(True, alpha=0.3, axis='y')

speeds = []
for trial in range(len(hidden_states)):
    trial_speed = []
    for t in range(n_timesteps-1):
        dist = np.linalg.norm(hidden_states[trial, t+1] - hidden_states[trial, t])
        trial_speed.append(dist)
    speeds.append(trial_speed)

speeds = np.array(speeds)
mean_speed = np.mean(speeds, axis=0)
sem_speed = np.std(speeds, axis=0) / np.sqrt(len(speeds))

time_axis_speed = np.arange(len(mean_speed)) * train_dataset.dt

ax2.plot(time_axis_speed, mean_speed, linewidth=2, color='purple')
ax2.fill_between(time_axis_speed, mean_speed - sem_speed, mean_speed + sem_speed,
                alpha=0.3, color='purple')
ax2.axvspan(sample_end*train_dataset.dt, delay_end*train_dataset.dt,
           alpha=0.2, color='yellow', label='Delay period')
ax2.set_xlabel('Time (ms)', fontsize=11)
ax2.set_ylabel('State Speed', fontsize=11)
ax2.set_title('Neural State Dynamics Speed', fontsize=12, fontweight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('rnn_attractor_analysis.png', dpi=150, bbox_inches='tight')
plt.show()

print(f"\n✓ Stability analysis complete")
print(f"  Mean delay stability: {np.mean(delay_stability):.4f}")
print(f"  Delay vs sample ratio: {np.mean(delay_stability)/np.mean(sample_stability):.2f}")


#%% COMPARISON WITH HOPFIELD NETWORK

print("\n" + "="*70)
print("PART 7: Comparison with Hopfield-like Dynamics")
print("="*70)

def compute_fixed_points(hidden_states, time_window, n_clusters=4):
    delay_states = hidden_states[:, time_window, :].reshape(-1, hidden_dim)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    labels = kmeans.fit_predict(delay_states)
    centers = kmeans.cluster_centers_
    return centers, labels


print("\nIdentifying potential fixed points...")

delay_range = range(sample_end, delay_end)
fixed_points, cluster_labels = compute_fixed_points(hidden_states, delay_range, n_clusters=4)

print(f"✓ Found {len(fixed_points)} potential fixed points")

fixed_points_pca = pca.transform(fixed_points)

fig = plt.figure(figsize=(15, 5))

ax1 = fig.add_subplot(131, projection='3d')

for trial_idx in range(30):
    traj = hidden_pca[trial_idx, delay_range, :]
    color = 'red' if labels[trial_idx] == 1 else 'blue'
    ax1.plot(traj[:, 0], traj[:, 1], traj[:, 2], 
            color=color, alpha=0.2, linewidth=1)

ax1.scatter(fixed_points_pca[:, 0], fixed_points_pca[:, 1], fixed_points_pca[:, 2],
           s=200, c='black', marker='*', edgecolors='yellow', linewidths=2,
           label='Potential fixed points')

ax1.set_xlabel('PC1', fontsize=10)
ax1.set_ylabel('PC2', fontsize=10)
ax1.set_zlabel('PC3', fontsize=10)
ax1.set_title('Fixed Points in State Space', fontsize=12, fontweight='bold')
ax1.legend()

ax2 = fig.add_subplot(132)
for trial_idx in range(50):
    traj = hidden_pca[trial_idx, delay_range, :2]
    color = 'red' if labels[trial_idx] == 1 else 'blue'
    ax2.plot(traj[:, 0], traj[:, 1], color=color, alpha=0.2, linewidth=1)

ax2.scatter(fixed_points_pca[:, 0], fixed_points_pca[:, 1],
           s=200, c='black', marker='*', edgecolors='yellow', linewidths=2)

ax2.set_xlabel('PC1', fontsize=11)
ax2.set_ylabel('PC2', fontsize=11)
ax2.set_title('PC1 vs PC2', fontsize=12, fontweight='bold')
ax2.grid(True, alpha=0.3)

ax3 = fig.add_subplot(133)

distances_to_fps = []
for trial in range(len(hidden_states)):
    trial_dists = []
    for t in range(n_timesteps):
        state = hidden_states[trial, t, :]
        dists = [np.linalg.norm(state - fp) for fp in fixed_points]
        trial_dists.append(min(dists))
    distances_to_fps.append(trial_dists)

distances_to_fps = np.array(distances_to_fps)
mean_dist = np.mean(distances_to_fps, axis=0)

ax3.plot(time_axis, mean_dist, linewidth=2, color='purple')
ax3.axvspan(sample_end*train_dataset.dt, delay_end*train_dataset.dt,
           alpha=0.2, color='yellow', label='Delay period')
ax3.set_xlabel('Time (ms)', fontsize=11)
ax3.set_ylabel('Distance to Nearest Fixed Point', fontsize=11)
ax3.set_title('Attraction to Fixed Points', fontsize=12, fontweight='bold')
ax3.legend()
ax3.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('rnn_hopfield_comparison.png', dpi=150, bbox_inches='tight')
plt.show()


#%% BONUS - REPRESENTATIONAL DISSIMILARITY MATRIX

print("\n" + "="*70)
print("PART 8: BONUS - Representational Dissimilarity Matrix")
print("="*70)

def compute_rdm(hidden_states, conditions):
    unique_conditions = sorted(set(conditions))
    n_conditions = len(unique_conditions)
    
    condition_representations = []
    for cond in unique_conditions:
        cond_trials = [i for i, c in enumerate(conditions) if c == cond]
        cond_mean = np.mean(hidden_states[cond_trials], axis=0)
        cond_mean_flat = cond_mean.flatten()
        condition_representations.append(cond_mean_flat)
    
    condition_representations = np.array(condition_representations)
    rdm = 1 - np.corrcoef(condition_representations)
    
    return rdm, unique_conditions


conditions = [(samples[i], probes[i]) for i in range(len(samples))]

print("\nComputing RDM...")
rdm, unique_conditions = compute_rdm(hidden_states, conditions)

print(f"✓ RDM computed")
print(f"  Conditions: {unique_conditions}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

im = ax1.imshow(rdm, cmap='viridis', aspect='auto')
ax1.set_xticks(range(len(unique_conditions)))
ax1.set_yticks(range(len(unique_conditions)))
condition_labels = [f"S{s}P{p}" for s, p in unique_conditions]
ax1.set_xticklabels(condition_labels, rotation=45)
ax1.set_yticklabels(condition_labels)
ax1.set_title('Representational Dissimilarity Matrix', 
             fontsize=12, fontweight='bold')
plt.colorbar(im, ax=ax1, label='Dissimilarity (1-r)')

linkage_matrix = linkage(rdm, method='average')
dendrogram(linkage_matrix, labels=condition_labels, ax=ax2)
ax2.set_title('Hierarchical Clustering of Conditions',
             fontsize=12, fontweight='bold')
ax2.set_xlabel('Condition', fontsize=11)
ax2.set_ylabel('Dissimilarity', fontsize=11)

plt.tight_layout()
plt.savefig('rnn_rdm_analysis.png', dpi=150, bbox_inches='tight')
plt.show()


#%% SUMMARY

print("\n" + "="*70)
print("ANALYSIS SUMMARY")
print("="*70)

print(f"\nModel Performance:")
print(f"  Test accuracy: {test_acc*100:.2f}%")
print(f"  Target achieved: {'YES' if test_acc >= 0.9 else 'NO'} (≥90%)")

print(f"\nHidden State Analysis:")
print(f"  Hidden dimension: {hidden_dim}")
print(f"  PCA variance explained (3 PCs): {np.sum(pca.explained_variance_ratio_[:3])*100:.1f}%")

print(f"\nState Stability:")
print(f"  Fixation: {np.mean(fixation_stability):.4f}")
print(f"  Sample: {np.mean(sample_stability):.4f}")
print(f"  Delay: {np.mean(delay_stability):.4f}")
print(f"  Probe: {np.mean(probe_stability):.4f}")

print(f"\nAttractor Properties:")
print(f"  Fixed points: {len(fixed_points)}")
print(f"  Delay stability ratio: {np.mean(delay_stability)/np.mean(sample_stability):.2f}")

print(f"\nRDM Analysis:")
print(f"  Conditions: {len(unique_conditions)}")
print(f"  Mean dissimilarity: {np.mean(rdm[np.triu_indices_from(rdm, k=1)]):.3f}")

print("\n" + "="*70)
print("ALL ANALYSES COMPLETE")
print("="*70)
