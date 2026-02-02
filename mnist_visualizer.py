import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from PIL import Image
import io

# Set page config
st.set_page_config(
    page_title="MNIST Softmax Regression Visualizer",
    page_icon="✍️",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1e3a8a;
        text-align: center;
        margin-bottom: 1rem;
        font-weight: 600;
    }
    .section-header {
        font-size: 1.5rem;
        color: #1e3a8a;
        margin-bottom: 1rem;
        font-weight: 500;
    }
    .metric-card {
        background: linear-gradient(135deg, #3b82f6 0%, #1e40af 100%);
        padding: 1.5rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .project-description {
        background: linear-gradient(135deg, #f8fafc 0%, #e2e8f0 100%);
        padding: 2rem;
        border-radius: 12px;
        border-left: 4px solid #3b82f6;
        margin-bottom: 2rem;
    }
    .feature-box {
        background: white;
        padding: 1.5rem;
        border-radius: 8px;
        border: 1px solid #e2e8f0;
        margin-bottom: 1rem;
    }
    .nav-button {
        background: #3b82f6;
        color: white;
        border: none;
        padding: 0.5rem 1rem;
        border-radius: 6px;
        cursor: pointer;
        margin: 0.25rem;
    }
    .nav-button:hover {
        background: #1e40af;
    }
    .tab-content {
        padding: 1rem 0;
    }
    .info-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
        gap: 1rem;
        margin: 1rem 0;
    }
    .concept-card {
        background: #f8fafc;
        border-left: 3px solid #3b82f6;
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 0 8px 8px 0;
    }
</style>
""", unsafe_allow_html=True)

# Model Definition
class SoftmaxRegression(nn.Module):
    def __init__(self, input_size=784, num_classes=10):
        super(SoftmaxRegression, self).__init__()
        self.layer = nn.Linear(in_features=input_size, out_features=num_classes)
    
    def forward(self, x):
        out = self.layer(x)
        return out

# Function to load and train the model
@st.cache_resource
def load_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SoftmaxRegression(input_size=784, num_classes=10).to(device)
    
    # Load dataset
    transform = transforms.ToTensor()
    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    
    train_loader = DataLoader(dataset=train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(dataset=test_dataset, batch_size=64, shuffle=False)
    
    return model, train_loader, test_loader, device

@st.cache_resource
def train_model(_model, _train_loader, _device, num_epochs=3):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(_model.parameters(), lr=0.001)
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    total_batches = len(_train_loader) * num_epochs
    current_batch = 0
    
    for epoch in range(num_epochs):
        for batch_idx, (data, targets) in enumerate(_train_loader):
            data = data.to(_device)
            targets = targets.to(_device)
            data = data.reshape(data.shape[0], -1)
            
            # Forward pass
            scores = _model(data)
            loss = criterion(scores, targets)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            current_batch += 1
            progress = current_batch / total_batches
            progress_bar.progress(progress)
            status_text.text(f'Epoch {epoch+1}/{num_epochs}, Batch {batch_idx+1}, Loss: {loss.item():.4f}')
    
    status_text.text("Training Complete!")
    return _model

def check_accuracy(loader, model, device):
    num_correct = 0
    num_samples = 0
    
    model.eval()
    with torch.no_grad():
        for data, targets in loader:
            data = data.to(device)
            targets = targets.to(device)
            data = data.reshape(data.shape[0], -1)
            
            scores = model(data)
            _, preds = scores.max(1)
            
            num_correct += (preds == targets).sum()
            num_samples += preds.size(0)
    
    return float(num_correct) / float(num_samples)

def visualize_weights(model):
    weights = model.state_dict()['layer.weight'].cpu().numpy()
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    fig.suptitle('Weight Visualization for Each Digit', fontsize=16)
    
    for i, ax in enumerate(axes.flat):
        weight_matrix = weights[i].reshape(28, 28)
        im = ax.imshow(weight_matrix, cmap='gray', vmin=weights.min(), vmax=weights.max())
        ax.set_title(f'Digit {i}')
        ax.axis('off')
    
    plt.tight_layout()
    return fig

def predict_image(model, image, device):
    model.eval()
    with torch.no_grad():
        image = image.to(device)
        image = image.reshape(1, -1)
        scores = model(image)
        probabilities = F.softmax(scores, dim=1)
        prediction = scores.argmax(dim=1)
        return prediction.item(), probabilities.cpu().numpy()[0]

def main():
    # Header
    st.markdown('<h1 class="main-header">MNIST Softmax Regression Visualizer</h1>', unsafe_allow_html=True)
    
    # Project Description Section
    st.markdown('<h2 class="section-header">Project Overview</h2>', unsafe_allow_html=True)
    
    # Main description in clean columns
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.markdown("""
        <div class="feature-box">
            <h3>📖 Project Objective</h3>
            <p>An interactive educational platform demonstrating handwritten digit classification using a Softmax Regression model on the MNIST dataset. 
            This visualization tool provides deep insights into how neural networks learn to recognize patterns in digital images.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3>🎯 Quick Stats</h3>
            <p><strong>Model Type:</strong> Softmax Regression</p>
            <p><strong>Accuracy:</strong> ~85%</p>
            <p><strong>Training Time:</strong> ~2 minutes</p>
            <p><strong>Dataset:</strong> MNIST</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Technical specifications in tabs for better organization
    # Technical specifications in tabs for better organization
    tab1, tab2, tab3 = st.tabs(["🏗️ Architecture", "📊 Dataset Specs", "🧠 Key Concepts"])
    
    # --- TAB 1: ARCHITECTURE ---
    with tab1:
        st.subheader("🛠️ Model Configuration")
        
        # Row 1: Key Training Metrics
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Optimizer", "SGD", help="Stochastic Gradient Descent")
        m2.metric("Learning Rate", "0.001")
        m3.metric("Epochs", "3")
        m4.metric("Batch Size", "64")
        
        st.divider()
        
        # Row 2: Visual Architecture Flow
        c1, c2, c3 = st.columns([1, 0.2, 1])
        
        with c1:
            st.info("⬇️ **Input Layer (Features)**")
            st.markdown("""
            - **Neurons:** 784
            - **Shape:** $28 \\times 28$ pixels
            - **Type:** Flattened Vector
            """)
            
        with c2:
            st.markdown("<div style='text-align: center; font-size: 2.5rem; padding-top: 20px; color: #cbd5e1;'>➞</div>", unsafe_allow_html=True)
            
        with c3:
            st.success("⬇️ **Output Layer (Classes)**")
            st.markdown("""
            - **Neurons:** 10
            - **Activation:** Softmax
            - **Target:** Digits $0-9$
            """)
        
        # Footer: Parameter Calculation
        st.caption("ℹ️ **Total Parameters Calculation:** $(784 \\times 10) \\text{ weights} + 10 \\text{ biases} = 7,850 \\text{ trainable params}$")
    
    # --- TAB 2: DATASET ---
    with tab2:
        st.subheader("📁 MNIST Dataset Overview")
        
        # Row 1: Specs using Containers (Clean Card UI)
        col1, col2, col3 = st.columns(3)
        
        with col1:
            with st.container(border=True):
                st.markdown("##### 📸 Image Specs")
                st.markdown("**Size:** $28 \\times 28$ px")
                st.markdown("**Channel:** Grayscale (1)")
        
        with col2:
            with st.container(border=True):
                st.markdown("##### 🎯 Classes")
                st.markdown("**Count:** 10 digits")
                st.markdown("**Range:** $0$ through $9$")
                
        with col3:
            with st.container(border=True):
                st.markdown("##### 📏 Volume")
                st.markdown("**Total:** 70,000 images")
                st.markdown("**Split:** 60k Train / 10k Test")

        st.markdown("#### 🔄 Data Processing Pipeline")
        
        # Row 2: Pipeline Steps
        p1, p2, p3 = st.columns(3)
        p1.warning("1. Normalization")
        p1.caption("Pixel values scaled to $[0, 1]$")
        
        p2.warning("2. Flattening")
        p2.caption("2D Matrix $\\to$ 1D Vector")
        
        p3.warning("3. Splitting")
        p3.caption("Train (85.7%) / Test (14.3%)")
    
    # --- TAB 3: CONCEPTS ---
    with tab3:
        st.subheader("💡 Theoretical Foundations")
        
        # Using Expanders to prevent "Wall of Text"
        with st.expander("🔄 Softmax Function", expanded=True):
            st.markdown(r"""
            Converts raw model outputs (logits) into a probability distribution.
            $$
            \sigma(z)_i = \frac{e^{z_i}}{\sum_{j=1}^K e^{z_j}}
            $$
            *Ensures all outputs sum to 1.0 and are non-negative.*
            """)
            
        with st.expander("📉 Cross-Entropy Loss"):
            st.markdown("""
            Calculates the difference between the predicted probability distribution and the actual label (one-hot encoded).
            *The goal of training is to minimize this value.*
            """)
            
        with st.expander("⬇️ Gradient Descent"):
            st.markdown("""
            An optimization algorithm that iteratively adjusts the weights to minimize the loss function.
            *Think of it as walking down a hill to find the lowest point.*
            """)

        with st.expander("👁️ Weight Visualization"):
            st.markdown("""
            In a single-layer model, the weights connected to a specific output neuron effectively form a "template" for that digit. 
            By reshaping weights back to 28x28, we can see what the model "looks for".
            """)
            
        st.info("🎓 **Educational Value:** This project bridges the gap between theory and practice, visualizing how mathematical operations translate to pattern recognition.")
    
    # Quick Navigation
    st.markdown('<h3>Quick Navigation</h3>', unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        if st.button("Model Architecture"):
            st.session_state.scroll_to = "architecture"
    with col2:
        if st.button("Weight Visualization"):
            st.session_state.scroll_to = "weights"
    with col3:
        if st.button("Performance"):
            st.session_state.scroll_to = "performance"
    with col4:
        if st.button("Predictions"):
            st.session_state.scroll_to = "predictions"
    
    st.markdown("---")
    
    # Sidebar
    st.sidebar.markdown('<h2 class="section-header">System Controls</h2>', unsafe_allow_html=True)
    
    # Initialize session state
    if 'model' not in st.session_state:
        st.session_state.model = None
        st.session_state.trained = False
        st.session_state.train_loader = None
        st.session_state.test_loader = None
        st.session_state.device = None
    
    # Load model and data
    if st.sidebar.button("Load Model & Data", type="primary"):
        with st.spinner("Loading model and dataset..."):
            model, train_loader, test_loader, device = load_model()
            st.session_state.model = model
            st.session_state.train_loader = train_loader
            st.session_state.test_loader = test_loader
            st.session_state.device = device
            st.sidebar.success("Model and data loaded successfully!")
    
    # Training controls
    if st.session_state.model is not None and not st.session_state.trained:
        if st.sidebar.button("Train Model", type="primary"):
            with st.spinner("Training model..."):
                st.session_state.model = train_model(
                    st.session_state.model, 
                    st.session_state.train_loader, 
                    st.session_state.device
                )
                st.session_state.trained = True
                st.sidebar.success("Model trained successfully!")
    
    # Main content
    if st.session_state.model is not None:
        # Model Architecture Section
        st.markdown('<h2 id="architecture" class="section-header">Model Architecture</h2>', unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown('<div class="metric-card"><h3>Input Size</h3><p>784 pixels</p><p>(28×28)</p></div>', unsafe_allow_html=True)
        with col2:
            st.markdown('<div class="metric-card"><h3>Output Classes</h3><p>10 digits</p><p>(0-9)</p></div>', unsafe_allow_html=True)
        with col3:
            st.markdown('<div class="metric-card"><h3>Parameters</h3><p>7,850 total</p><p>trainable</p></div>', unsafe_allow_html=True)
        
        # Model summary
        with st.expander("View Model Code"):
            st.code("""
class SoftmaxRegression(nn.Module):
    def __init__(self, input_size=784, num_classes=10):
        super(SoftmaxRegression, self).__init__()
        self.layer = nn.Linear(in_features=784, out_features=10)
    
    def forward(self, x):
        out = self.layer(x)
        return out
            """)
        
        # Weight Visualization
        st.markdown('<h2 id="weights" class="section-header">Weight Visualization</h2>', unsafe_allow_html=True)
        
        st.markdown("""
        <div class="feature-box">
            <h4>Understanding Weight Matrices</h4>
            <p>Each weight matrix represents the pattern that a specific digit neuron has learned to recognize. 
            The visualization shows the 784 weights for each output neuron reshaped into 28×28 images. 
            Brighter regions indicate stronger positive weights, while darker regions indicate negative weights.</p>
        </div>
        """, unsafe_allow_html=True)
        
        fig = visualize_weights(st.session_state.model)
        st.pyplot(fig)
        plt.close()
        
        # Accuracy Evaluation
        if st.session_state.trained:
            st.markdown('<h2 id="performance" class="section-header">Model Performance</h2>', unsafe_allow_html=True)
            
            col1, col2 = st.columns(2)
            
            with col1:
                with st.spinner("Evaluating on training set..."):
                    train_acc = check_accuracy(st.session_state.train_loader, st.session_state.model, st.session_state.device)
                    st.metric("Training Accuracy", f"{train_acc:.4f}")
            
            with col2:
                with st.spinner("Evaluating on test set..."):
                    test_acc = check_accuracy(st.session_state.test_loader, st.session_state.model, st.session_state.device)
                    st.metric("Test Accuracy", f"{test_acc:.4f}")
        
        # Interactive Prediction
        st.markdown('<h2 id="predictions" class="section-header">Interactive Predictions</h2>', unsafe_allow_html=True)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("Sample Images")
            
            # Load test dataset for sampling
            test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transforms.ToTensor())
            
            sample_idx = st.slider("Select sample index", 0, len(test_dataset)-1, 100)
            
            image, label = test_dataset[sample_idx]
            
            fig, ax = plt.subplots(1, 1, figsize=(4, 4))
            ax.imshow(image.squeeze(), cmap='gray')
            ax.set_title(f'True Label: {label}')
            ax.axis('off')
            st.pyplot(fig)
            plt.close()
            
            if st.button("Predict This Image", type="primary"):
                with st.spinner("Making prediction..."):
                    prediction, probabilities = predict_image(st.session_state.model, image, st.session_state.device)
                    
                    with col2:
                        st.subheader("Prediction Results")
                        
                        # Display prediction
                        if prediction == label:
                            st.success(f"Correct Prediction: {prediction}")
                        else:
                            st.error(f"Wrong Prediction: {prediction} (True: {label})")
                        
                        # Probability distribution
                        fig, ax = plt.subplots(1, 1, figsize=(8, 4))
                        bars = ax.bar(range(10), probabilities, color=['#FF6B6B' if i == prediction else '#4ECDC4' for i in range(10)])
                        ax.set_xlabel('Digit')
                        ax.set_ylabel('Probability')
                        ax.set_title('Prediction Probabilities')
                        ax.set_xticks(range(10))
                        
                        # Add value labels on bars
                        for bar, prob in zip(bars, probabilities):
                            height = bar.get_height()
                            ax.text(bar.get_x() + bar.get_width()/2., height,
                                   f'{prob:.3f}', ha='center', va='bottom')
                        
                        st.pyplot(fig)
                        plt.close()
        
        # Upload custom image
        st.markdown('<h2 class="section-header">Custom Image Upload</h2>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader("Upload a handwritten digit image (28x28, grayscale)", type=['png', 'jpg', 'jpeg'])
        
        if uploaded_file is not None:
            try:
                # Process uploaded image
                image = Image.open(uploaded_file).convert('L').resize((28, 28))
                image_tensor = transforms.ToTensor()(image)
                
                col1, col2 = st.columns([1, 1])
                
                with col1:
                    st.image(image, caption="Uploaded Image", width=200)
                
                with col2:
                    if st.button("Predict Uploaded Image", type="primary"):
                        with st.spinner("Making prediction..."):
                            prediction, probabilities = predict_image(st.session_state.model, image_tensor, st.session_state.device)
                            
                            st.subheader(f"Predicted Digit: {prediction}")
                            
                            # Probability distribution
                            fig, ax = plt.subplots(1, 1, figsize=(6, 3))
                            bars = ax.bar(range(10), probabilities, color=['#FF6B6B' if i == prediction else '#4ECDC4' for i in range(10)])
                            ax.set_xlabel('Digit')
                            ax.set_ylabel('Probability')
                            ax.set_title('Prediction Probabilities')
                            ax.set_xticks(range(10))
                            
                            # Add value labels on bars
                            for bar, prob in zip(bars, probabilities):
                                height = bar.get_height()
                                ax.text(bar.get_x() + bar.get_width()/2., height,
                                       f'{prob:.3f}', ha='center', va='bottom')
                            
                            st.pyplot(fig)
                            plt.close()
            
            except Exception as e:
                st.error(f"Error processing image: {str(e)}")
    
    else:
        st.info("Use the sidebar to load the model and data to get started!")
        
        # Display sample MNIST images to show what the dataset looks like
        st.markdown('<h2 class="section-header">MNIST Dataset Preview</h2>', unsafe_allow_html=True)
        st.write("The MNIST dataset contains handwritten digits from 0 to 9:")
        
        # Load and display sample images
        try:
            dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())
            fig, axes = plt.subplots(2, 5, figsize=(12, 5))
            fig.suptitle('Sample MNIST Digits', fontsize=16)
            
            for i, ax in enumerate(axes.flat):
                image, label = dataset[i]
                ax.imshow(image.squeeze(), cmap='gray')
                ax.set_title(f'Label: {label}')
                ax.axis('off')
            
            st.pyplot(fig)
            plt.close()
        except:
            st.warning("Unable to load preview images. Please click 'Load Model & Data' first.")
    
    # Professional Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #6b7280; margin-top: 2rem; padding: 1rem; border-top: 1px solid #e5e7eb;'>
        <p><strong>MNIST Softmax Regression Visualizer</strong></p>
        <p>Educational tool for understanding machine learning concepts through interactive visualization</p>
        <p style='font-size: 0.85rem;'>Built with Streamlit, PyTorch, and matplotlib</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()