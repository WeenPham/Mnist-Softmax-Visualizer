# MNIST Softmax Visualizer

Interactive educational web app demonstrating handwritten digit classification using softmax regression on the MNIST dataset. Features real-time training visualization, weight pattern analysis, and custom image prediction with probability distributions.

![Python](https://img.shields.io/badge/Python-3.7%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-orange)
![License](https://img.shields.io/badge/License-MIT-green)

## 🚀 Features

- **🧠 Real-time Training**: Watch the model learn with live loss tracking and progress bars
- **📊 Weight Visualization**: See what patterns each digit neuron has learned to recognize
- **🎯 Interactive Testing**: Test on MNIST samples with probability distributions
- **📤 Custom Upload**: Upload your own handwritten digit images for prediction
- **📈 Performance Metrics**: Compare training vs test accuracy in real-time
- **💡 Educational Content**: Learn about softmax function, cross-entropy loss, and gradient descent

## 🛠️ Quick Start

### Prerequisites
- Python 3.7 or higher
- pip package manager

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/WeenPham/Mnist-Softmax-Visualizer.git
cd Mnist-Softmax-Visualizer
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Run the application**
```bash
streamlit run mnist_visualizer.py
```

4. **Open your browser** to `http://localhost:8501`

### Usage Instructions

1. **Load Model & Data** - Click the button in the sidebar to initialize
2. **Train Model** - Watch the training progress with real-time updates
3. **Explore Visualizations** - Check weight patterns and performance metrics
4. **Test Predictions** - Use sample images or upload your own digits

## 📋 Requirements

```
streamlit>=1.28.0
torch>=2.0.0
torchvision>=0.15.0
matplotlib>=3.7.0
numpy>=1.24.0
Pillow>=10.0.0
```

## 🏗️ Architecture

**Model**: Single-layer Softmax Regression
- **Input**: 784 features (28×28 flattened pixels)
- **Output**: 10 classes (digits 0-9)
- **Parameters**: 7,850 trainable weights + biases
- **Accuracy**: ~85% on test set

**Training Configuration**:
- Optimizer: SGD (Learning Rate: 0.001)
- Epochs: 3
- Batch Size: 64
- Loss Function: Cross-Entropy Loss

## 📁 Project Structure

```
Mnist-Softmax-Visualizer/
├── mnist_visualizer.py    # Main Streamlit application
├── requirements.txt       # Python dependencies
├── README.md             # Project documentation
└── data/                 # MNIST dataset (auto-downloaded)
    └── MNIST/
        └── raw/           # Dataset files
```

## 🎓 Educational Value

This project demonstrates key machine learning concepts:

- **Softmax Function**: Converting logits to probability distributions
- **Cross-Entropy Loss**: Measuring prediction vs actual difference
- **Gradient Descent**: Optimization through iterative weight adjustment
- **Weight Visualization**: Understanding what features each neuron learns
- **Real-time Training**: Watching loss decrease during training

## 💡 Tips for Best Experience

- **Training Time**: Only 3 epochs (~1-2 minutes on CPU)
- **GPU Support**: Automatically uses CUDA if available
- **Custom Images**: Works best with centered, 28×28 grayscale digits
- **Browser**: Chrome, Firefox, or Safari recommended

## 🖼️ Screenshots

*Add screenshots here when you have them running*

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [MNIST Dataset](http://yann.lecun.com/exdb/mnist/) - Handwritten digit dataset
- [PyTorch](https://pytorch.org/) - Deep learning framework
- [Streamlit](https://streamlit.io/) - Web app framework for ML

---

**Built with ❤️ for machine learning education**