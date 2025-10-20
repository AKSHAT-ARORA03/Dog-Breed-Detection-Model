# 🐶 Dog Breed Detection Model

A state-of-the-art deep learning model capable of identifying and classifying 120 different dog breeds with high accuracy using transfer learning and EfficientNetB0 architecture.

## 📋 Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Performance](#performance)
- [Installation & Setup](#installation--setup)
- [Usage](#usage)
- [Web Application](#web-application)
- [Project Structure](#project-structure)
- [Technical Details](#technical-details)
- [Results](#results)
- [Contributing](#contributing)
- [License](#license)

## 🔍 Overview

This project implements a sophisticated computer vision model for dog breed classification using deep learning techniques. The model leverages transfer learning with EfficientNetB0 as the base architecture and includes a comprehensive web application for real-time breed identification with detailed breed characteristics.

### Key Highlights
- **120 Dog Breeds** supported for classification
- **EfficientNetB0** backbone with custom classification head
- **Data augmentation** techniques for improved generalization
- **Fine-tuning** approach for optimal performance
- **Interactive web application** with breed information
- **Professional deployment** with ngrok integration

## ✨ Features

- 🎯 **High Accuracy Classification**: Accurately identifies 120 different dog breeds
- 🔄 **Transfer Learning**: Utilizes pre-trained EfficientNetB0 for optimal performance
- 📊 **Data Augmentation**: Comprehensive augmentation pipeline including rotation, zoom, flip, and contrast
- 🎨 **Interactive Web App**: User-friendly Streamlit interface for breed identification
- 📈 **Model Fine-tuning**: Two-phase training approach (feature extraction + fine-tuning)
- 💾 **Persistent Storage**: Google Drive integration for model persistence
- 📋 **Breed Information**: Detailed characteristics including temperament, size, and lifespan
- 🚀 **Live Deployment**: Real-time web application with ngrok tunneling

## 📚 Dataset

The model is trained on the **120 Dog Breed Image Classification Dataset** sourced from Kaggle:
- **Dataset Source**: [Kaggle - 120 Dog Breed Image Classification](https://www.kaggle.com/datasets/vikaschauhan734/120-dog-breed-image-classification)
- **Total Images**: Thousands of high-quality dog images
- **Classes**: 120 distinct dog breeds
- **Split Ratio**: 70% Training, 20% Validation, 10% Testing
- **Format**: JPG images with breed-labeled directories

### Data Preprocessing
- Image resizing to 224×224 pixels
- EfficientNet-specific preprocessing
- Stratified splitting to maintain class balance
- TensorFlow data pipeline optimization

## 🏗️ Model Architecture

### Base Architecture
- **Backbone**: EfficientNetB0 (pre-trained on ImageNet)
- **Input Shape**: (224, 224, 3)
- **Feature Extraction**: Global Average Pooling 2D
- **Regularization**: Dropout (0.3)
- **Output Layer**: Dense layer with 120 neurons (softmax activation)

### Data Augmentation Pipeline
```python
Sequential([
    RandomFlip('horizontal'),
    RandomRotation(0.2),
    RandomZoom(0.2),
    RandomContrast(0.2)
])
```

### Training Strategy
1. **Phase 1 - Feature Extraction**: 
   - Frozen EfficientNetB0 layers
   - Learning rate: 0.001
   - Epochs: 20

2. **Phase 2 - Fine-tuning**:
   - Unfrozen last 30 layers
   - Learning rate: 1e-5
   - Epochs: 15

## 📊 Performance

The model achieves excellent performance through the two-phase training approach:

- **Initial Training Phase**: ~85% validation accuracy
- **Fine-tuning Phase**: Enhanced accuracy through layer unfreezing
- **Final Test Accuracy**: Evaluated on held-out test set
- **Model Persistence**: Best model saved via ModelCheckpoint callback

### Training Configuration
- **Optimizer**: Adam
- **Loss Function**: Sparse Categorical Crossentropy
- **Metrics**: Accuracy
- **Callbacks**: ModelCheckpoint, EarlyStopping
- **Batch Size**: 32

## 🚀 Installation & Setup

### Prerequisites
- Python 3.7+
- Google Colab (for training) or local environment
- Required libraries (see requirements below)

### Required Libraries
```bash
pip install tensorflow
pip install numpy pandas
pip install scikit-learn
pip install streamlit
pip install pyngrok
pip install pillow
pip install kagglehub
```

### Setup Steps

1. **Clone the repository**:
```bash
git clone https://github.com/yourusername/dog-breed-detection-model.git
cd dog-breed-detection-model
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Download the dataset**:
```python
import kagglehub
dataset_dir = kagglehub.dataset_download("vikaschauhan734/120-dog-breed-image-classification")
```

4. **Run the training notebook**:
- Open `DogBreedDetection(TRAINED).ipynb` in Google Colab
- Execute cells sequentially
- Model will be saved to Google Drive

## 💻 Usage

### Training the Model
1. Open the Jupyter notebook in Google Colab
2. Mount Google Drive for persistent storage
3. Run all cells sequentially
4. The trained model will be saved to `/content/drive/MyDrive/DogBreedProject/`

### Making Predictions
```python
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input

# Load the trained model
model = tf.keras.models.load_model('path/to/best_dog_breed_model.keras')

# Load and preprocess image
image = preprocess_input(your_image_array)

# Make prediction
prediction = model.predict(image)
predicted_class = np.argmax(prediction)
```

## 🌐 Web Application

The project includes a comprehensive Streamlit web application with the following features:

### Application Features
- **Image Upload**: Support for JPG, JPEG, PNG formats
- **Real-time Prediction**: Instant breed identification
- **Confidence Score**: Prediction confidence percentage
- **Breed Information**: Detailed characteristics including:
  - Size and weight range
  - Average lifespan
  - Temperament traits
  - Physical characteristics

### Running the Web App
```bash
streamlit run app.py
```

### Live Deployment
The application supports live deployment using ngrok:
```python
# Authenticate ngrok
!ngrok authtoken YOUR_AUTH_TOKEN

# Launch application
public_url = ngrok.connect(8501)
```

## 📁 Project Structure

```
Dog-Breed-Detection-Model/
│
├── DogBreedDetection(TRAINED).ipynb    # Main training notebook
├── app.py                              # Streamlit web application
├── README.md                           # Project documentation
├── requirements.txt                    # Dependencies
│
├── models/
│   ├── best_dog_breed_model.keras     # Trained model
│   └── dog_breeds.npy                 # Class labels
│
├── data/
│   └── images/                        # Dataset directory
│       ├── breed_1/
│       ├── breed_2/
│       └── ...
│
└── assets/
    ├── screenshots/                   # Application screenshots
    └── documentation/                 # Additional docs
```

## 🔧 Technical Details

### Model Specifications
- **Framework**: TensorFlow/Keras
- **Architecture**: Transfer Learning with EfficientNetB0
- **Parameters**: ~5.3M trainable parameters
- **Input Resolution**: 224×224×3
- **Output Classes**: 120 dog breeds

### Data Pipeline
- **Loading**: TensorFlow Dataset API
- **Preprocessing**: EfficientNet-specific normalization
- **Augmentation**: Real-time data augmentation during training
- **Batching**: Optimized batch processing with prefetch

### Performance Optimizations
- **Mixed Precision**: Automatic mixed precision training
- **Data Prefetching**: Parallel data loading
- **Model Checkpointing**: Best model persistence
- **Early Stopping**: Overfitting prevention

## 📈 Results

### Supported Dog Breeds (120 total)
The model can identify breeds including but not limited to:
- **Large Breeds**: German Shepherd, Golden Retriever, Great Dane, Saint Bernard
- **Medium Breeds**: Border Collie, Australian Shepherd, Standard Poodle
- **Small Breeds**: Chihuahua, Yorkshire Terrier, Pug, Beagle
- **Specialized Breeds**: Afghan Hound, Basenji, Rhodesian Ridgeback
- **Working Dogs**: Siberian Husky, Alaskan Malamute, Rottweiler
- **And many more...**

### Model Performance Metrics
- **Training Accuracy**: Achieved through progressive training
- **Validation Accuracy**: Monitored throughout training
- **Test Accuracy**: Final evaluation on unseen data
- **Confidence Scores**: Reliable prediction confidence

## 🤝 Contributing

We welcome contributions to improve the model and application! Here's how you can help:

1. **Fork the repository**
2. **Create a feature branch**:
```bash
git checkout -b feature/amazing-feature
```
3. **Commit your changes**:
```bash
git commit -m 'Add amazing feature'
```
4. **Push to the branch**:
```bash
git push origin feature/amazing-feature
```
5. **Open a Pull Request**

### Contribution Areas
- Model architecture improvements
- Additional breed support
- Web application enhancements
- Documentation improvements
- Performance optimizations
- Bug fixes and testing

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Dataset**: Thanks to [Vikas Chauhan](https://www.kaggle.com/vikaschauhan734) for the comprehensive dog breed dataset
- **EfficientNet**: Google's EfficientNet architecture for efficient transfer learning
- **TensorFlow**: For the robust deep learning framework
- **Streamlit**: For the intuitive web application framework
- **Kaggle**: For hosting the dataset and providing compute resources

## 📞 Contact

For questions, suggestions, or collaborations:

- **Project Repository**: [GitHub Repository](https://github.com/yourusername/dog-breed-detection-model)
- **Issues**: [Report Issues](https://github.com/yourusername/dog-breed-detection-model/issues)
- **Discussions**: [Project Discussions](https://github.com/yourusername/dog-breed-detection-model/discussions)

---

**Made with ❤️ and powered by AI for dog lovers worldwide!** 🐕

*Identify any dog breed instantly and learn fascinating details about your furry friends!*