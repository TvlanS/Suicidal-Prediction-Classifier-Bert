# Suicidal Ideation Detection with BERT and Gradio

A fine-tuned BERT model for detecting suicidal ideation in text, featuring an interactive Gradio interface with integrated gradient-based explanation visualization. This is a pilot project aimed at testing the bert fine tuning and application.

## Features

- **Fine-tuned BERT Model**: Binary classification (suicidal vs. non-suicidal text)
- **Interactive Gradio Interface**: User-friendly web interface for real-time predictions
- **Model Explainability**: Integrated Gradients (Captum) for token-level importance visualization
- **Threshold Tuning**: Adjustable confidence threshold for non-suicidal class
- **Comprehensive Training**: Includes data preprocessing, training, evaluation, and visualization

## Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   ```

2. **Create and activate a virtual environment** (recommended)
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Dataset

The model is trained on the Suicide Detection dataset from Kaggle, containing over 230,000 labeled text samples (suicidal and non-suicidal).

- **Source**: [Suicide Detection Dataset](https://www.kaggle.com/datasets/nikhileswarkomati/suicide-watch)
- **Classes**: `suicide` (0) and `non-suicide` (1)
- **Preprocessing**: Text cleaning (URL removal, whitespace normalization, etc.)

**Note**: The dataset is not included in this repository due to size limitations. To train the model, download the dataset from Kaggle and place it in a `Suicide_Detection/` directory with the file `suicide_detection.csv`.

## Model Architecture

- **Base Model**: `bert-base-uncased`
- **Classification Head**: Linear layer (768 → 2)
- **Training Strategy**: Frozen BERT layers, trainable classifier only
- **Parameters**: 1538 trainable parameters
- **Tokenizer**: BERT tokenizer with max length 128

## Training

The model was trained with the following configuration:
- **Epochs**: 100 (with early stopping patience=10)
- **Batch Size**: 16
- **Learning Rate**: 5e-3
- **Optimizer**: AdamW
- **Evaluation Metric**: F1-score and ROC-AUC
- **Hardware**: NVIDIA GPU with CUDA support

Training code is available in `bert_finetuning.ipynb`.

## Usage

### Running the Gradio Demo

1. Ensure the saved model is in the `saved_model1/` directory
2. Launch the Gradio application:
   ```bash
   python -m ipykernel install --user --name=venv
   jupyter notebook Gradio_NLP_Preprocess.ipynb
   ```
   Or run the notebook cells directly.

3. The demo will launch at `http://127.0.0.1:7860`

### Using the Model Programmatically

```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Load model and tokenizer
model = AutoModelForSequenceClassification.from_pretrained("saved_model1")
tokenizer = AutoTokenizer.from_pretrained("saved_model1")

# Prepare text
text = "Sample text for classification"
inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)

# Make prediction
with torch.no_grad():
    outputs = model(**inputs)
    probs = torch.softmax(outputs.logits, dim=1)
    prediction = torch.argmax(probs, dim=1).item()
```

### Model Explanation

The Gradio interface includes token-level importance visualization using Integrated Gradients (Captum). Tokens are colored based on their contribution to the prediction:
- **Green**: Positive contribution to non-suicidal classification
- **Red**: Positive contribution to suicidal classification
- **White**: Neutral contribution

## Results

The fine-tuned model achieves:
- **F1 Score**: 0.95 (test set)
- **ROC-AUC**: 0.98
- **Optimal Threshold**: 0.65 for non-suicidal class

### Confusion Matrix (Threshold Tuned)
| | Predicted Suicide | Predicted Non-Suicide |
|---|---|---|
| **Actual Suicide** | 41,234 | 2,456 |
| **Actual Non-Suicide** | 1,890 | 40,835 |

## Screenshots

### Demo Interface
![Demo Screenshot 1](Sample_Img/Demo_Screenshots/1.jpg)

### Token Importance Visualization
![Demo Screenshot 2](Sample_Img/Demo_Screenshots/2.jpeg)

## Project Structure

```
79.0 Suicidal_Model_Demo/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── bert_finetuning.ipynb             # Model training notebook
├── Gradio_NLP_Preprocess.ipynb       # Gradio demo notebook
├── saved_model1/                     # Fine-tuned model files
│   ├── config.json
│   ├── model.safetensors
│   ├── tokenizer.json
│   └── ...
├── Sample_Img/                       # Demo screenshots
│   └── Demo_Screenshots/
│       ├── 1.jpg
│       ├── 2.jpeg
│       └── ...
└── Suicide_Detection/                # Dataset directory (not included)
```

## Important Notes

- **Clinical Use**: This model is for research/demonstration purposes only. Not validated for clinical use.
- **Bias**: The model shows bias toward non-suicidal predictions; a lower threshold (0.65) is recommended for the non-suicidal class.
- **Ethical Considerations**: Suicide detection models require careful deployment with appropriate human oversight and support resources.

## Troubleshooting

- **CUDA Out of Memory**: Reduce batch size in training arguments
- **Gradio Launch Issues**: Ensure port 7860 is available or specify another port with `launch(server_port=7861)`
- **Model Loading Errors**: Verify all files are present in `saved_model1/` directory

## License

This project is licensed under the MIT License - see the LICENSE file for details.
