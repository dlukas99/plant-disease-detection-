# Plant Disease Detection

This project detects plant diseases from leaf images. The model classifies an input image and returns the predicted disease with a confidence score, while the Streamlit app provides a simple web interface for testing.

## Dataset (brief)

The dataset contains leaf images labeled with disease classes and/or healthy states. Images are organized by class, and the label mapping is defined in `labels.json`.

## Model and inference

- Model: TensorFlow/Keras, saved as `model_biljke_final.h5`.
- Input: leaf image resized to 224x224 and normalized to [0, 1].
- Output: disease class with the highest probability.

## Application

The Streamlit app in `app.py` provides:

- image upload
- image preview
- disease prediction with confidence

## Project structure

- `app.py` - Streamlit app and inference logic
- `model_biljke_final.h5` - trained TensorFlow model
- `labels.json` - index-to-class label mapping
- `requirements.txt` - Python dependencies
- `rezultati_vizualno/` - output images/results
