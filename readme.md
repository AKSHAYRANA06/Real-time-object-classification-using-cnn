# Handwritten Digit Prediction

A friendly, human-style project README for a small handwritten digit recognition demo built with TensorFlow and OpenCV.

## What this project does

This repository trains a simple convolutional neural network on the MNIST dataset and then uses the saved model to predict digits in real time from your webcam.

The workflow is:
1. Train a CNN on MNIST (`train_model.py`).
2. Save the model as `digit_model.h5`.
3. Run a live camera demo (`realtime_predict.py`) to see digit predictions inside a green box.

## Project files

- `train_model.py` - trains the CNN, saves `digit_model.h5`, and plots training/validation graphs.
- `realtime_predict.py` - loads the trained model and predicts digits from webcam input.
- `digit_model.h5` - the saved model file produced by training.
- `sentiment-analysis/` - currently empty, reserved for future sentiment-analysis work.

## Requirements

Make sure you have Python installed, then install the dependencies below.

```bash
pip install tensorflow opencv-python matplotlib numpy
```

If you are using a virtual environment, activate it first.

## How to run

### 1. Train the model

```bash
python train_model.py
```

This will:
- download the MNIST dataset
- train the CNN for a couple of epochs
- save the model to `digit_model.h5`
- show training accuracy and loss plots

### 2. Run the real-time camera demo

```bash
python realtime_predict.py
```

Then point your webcam at a handwritten digit inside the green square and watch the predicted number appear on screen.

> Press `q` to quit the demo.

## Demo screenshot

This image shows the training accuracy plot and the real-time digit prediction style.

![Accuracy Graph Demo](./assets/training_accuracy.png)

If you want the image to show up here, save the screenshot as `assets/training_accuracy.png` in the repository.

## Demo video

Watch the live demo video here:

[Live digit prediction demo](https://drive.google.com/file/d/19qNzCedYujBitNnZcCBEIVJgpZnOGC2i/view?usp=sharing)

## Notes

- The model is intentionally simple and designed for quick experimentation.
- Training uses MNIST digits only, so results are best when the digit is clear and centered.
- The `sentiment-analysis` folder is a placeholder for future work.

## Friendly tip

If you want to improve the demo, try training for more epochs, adding dropout, or using a deeper CNN. And have fun with it!
