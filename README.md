# CNN Object Detection Using Bounding Box Regression

A beginner-friendly, runnable mini-project demonstrating **single-object detection** with a CNN.

The network has two output heads:
1. **Classification head** — predicts the object class (circle, square, triangle).
2. **Bounding-box regression head** — predicts normalized `(x_center, y_center, width, height)` coordinates.

> This starter project uses generated geometric-shape images so it can be trained and tested without downloading a dataset. It demonstrates the core CNN + bounding-box regression idea; it is not a production detector and does not detect arbitrary real-world objects.

## Requirements
- Python 3.10 or 3.11 recommended
- Windows, macOS, or Linux
- Internet connection for installing Python packages

## Setup on Windows
Open PowerShell in this project folder:

```powershell
python -m venv venv
.\venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PyTorch installation fails, use the official selector at https://pytorch.org/get-started/locally/ to choose the command for your computer, then run `pip install -r requirements.txt` again.

## Step 1 — Generate the training dataset
```powershell
python generate_dataset.py
```
This creates `data/images/` and `data/annotations.csv` with labelled example images.

## Step 2 — Train the CNN
```powershell
python train.py
```
The trained model is saved as `model.pth`.

## Step 3 — Start the web application
```powershell
python app.py
```
Open the local address printed in the terminal (normally http://127.0.0.1:5000), upload one of the generated images, and view the predicted class and bounding box.

## Project structure
```text
CNN_Object_Detection_Bounding_Box_Regression/
├── app.py
├── model.py
├── dataset.py
├── generate_dataset.py
├── train.py
├── requirements.txt
├── README.md
├── templates/
│   └── index.html
├── static/
│   └── style.css
└── data/                  # created by generate_dataset.py
    ├── images/
    └── annotations.csv
```

## Annotation format
`annotations.csv` contains:
- `filename`
- `label`
- `x_center`, `y_center`, `width`, `height`

All box coordinates are normalized to the range 0–1 relative to image width and height.

## Important learning points
- Convolution and pooling extract visual features.
- Classification uses cross-entropy loss.
- Bounding-box regression uses Smooth L1 loss.
- The total training loss is the sum of classification and regression losses.
- The demo predicts one object per image.

## Using a real dataset later
To extend this project to real-world objects, use a labelled detection dataset (for example, Pascal VOC or a carefully annotated custom dataset) and update the dataset loader, class list, and training pipeline. Real multi-object detection requires additional logic such as multiple proposals, anchors, or a detector architecture such as Faster R-CNN or YOLO.
