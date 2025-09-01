# Purposes
Try re-produce the YOLOv8 for Thai coin

# Dataset
https://universe.roboflow.com/sut-jpi3i/thai-coin-detection

pip install numpy==1.24.1

# Run
`python train.py`  # To train the model
`python main.py input_image.jpg`  # To detect coins in an image

# Label Studio
cd my_label_studio
docker run -it -p 8080:8080 -v $(pwd)/mydata:/label-studio/data heartexlabs/label-studio:latest
