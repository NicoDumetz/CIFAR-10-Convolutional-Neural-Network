import sys
import torch
import torchvision.transforms as transforms
from PIL import Image
from SimpleCNN import SimpleCNN
from load_datasets import classes

def predict_image(image_path, model_path="cnn_cifar10.pth"):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SimpleCNN().to(device) # load model in gpu
    model.load_state_dict(torch.load(model_path, map_location=device)) #import model cnn_cifar10.pth
    model.eval() # eval mode

    # resize image, make a tensor with it and normalize him
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5),
                             (0.5, 0.5, 0.5))
    ])
    try:
        img = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"Erreur lors de l'ouverture de l'image : {e}")
        sys.exit(1)

    img = transform(img).unsqueeze(0).to(device) # apply transform and add dimension batch

    with torch.no_grad(): # disable calcul of gradient
        output = model(img) # output has all outputs
        _, predicted = torch.max(output, 1) # take the max outputs
    print(f"Classe prédite : {classes[predicted.item()]}") # import array from load_datasets

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage : python3 predict.py <path_image> <model.pth>")
        sys.exit(1)
    image_path = sys.argv[1]
    model_path = sys.argv[2]
    predict_image(image_path, model_path)
