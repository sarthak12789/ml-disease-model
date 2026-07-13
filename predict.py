import torch
import torch.nn.functional as F
import cv2

from torchvision import transforms

from model import SkinDiseaseModel


# =====================================
# Device
# =====================================
def predict_image(image_path):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )



    # =====================================
    # Class Names
    # =====================================

    classes = [
        "Acitinic Keratosis",
        "Basal Cell Carcinoma",
        "Melanoma",
        "Nevus",
        "Pigmented Benign Keratosis",
        "Seborrheic Keratosis",
        "Squamous Cell Carcinoma"
    ]


    # =====================================
    # Image Transform
    # (Same as validation)
    # =====================================

    transform = transforms.Compose([

        transforms.ToPILImage(),

        transforms.Resize((224,224)),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485,0.456,0.406],
            std=[0.229,0.224,0.225]
        )

    ])


    # =====================================
    # Load Model
    # =====================================

    model = SkinDiseaseModel(num_classes=7)

    model.load_state_dict(
        torch.load(
            "best_model.pth",
            map_location=device
        )
    )

    model.to(device)

    model.eval()


    # =====================================
    # Read Image
    # =====================================

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Image not found")

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )


    # =====================================
    # Transform
    # =====================================

    image = transform(image)

    image = image.unsqueeze(0)

    image = image.to(device)


    # =====================================
    # Prediction
    # =====================================

    with torch.no_grad():

        outputs = model(image)

        probabilities = F.softmax(outputs, dim=1)

        top3_probabilities, top3_indices = torch.topk(
            probabilities,
            k=3,
            dim=1
        )

    # =====================================
    # Print Result
    # =====================================

    print("\nTop 3 Predictions")
    print("=" * 50)

    for i in range(3):

        class_index = top3_indices[0][i].item()

        confidence = top3_probabilities[0][i].item() * 100

        print(f"{i+1}. {classes[class_index]} : {confidence:.2f}%")

    print("=" * 50)
    predictions = []

    for i in range(3):

        predictions.append({
            "disease": classes[top3_indices[0][i].item()],
            "confidence": round(top3_probabilities[0][i].item() * 100, 2)
        })

    return predictions
