import pandas as pd
import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError
from torchvision import models


DEVICE = torch.device("cpu")
WEIGHTS = models.ResNet18_Weights.DEFAULT

st.set_page_config(
    page_title="Lab 5 | Image Classification",
    layout="wide",
)

st.title("ResNet18 Image Lab")
st.caption(
    "Upload a photo, explore the top five predictions, "
    "and see how ResNet18 processes it."
)


@st.cache_resource
def load_model():
    model = models.resnet18(weights=WEIGHTS).to(DEVICE)
    model.eval()
    return model


preprocess = WEIGHTS.transforms()

@st.cache_data(show_spinner=False)
def analyze_photo(image_bytes):
    from io import BytesIO

    with Image.open(BytesIO(image_bytes)) as uploaded_image:
        image = uploaded_image.convert("RGB")

    tensor = preprocess(image)
    batch = tensor.unsqueeze(0).to(DEVICE)
    model = load_model()

    with torch.no_grad():
        scores = torch.softmax(model(batch)[0], dim=0)

    # Reverse normalization to show the crop in its original colours.
    mean = tensor.new_tensor(preprocess.mean).view(3, 1, 1)
    std = tensor.new_tensor(preprocess.std).view(3, 1, 1)
    crop = (tensor * std + mean).clamp(0, 1)
    crop = crop.permute(1, 2, 0).numpy()

    return image, crop, scores.tolist()


mode = st.radio(
    "Select Mode",
    ["Single photo", "Compare photos"],
    horizontal=True,
)

if mode == "Compare photos":
    st.subheader("How do the predictions change between photos?")
    st.caption(
        "Upload two images, then choose one class to track in both. "
        "Photo A is the starting point for the comparison."
    )

    left, right = st.columns(2, gap="large")

    with left:
        photo_a = st.file_uploader(
            "Photo A", type=["jpg", "jpeg", "png"], key="compare_a"
        )

    with right:
        photo_b = st.file_uploader(
            "Photo B", type=["jpg", "jpeg", "png"], key="compare_b"
        )

    if photo_a is None or photo_b is None:
        st.info("Upload both photos to compare them.")
        st.stop()

    try:
        with st.spinner("Classifying both photos on CPU…"):
            result_a = analyze_photo(photo_a.getvalue())
            result_b = analyze_photo(photo_b.getvalue())
    except (UnidentifiedImageError, OSError):
        st.error("An image could not be opened. Try another JPG or PNG.")
        st.stop()

    labels = WEIGHTS.meta["categories"]
    ranked_classes = []

    for column, photo_name, (image, crop, scores) in (
        (left, "Photo A", result_a),
        (right, "Photo B", result_b),
    ):
        ranked = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
        ranked_classes.append(ranked)
        best = ranked[0]

        with column:
            st.image(image, caption=photo_name, width="stretch")
            st.metric(f"Top match · {labels[best]}", f"{scores[best]:.2%}")

            with st.expander("What the model saw"):
                st.image(crop, caption="224 × 224 center crop", width=240)

    ranked_a, ranked_b = ranked_classes
    scores_a, scores_b = result_a[2], result_b[2]

    class_id = st.selectbox(
        "Class to compare",
        options=range(len(labels)),
        index=ranked_a[0],
        format_func=lambda index: labels[index],
    )

    probability_a = scores_a[class_id]
    probability_b = scores_b[class_id]
    rank_a = ranked_a.index(class_id) + 1
    rank_b = ranked_b.index(class_id) + 1
    change_pp = (probability_b - probability_a) * 100

    score_a, score_b, change = st.columns(3)
    score_a.metric("Photo A", f"{probability_a:.2%}", f"Rank {rank_a}", delta_color="off")
    score_b.metric("Photo B", f"{probability_b:.2%}", f"Rank {rank_b}", delta_color="off")
    change.metric("Change from A to B", f"{change_pp:+.2f} pp")

    st.caption(
        f"Tracking {labels[class_id]} across both images. "
        "Ranks are out of 1,000 ImageNet classes. pp means percentage points."
    )
    st.stop()

uploaded_file = st.file_uploader(
    "Upload a JPG or PNG image",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    with st.spinner("Classifying image on CPU…"):
        model = load_model()
        input_tensor = preprocess(image)
        input_batch = input_tensor.unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            logits = model(input_batch)

        probabilities = torch.softmax(logits[0], dim=0)
        top5_probabilities, top5_indices = torch.topk(probabilities, k=5)

    labels = WEIGHTS.meta["categories"]
    results = pd.DataFrame({
        "Class": [labels[index] for index in top5_indices.tolist()],
        "Probability": top5_probabilities.tolist(),
    })

    preview_column, results_column = st.columns([1, 1.2], gap="large")

    with preview_column:
        st.subheader("Uploaded Image")
        st.image(image, width="stretch")

        with st.expander("What the model saw"):
            # Reverse normalization for display.
            mean = input_tensor.new_tensor(preprocess.mean).view(3, 1, 1)
            std = input_tensor.new_tensor(preprocess.std).view(3, 1, 1)
            crop = (input_tensor * std + mean).clamp(0, 1)
            crop = crop.permute(1, 2, 0).cpu().numpy()

            st.image(crop, caption="224 × 224 center crop", width=240)
            st.caption(
                "This is the crop ResNet18 receives before RGB normalization. "
                "Try a wide photo with the subject near an edge to see "
                "what the center crop leaves out."
            )

    with results_column:
        best = results.iloc[0]
        runner_up = results.iloc[1]
        margin = 100 * (best["Probability"] - runner_up["Probability"])

        top_prediction, lead = st.columns(2)

        with top_prediction:
            st.metric(
                f"Top match · {best['Class'].capitalize()}",
                f"{best['Probability']:.2%}",
            )

        with lead:
            st.metric("Lead over second place", f"{margin:.1f} pp")

        st.caption(
            f"Second place · {runner_up['Class']} "
            f"({runner_up['Probability']:.2%}). "
            "The lead is measured in percentage points."
        )

        st.subheader("Top 5 Predictions")
        st.dataframe(
            results.style.format({"Probability": "{:.2%}"}),
            hide_index=True,
            width="stretch",
        )

        st.subheader("Prediction Probabilities")
        st.bar_chart(
            results,
            x="Class",
            y="Probability",
            horizontal=True,
            color="#38BDF8",
        )

else:
    st.info(
        "Try two photos of the same object, one against a plain background "
        "and one in a busy scene. Compare the top prediction and its lead."
    )