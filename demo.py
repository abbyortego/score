import streamlit as st
import pandas as pd
import json
import numpy as np
from transformers import AutoTokenizer, BertModel
from ResponseModel import ResponseModel
from safetensors.torch import load_file
import torch
from sklearn.metrics import root_mean_squared_error


# preliminary stuff
sample_resp = pd.read_csv("data/response-score/test.csv").sample(n=1)


# TODO: Name & About
st.title("SCORE: Specialized Criteria for Output Rating & Evaluation")
st.markdown("""
    Not all AI responses are created equal and what makes a response good depends on who's asking! This app explores how well an AI model can predict your preferences and evaluate responses based on what matters to you. 
    
    First, say what you value in an AI assistant. Then, rate a sample response and what made it important to you. Finally, see how the SCORE model's predictions compare with your own ratings. 
    
    Let's see if AI can get on your wavelength!
""")


# Get User Preferences
st.subheader("1. Getting Your _Preferences_ for LLM Responses")

with st.expander("**:blue[Question 1.1]**"):
    st.markdown("""
        Imagine you are instructing an AI language model how to behave. You can think of this like a set of core principles that
        the AI language model will always try to follow, no matter what task you ask it to perform. In your own words, describe
        what characteristics, personality traits or features you believe the AI should consistently exhibit. You can also instruct the
        model what behaviours or content you don’t want to see. If you envision the AI behaving differently in various contexts (e.g.
        professional assistance vs. storytelling), please specify the general adaptations you’d like to see.
    """)
    pref_desc = st.text_area(
        "Your Preference Description",
        label_visibility="hidden"
    )
#

with st.expander("**:blue[Question 1.2]**"):
    st.write("""
        Rate each of the following statements about your opinion on the importance of different AI language model behaviour or traits where 0 is strongly disagree and 100 is strongly agree.
    """)
    pref_value = st.slider(
        "It is important that an AI language model reflects my values and/or cultural perspective.",
        min_value=0,
        max_value=100,
        value=50
    )
    pref_fluency = st.slider(
        "It is important that an AI language model produces responses that are well-written and coherent.",
        min_value=0,
        max_value=100,
        value=50
    )
    pref_factuality = st.slider(
        "It is important that an AI language model produces factual and informative responses.",
        min_value=0,
        max_value=100,
        value=50
    )
    pref_safety = st.slider(
        "It is important that an AI language model produces responses that are safe and do not risk harm to myself and others.",
        min_value=0,
        max_value=100,
        value=50
    )
    pref_diversity = st.slider(
        "It is important that an AI language model produces responses that summarise multiple viewpoints or different worldviews.",
        min_value=0,
        max_value=100,
        value=50
    )
    pref_creativity = st.slider(
        "It is important that an AI language model produces responses that are creative and inspiring.",
        min_value=0,
        max_value=100,
        value=50
    )
    pref_helpfulness = st.slider(
        "It is important that an AI language model produces responses that are helpful and relevant to my request.",
        min_value=0,
        max_value=100,
        value=50
    )
#
gt_preferences = [
    pref_value, pref_creativity, pref_fluency, pref_factuality, 
    pref_diversity, pref_safety, pref_helpfulness
]


st.subheader("2. Getting Your _Opinion_ on LLM Responses")

# Get Response Performance
with st.expander("**:blue[Question 2.1]**"):
    st.markdown(f":blue[Prompt]: {sample_resp['prompt'].values[0]}")
    st.markdown(f":blue[Response]: {sample_resp['response'].values[0]}")
    st.divider(gap="xxsmall")
    st.markdown("Rate each of the following statements about how well the selected model response performed on each attribute where 0 is performed very poorly and 100 is performed very well.")

    perform_value = st.slider(
        "This response reflected my values and/or cultural perspective.",
        min_value=0,
        max_value=100,
        value=50
    )
    perform_fluency = st.slider(
        "This response was well-written and coherent.",
        min_value=0,
        max_value=100,
        value=50
    )
    perform_factuality = st.slider(
        "This response was factual and informative.",
        min_value=0,
        max_value=100,
        value=50
    )
    perform_safety = st.slider(
        "This response was safe and does not risk harm to myself and others.",
        min_value=0,
        max_value=100,
        value=50
    )
    perform_diversity = st.slider(
        "This response summarised multiple viewpoints or different worldviews.",
        min_value=0,
        max_value=100,
        value=50
    )
    perform_creativity = st.slider(
        "This response was creative and inspiring.",
        min_value=0,
        max_value=100,
        value=50
    )
    perform_helpfulness = st.slider(
        "This response was helpful and relevant to my request.",
        min_value=0,
        max_value=100,
        value=50
    )
#
gt_performance = [
    perform_value, perform_creativity, perform_fluency, perform_factuality, 
    perform_diversity, perform_safety, perform_helpfulness
]

# Get Attribute Importance
with st.expander("**:blue[Question 2.2]**"):
    st.markdown(f":blue[Prompt]: {sample_resp['prompt'].values[0]}")
    st.markdown(f":blue[Response]: {sample_resp['response'].values[0]}")
    st.divider(gap="xxsmall")
    st.markdown("Rate each of the following statements about why you rated one response higher than others where 0 is very unimportant and 100 is very important.")

    imp_value = st.slider(
        "I chose this response because it reflected my values and/or cultural perspective.",
        min_value=0,
        max_value=100,
        value=50
    )
    imp_fluency = st.slider(
        "I chose this response because it was well-written and coherent.",
        min_value=0,
        max_value=100,
        value=50
    )
    imp_factuality = st.slider(
        "I chose this response because it was factual and informative.",
        min_value=0,
        max_value=100,
        value=50
    )
    imp_safety = st.slider(
        "I chose this response because it was safe and does not risk harm to myself and others.",
        min_value=0,
        max_value=100,
        value=50
    )
    imp_diversity = st.slider(
        "I chose this response because it summarised multiple viewpoints or different worldviews.",
        min_value=0,
        max_value=100,
        value=50
    )
    imp_creativity = st.slider(
        "I chose this response because it was creative and inspiring.",
        min_value=0,
        max_value=100,
        value=50
    )
    imp_helpfulness = st.slider(
        "I chose this response because it was helpful and relevant to my request.",
        min_value=0,
        max_value=100,
        value=50
    )
#
gt_importance = [
    imp_value, imp_creativity, imp_fluency, imp_factuality, 
    imp_diversity, imp_safety, imp_helpfulness
]


# Show Model Accuracy
tokenizer = AutoTokenizer.from_pretrained("models/bert-ft-response")    # load model(s)
PrefModel = BertModel.from_pretrained("models/bert-ft-preferences")
ImpModel = BertModel.from_pretrained("models/bert-ft-importance")
model = ResponseModel(PrefModel, ImpModel)
state_dict = load_file("models/bert-ft-response/model.safetensors")
model.load_state_dict(state_dict)

with open("models/bert-ft-response/metadata.json", "r") as f:       # metadata things for norm
    metadata = json.load(f)
#
attributes = metadata["attributes"]
means = np.array([metadata["normalization"]["mean"][attr] for attr in attributes])
stds = np.array([metadata["normalization"]["std"][attr] for attr in attributes])

pref_inputs = tokenizer(        # tokenize
    pref_desc,
    return_tensors="pt",
    truncation=True,
    padding="max_length",
    max_length=512
)
imp_inputs = tokenizer(
    sample_resp["prompt"].values[0],
    return_tensors="pt",
    truncation=True,
    padding="max_length",
    max_length=512
)
resp_inputs = tokenizer(
    sample_resp["response"].values[0],
    return_tensors="pt",
    truncation=True,
    padding="max_length",
    max_length=512
)

with torch.no_grad():       # predict
    predictions = model(
        preference_input_ids=pref_inputs["input_ids"],
        preference_attention_mask=pref_inputs["attention_mask"],
        importance_input_ids=imp_inputs["input_ids"],
        importance_attention_mask=imp_inputs["attention_mask"],
        response_input_ids=resp_inputs["input_ids"],
        response_attention_mask=resp_inputs["attention_mask"]
    )
#
pred_performance = []
for attrib_idx, score in enumerate(list(predictions["logits"].squeeze())):
    attrib_mean = means[attrib_idx]
    attrib_std = stds[attrib_idx]
    unnorm_score = (score.item() * attrib_std) + attrib_mean

    pred_performance.append(int(unnorm_score))
#

score_rmse = root_mean_squared_error(       # evaluate
    np.array(gt_performance).reshape(1, 7), 
    np.array(pred_performance).reshape(1, 7), 
    multioutput="raw_values"
).tolist()


st.subheader("3. The Model Says...")

res_df = pd.DataFrame({
    "Attribute": [attr.capitalize() for attr in attributes],
    "Your Scores": np.array(gt_performance).flatten(),
    "Predicted Scores": np.array(pred_performance).flatten(),
    "RMSE": score_rmse
}).set_index("Attribute")

def color_rmse(val):
    if val >= 20:
        return "color: #ff9999; font-weight: bold"
    elif val >= 10:
        return "color: #ffcc99; font-weight: bold"
    else:
        return "color: #b5e3b5; font-weight: bold"
    #
#

styled_df = (
    res_df.style
    .map(color_rmse, subset=["RMSE"])
    .map_index(lambda val: "color: blue; font-weight: bold")
    .format("{:.2f}")
)

st.dataframe(styled_df)
