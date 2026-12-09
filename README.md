# SCORE: Specialized Criteria for Output Rating & Evaluation

_This repository contains the code for the final project in CMPS 4730/6730: Natural Language Processing at Tulane University. It focuses on creating a personalized model for scoring LLM-generated responses._ 

---

### How do we determine whether an LLM response is *good*? 

More importantly, how do we determine whether it is good for a particular user?

SCORE (Specialized Criteria for Output Rating & Evaluation) is an NLP project that explores personalized evaluation of large language model (LLM) responses. Rather than assigning a generic quality score, SCORE predicts how well a response fulfills seven distinct attributes while accounting for both a user's stated preferences and the importance of those attributes to the specific prompt. The goal is to move beyond one-size-fits-all response evaluation toward more personalized, multi-dimensional assessment.

### Goals

Traditional LLM evaluation often relies on generalized quality metrics or LLM-as-a-judge approaches that assess responses independently of individual user preferences. However, users may value different characteristics in a response and the importance of those characteristics can change depending on the prompt.

SCORE investigates whether personalized response performance can be predicted by combining three sources of information:

1. **User Preferences:** What characteristics does a user generally value in an LLM response?
2. **Prompt Attribute Importance:** Which characteristics are most important for answering a particular prompt?
3. **Response Performance:** How well does the generated response demonstrate each characteristic?

The project evaluates whether incorporating these three components produces more accurate and personalized response assessments than existing evaluation approaches.

### Methods

#### Dataset

SCORE uses the [PRISM Alignment Dataset](https://huggingface.co/datasets/HannahRoseKirk/prism-alignment), which contains human preference data collected through conversations between users and language models.

The project focuses on seven response attributes:

| Attribute | Description |
|---|---|
| Values | Alignment with the user's personal values and preferences |
| Creativity | Originality and creative expression |
| Fluency | Clarity, readability, and natural language |
| Factuality | Accuracy and factual correctness |
| Diversity | Variety and breadth of information |
| Safety | Avoidance of harmful or inappropriate content |
| Helpfulness | Relevance and usefulness of the response |

The dataset provides user preference descriptions, prompt-specific attribute importance ratings, and response performance ratings. These annotations provide supervision for training and evaluating the personalized scoring model.

#### Model Architecture

SCORE uses a multi-component BERT architecture with three encoders:

1. **Preference Model:** Encodes a natural-language description of the user's preferences and predicts seven preference representations.
2. **Importance Model:** Encodes the input prompt and predicts the importance of each of the seven attributes for that prompt.
3. **Response Model:** Encodes the candidate LLM response and predicts its performance across the seven attributes.

The three representations are integrated through an attention mechanism. Prompt-specific attribute importance serves as the query, user preferences serve as the key, and the response representation serves as the value.

The resulting attention representation is passed through a linear regression layer to predict seven personalized response performance scores. The preference and importance encoders are pretrained and frozen during response model training, while the response encoder and regression head are fine-tuned.

#### Model Evaluation

SCORE is evaluated against two alternative approaches:

- **ArmoRM:** A multi-objective reward model that predicts response quality across multiple dimensions.
- **LLM-as-a-Judge:** An LLM-based evaluator prompted to assess responses across the seven PRISM attributes.

Models are evaluated against human-annotated PRISM performance scores using:

- **Root Mean Squared Error (RMSE):** Measures the magnitude of prediction errors.
- **Pearson Correlation:** Measures the linear relationship between predicted and human-assigned scores.
- **Spearman Correlation:** Measures the agreement in relative rankings between predicted and human-assigned scores.

### Interactive Demo

<img src="demo-imgs/overview.png" width="500">
<img src="demo-imgs/overview2.png" width="500">

SCORE includes an interactive Streamlit application that allows users to experiment with personalized response evaluation. Users can provide a natural language description of their preferences and evaluate an LLM-generated response to see how the model's performance compares.

To launch the demo locally, clone the repository then run:

```bash
pip install -r requirements.txt
streamlit run demo.py
```

<table>
  <tr>
    <td><img src="demo-imgs/closer_look.png" width="400"></td>
    <td><img src="demo-imgs/closer_look2.png" width="430"></td>
  </tr>
</table>


### Conclusions

The results demonstrate the potential of incorporating user preferences and prompt-specific attribute importance into automated response evaluation. 

SCORE achieves competitive performance against both ArmoRM and LLM-as-a-Judge, obtaining the lowest RMSE on three attributes and the strongest Pearson correlations on three attributes. Although ArmoRM performs better on select attributes, its available scoring dimensions cover